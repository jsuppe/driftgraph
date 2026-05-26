"""
Phase 14 — back-fill `rationale_emb` for existing edges.

Walks all :SUPERSEDES, :BECAUSE_OF, and :CONSIDERED edges in a
project's Neo4j database, finds those with non-empty `rationale`
text but missing `rationale_emb`, embeds the text, and writes
the embedding back. Idempotent — re-running on an already-
embedded graph is a no-op.

Run:
    sdr-benchmark/Scripts/python.exe \\
        product/discord_demo/backfill_edge_rationale_emb.py \\
        --project sparkeye

Estimated cost: ~0.3-0.5s per edge (mxbai-embed-large via Ollama).
~30 BECAUSE_OF + N SUPERSEDES in current sparkeye = under a minute.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sdr-benchmark"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiments.v03.embed import Embedder                    # noqa
from experiments.v03.schema import connect, init_schema       # noqa
from projects import ProjectRegistry, DEFAULT_PROJECTS_YAML   # noqa


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
log = logging.getLogger("backfill_edge_rationale")


# AGE port: rationale_emb lives in pgvector side tables (one per
# rel type), keyed on the AGE edge id. We list edges that have a
# rationale string and join against the side table to skip those
# already embedded.
LIST_NEEDS_EMB = {
    "SUPERSEDES": ("supersedes_rationale_emb", """
        MATCH (a:Claim)-[r:SUPERSEDES]->(b:Claim)
        WHERE r.rationale IS NOT NULL AND r.rationale <> ''
        RETURN id(r) AS edge_id, r.rationale AS rationale
        LIMIT $limit
    """),
    "BECAUSE_OF": ("because_of_rationale_emb", """
        MATCH (a:Claim)-[r:BECAUSE_OF]->(b:Claim)
        WHERE r.rationale IS NOT NULL AND r.rationale <> ''
        RETURN id(r) AS edge_id, r.rationale AS rationale
        LIMIT $limit
    """),
    "CONSIDERED": ("considered_rationale_emb", """
        MATCH (a:Claim)-[r:CONSIDERED]->(b:Claim)
        WHERE r.rationale IS NOT NULL AND r.rationale <> ''
        RETURN id(r) AS edge_id, r.rationale AS rationale
        LIMIT $limit
    """),
}


def _embedded_edge_ids(session, side_table: str) -> set[int]:
    """Return the set of edge_ids already present in the side table."""
    schema = session._resolve_schema()
    sql = f'SELECT edge_id FROM "{schema}".{side_table}'
    with session._conn.cursor() as cur:
        cur.execute(sql)
        return {row[0] for row in cur.fetchall()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="sparkeye",
                    help="Project name from projects.yaml. Edges are "
                         "back-filled in that project's Neo4j database.")
    ap.add_argument("--projects-yaml", default=str(DEFAULT_PROJECTS_YAML))
    ap.add_argument("--limit-per-type", type=int, default=10000,
                    help="Cap per-edge-type sweep (debugging).")
    ap.add_argument("--dry-run", action="store_true",
                    help="Read edges + embed but don't write back.")
    args = ap.parse_args()

    registry = ProjectRegistry.from_yaml(args.projects_yaml)
    try:
        cfg = registry.by_name(args.project)
    except KeyError:
        sys.exit(f"--project {args.project!r} not in {args.projects_yaml}.")

    embed_model = os.environ.get("EMBED_MODEL", "nomic-embed-text")
    dsn = os.environ.get("DRIFTGRAPH_DB_URL")
    if not dsn:
        sys.exit("DRIFTGRAPH_DB_URL is not set. Example: "
                 "postgresql://driftgraph:<pw>@<linux-host>:5433/driftgraph")

    drv = connect(dsn)
    init_schema(drv, cfg.neo4j_database)
    embedder = Embedder(model=embed_model)

    n_total = 0
    n_embedded = 0
    n_failed = 0
    t0 = time.time()
    for rel_type, (side_table, query) in LIST_NEEDS_EMB.items():
        with drv.session(graph=cfg.neo4j_database) as s:
            rows = s.run(query, limit=args.limit_per_type).data()
            already = _embedded_edge_ids(s, side_table)
            needed = [r for r in rows if r["edge_id"] not in already]
            log.info(
                f"{rel_type}: {len(rows)} edges with rationale; "
                f"{len(already)} already embedded; "
                f"{len(needed)} to back-fill"
            )
            for r in needed:
                n_total += 1
                text = (r.get("rationale") or "").strip()
                if not text:
                    continue
                try:
                    emb = embedder.embed(text)
                except Exception:
                    log.exception(
                        f"  embed failed for {rel_type} edge "
                        f"id={r['edge_id']}; skipping"
                    )
                    n_failed += 1
                    continue
                if args.dry_run:
                    n_embedded += 1
                    continue
                try:
                    s.upsert_edge_emb(side_table, r["edge_id"], emb)
                    n_embedded += 1
                except Exception:
                    log.exception(
                        f"  write failed for {rel_type} edge "
                        f"id={r['edge_id']}"
                    )
                    n_failed += 1

    elapsed = time.time() - t0
    log.info(
        f"done: {n_embedded}/{n_total} edges embedded, "
        f"{n_failed} failed, in {elapsed:.0f}s "
        + ("(dry-run; no writes)" if args.dry_run else "")
    )
    drv.close()


if __name__ == "__main__":
    main()
