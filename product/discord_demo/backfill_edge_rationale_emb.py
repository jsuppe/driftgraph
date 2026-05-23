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
from experiments.v03.schema import (                          # noqa
    DEFAULT_AUTH, DEFAULT_URI, connect, init_schema,
)
from projects import ProjectRegistry, DEFAULT_PROJECTS_YAML   # noqa


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
logging.getLogger("neo4j").setLevel(logging.WARNING)
log = logging.getLogger("backfill_edge_rationale")


# Find edges with rationale text but no embedding. Each query targets
# one rel type so we can label results clearly in logs.
LIST_NEEDS_EMB = {
    "SUPERSEDES": """
        MATCH (a:Claim)-[r:SUPERSEDES]->(b:Claim)
        WHERE r.rationale IS NOT NULL
          AND r.rationale <> ''
          AND r.rationale_emb IS NULL
        RETURN id(r) AS edge_id, r.rationale AS rationale
        LIMIT $limit
    """,
    "BECAUSE_OF": """
        MATCH (a:Claim)-[r:BECAUSE_OF]->(b:Claim)
        WHERE r.rationale IS NOT NULL
          AND r.rationale <> ''
          AND r.rationale_emb IS NULL
        RETURN id(r) AS edge_id, r.rationale AS rationale
        LIMIT $limit
    """,
    "CONSIDERED": """
        MATCH (a:Claim)-[r:CONSIDERED]->(b:Claim)
        WHERE r.rationale IS NOT NULL
          AND r.rationale <> ''
          AND r.rationale_emb IS NULL
        RETURN id(r) AS edge_id, r.rationale AS rationale
        LIMIT $limit
    """,
}

# Update by Neo4j-internal edge id (id(r)). Not stable across DB
# moves, but fine for an in-process back-fill — we read + write in
# the same session run.
UPDATE_EDGE_EMB = """
MATCH ()-[r]-() WHERE id(r) = $eid
SET r.rationale_emb = $emb
RETURN type(r) AS rel_type
"""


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

    embed_model = os.environ.get("EMBED_MODEL", "mxbai-embed-large")
    uri = os.environ.get("NEO4J_URI", DEFAULT_URI)
    user = os.environ.get("NEO4J_USER", DEFAULT_AUTH[0])
    pw = os.environ.get("NEO4J_PASSWORD", DEFAULT_AUTH[1])

    drv = connect(uri=uri, auth=(user, pw))
    init_schema(drv, database=cfg.neo4j_database)
    embedder = Embedder(model=embed_model)

    n_total = 0
    n_embedded = 0
    n_failed = 0
    t0 = time.time()
    for rel_type, query in LIST_NEEDS_EMB.items():
        with drv.session(database=cfg.neo4j_database) as s:
            rows = s.run(query, limit=args.limit_per_type).data()
        log.info(f"{rel_type}: {len(rows)} edges need rationale_emb")
        for r in rows:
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
                with drv.session(database=cfg.neo4j_database) as s:
                    s.run(
                        UPDATE_EDGE_EMB,
                        eid=r["edge_id"],
                        emb=emb,
                    ).single()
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
