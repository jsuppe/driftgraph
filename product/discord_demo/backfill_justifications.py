"""
Phase 9 / M9.12 — back-fill BECAUSE_OF + CONSIDERED edges over the
existing sparkeye repo episodes.

The new grounding-aware extractor only emits justifications on NEW
ingests. The 220 existing sparkeye episodes (PLAN.md sections,
roadmap, etc.) were ingested before Phase 9 — they have no
justification edges. This script walks them, re-extracts each
episode's text with the grounding-aware path, and writes the
BECAUSE_OF / CONSIDERED edges. Idempotent — uses MERGE under the
hood, so safe to re-run.

We DO NOT re-write the underlying claims here. The existing claim
graph is correct; we're only adding edges.

Run:
    sdr-benchmark/Scripts/python.exe \\
        product/discord_demo/backfill_justifications.py \\
        --project sparkeye

Estimated cost: ~5–10 seconds per episode for the LLM call. With
220 episodes that's 18–40 minutes. Re-runs after the first pass are
fast (the parser still runs but writes no new edges).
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
from experiments.v03.extract import ClaimExtractor            # noqa
from experiments.v03.conflict import StructuralPlusOllama     # noqa
from experiments.v03.ingest import Ingestor                   # noqa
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
log = logging.getLogger("backfill_justifications")


# Find every Episode whose source matches the project's repo prefix.
# Bring back the text + the OBSERVED claims (with their ids) so the
# back-fill can call write_justifications correctly.
LIST_EPISODES = """
MATCH (ep:Episode)
WHERE ep.source STARTS WITH $source_prefix
OPTIONAL MATCH (ep)-[:OBSERVED]->(c:Claim)
WITH ep, collect({claim_id: c.claim_id, subject: c.subject_text,
                  predicate: c.predicate_text, object: c.object_text,
                  polarity: c.polarity}) AS claims
RETURN ep.episode_id AS episode_id,
       ep.text       AS text,
       ep.observed_at AS observed_at,
       ep.kind       AS kind,
       claims
ORDER BY ep.observed_at ASC
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="sparkeye")
    ap.add_argument("--projects-yaml", default=str(DEFAULT_PROJECTS_YAML))
    ap.add_argument("--limit", type=int, default=0,
                    help="Cap episodes processed (debugging).")
    ap.add_argument("--dry-run", action="store_true",
                    help="Re-extract but skip Neo4j writes.")
    args = ap.parse_args()

    registry = ProjectRegistry.from_yaml(args.projects_yaml)
    try:
        cfg = registry.by_name(args.project)
    except KeyError:
        sys.exit(f"--project {args.project!r} not in {args.projects_yaml}.")

    extract_model = os.environ.get("EXTRACT_MODEL", "llama3.1:8b")
    embed_model = os.environ.get("EMBED_MODEL", "mxbai-embed-large")
    uri = os.environ.get("NEO4J_URI", DEFAULT_URI)
    user = os.environ.get("NEO4J_USER", DEFAULT_AUTH[0])
    pw = os.environ.get("NEO4J_PASSWORD", DEFAULT_AUTH[1])

    drv = connect(uri=uri, auth=(user, pw))
    init_schema(drv, database=cfg.neo4j_database)
    embedder = Embedder(model=embed_model)
    extractor = ClaimExtractor(model=extract_model)
    judge = StructuralPlusOllama(model=extract_model)
    ingestor = Ingestor(
        drv,
        embedder=embedder,
        extractor=extractor,
        conflict_judge=judge,
        episode_judge=None,
        database=cfg.neo4j_database,
    )

    source_prefix = f"{cfg.name}_repo_"
    log.info(f"listing episodes with source prefix {source_prefix!r} "
             f"in db={cfg.neo4j_database}")
    with ingestor.session() as s:
        eps = s.run(LIST_EPISODES, source_prefix=source_prefix).data()
    log.info(f"found {len(eps)} repo episodes to back-fill")
    if args.limit > 0:
        eps = eps[: args.limit]

    n_processed = 0
    n_with_grounding = 0
    n_edges_total = 0
    t0 = time.time()
    for i, ep in enumerate(eps, start=1):
        eid = ep["episode_id"]
        text = ep.get("text") or ""
        claims = [
            c for c in (ep.get("claims") or [])
            if c.get("claim_id")
        ]
        if not text.strip():
            log.info(f"[{i}/{len(eps)}] {eid}: empty text, skip")
            continue
        if not claims:
            log.info(f"[{i}/{len(eps)}] {eid}: no claims, skip")
            continue
        log.info(f"[{i}/{len(eps)}] {eid}: extracting "
                 f"({len(text)} chars, {len(claims)} claims)")
        try:
            new_claims, justifications = (
                extractor.extract_with_grounding(text)
            )
        except Exception:
            log.exception(f"  extract failed for {eid}")
            continue
        if not justifications:
            n_processed += 1
            continue

        # Map the extractor's from_claim_idx to existing Claim ids.
        # The new extraction may produce claims in a different shape /
        # order than the originals — we have to align by matching
        # subject+predicate+object text. Best-effort: case-insensitive
        # substring on subject + predicate match.
        aligned = _align_claims(new_claims, claims)
        # Drop justifications whose source claim couldn't be aligned.
        usable = [
            j for j in justifications
            if j["from_claim_idx"] < len(aligned)
            and aligned[j["from_claim_idx"]] is not None
        ]
        if not usable:
            n_processed += 1
            continue
        # Build claims_with_ids in the order the extractor produced.
        # Justifications use indexes into THIS list.
        pairs = [
            (cid_or_none, new_claims[idx])
            for idx, cid_or_none in enumerate(aligned)
        ]
        # Filter out the unaligned slots — write_justifications needs
        # claim_id strings, not None. Re-index.
        kept_indexes: dict[int, int] = {}
        compacted_pairs: list[tuple[str, dict]] = []
        for orig_idx, (cid, c) in enumerate(pairs):
            if cid is None:
                continue
            kept_indexes[orig_idx] = len(compacted_pairs)
            compacted_pairs.append((cid, c))
        compacted_justs = []
        for j in usable:
            new_idx = kept_indexes.get(j["from_claim_idx"])
            if new_idx is None:
                continue
            j2 = dict(j)
            j2["from_claim_idx"] = new_idx
            compacted_justs.append(j2)
        if not compacted_justs:
            n_processed += 1
            continue

        if args.dry_run:
            log.info(f"  [dry] would write {len(compacted_justs)} "
                     f"justifications for {eid}")
            n_processed += 1
            n_with_grounding += 1
            continue

        try:
            jstats = ingestor.write_justifications(
                claims_with_ids=compacted_pairs,
                justifications=compacted_justs,
                source_episode_id=eid,
                observed_at=ep.get("observed_at") or 0,
                kind=ep.get("kind") or "authoritative",
            )
        except Exception:
            log.exception(f"  write_justifications failed for {eid}")
            continue
        if jstats["edges_written"] > 0:
            log.info(
                f"  +{jstats['edges_written']} edges "
                f"(resolved={jstats['resolved']}, "
                f"dropped={jstats['dropped_unresolved']})"
            )
            n_with_grounding += 1
            n_edges_total += jstats["edges_written"]
        n_processed += 1

    elapsed = time.time() - t0
    log.info(
        f"done: processed {n_processed} eps in {elapsed:.0f}s, "
        f"{n_with_grounding} produced grounding edges, "
        f"{n_edges_total} edges written total"
    )
    drv.close()


def _align_claims(
    extracted: list[dict],
    existing: list[dict],
) -> list:
    """For each extracted claim, find the closest matching existing
    claim by (subject, predicate, object) text. Returns a list of
    existing claim_id-or-None aligned to ``extracted`` order."""
    out: list = []
    used: set[str] = set()
    for ec in extracted:
        ec_subj = (ec.get("subject") or "").strip().lower()
        ec_pred = (ec.get("predicate") or "").strip().lower()
        ec_obj = (ec.get("object") or "").strip().lower()
        match_id = None
        # Pass 1: exact match on all three.
        for x in existing:
            cid = x.get("claim_id")
            if not cid or cid in used:
                continue
            if ((x.get("subject") or "").strip().lower() == ec_subj
                    and (x.get("predicate") or "").strip().lower() == ec_pred
                    and (x.get("object") or "").strip().lower() == ec_obj):
                match_id = cid
                break
        # Pass 2: subject + predicate only (object may have been
        # paraphrased between extractions).
        if not match_id:
            for x in existing:
                cid = x.get("claim_id")
                if not cid or cid in used:
                    continue
                if ((x.get("subject") or "").strip().lower() == ec_subj
                        and (x.get("predicate") or "").strip().lower() == ec_pred):
                    match_id = cid
                    break
        if match_id:
            used.add(match_id)
        out.append(match_id)
    return out


if __name__ == "__main__":
    main()
