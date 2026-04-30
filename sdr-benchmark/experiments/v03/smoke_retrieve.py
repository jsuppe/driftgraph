#!/usr/bin/env python3
"""Smoke test: HippoRAG 2 retrieval + drift queries against whatever
data is currently in Neo4j (i.e. run AFTER eval_kernel_v1 has populated
the graph). Read-only — does not wipe."""
from __future__ import annotations

import json
import sys
import time

from experiments.v03.schema import connect
from experiments.v03.embed import Embedder
from experiments.v03.retrieve import HippoRetriever
from experiments.v03.queries import (
    active_claims_for_entity,
    claim_history_for_subject,
    episode_supersessions,
    graph_stats,
    supersession_lineage,
)


def main():
    drv = connect()
    print("Graph stats:", json.dumps(graph_stats(drv), indent=2,
                                     default=str), flush=True)

    embedder = Embedder()
    ret = HippoRetriever(drv, embedder, recall_k=20, seed_top_n=5,
                         final_k=10)

    queries = [
        "What does ena driver do with rx queue?",
        "Why was the receive buffer change reverted?",
        "Has the kfree pattern in ena_destroy_io_queues been changed?",
    ]
    for q in queries:
        print(f"\n=== Q: {q} ===", flush=True)
        t = time.time()
        results = ret.query(q, include_superseded=False)
        print(f"  {len(results)} results in {time.time()-t:.1f}s",
              flush=True)
        for r in results[:5]:
            invalid = " [SUPERSEDED]" if r.invalidated_at else ""
            print(f"  [{r.final_score:.3f}] {r.subject_text} "
                  f"-[{r.predicate_text}]-> {r.object_text}{invalid}",
                  flush=True)
            print(f"      recall={r.recall_score:.3f} "
                  f"recog={r.recognition_score:.3f} "
                  f"ppr={r.ppr_score:.3f}", flush=True)

    print("\n--- Drift queries ---", flush=True)
    # Pick the first revert episode and walk its supersessions.
    with drv.session() as s:
        sample = s.run(
            """
            MATCH (newep:Episode)-[:SUPERSEDES_EP]->(oldep:Episode)
            RETURN newep.episode_id AS rev_id, oldep.episode_id AS orig_id
            LIMIT 1
            """).single()
    if sample:
        ep_drift = episode_supersessions(drv, sample["rev_id"])
        print(f"\nepisode_supersessions({sample['rev_id'][:20]}...):",
              flush=True)
        print(f"  as_winner ({len(ep_drift['as_winner'])}):",
              ep_drift["as_winner"][:3], flush=True)
        print(f"  as_loser ({len(ep_drift['as_loser'])}):",
              ep_drift["as_loser"][:3], flush=True)

        # Pick a subject from the orig episode and show history
        with drv.session() as s:
            row = s.run(
                """MATCH (ep:Episode {episode_id: $eid})-[:OBSERVED]->(c:Claim)
                   -[:ABOUT {role: 'subject'}]->(e:Entity)
                   RETURN e.entity_id AS eid, c.subject_text AS s LIMIT 1""",
                eid=sample["orig_id"]).single()
        if row:
            print(f"\nclaim_history for {row['s']!r}:", flush=True)
            for c in claim_history_for_subject(
                    drv, entity_id=row["eid"], include_superseded=True):
                tag = " [LIVE]" if c["invalidated_at"] is None \
                                else " [SUPERSEDED]"
                print(f"  - {c['predicate_text']} -> "
                      f"{c['object_text']}{tag}", flush=True)

    # Recover one claim's full lineage walk
    with drv.session() as s:
        row = s.run(
            """MATCH (newc:Claim)-[:SUPERSEDES]->(oldc:Claim)
               RETURN newc.claim_id AS cid LIMIT 1""").single()
    if row:
        print(f"\nlineage walk from {row['cid'][:20]}...:", flush=True)
        for step in supersession_lineage(drv, row["cid"]):
            print(f"  depth {step['depth']}: {step['subject_text']} "
                  f"-[{step['predicate_text']}]-> {step['object_text']}",
                  flush=True)

    print(f"\nretriever stats: {ret.stats}", flush=True)
    drv.close()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
