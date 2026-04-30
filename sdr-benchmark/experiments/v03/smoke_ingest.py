#!/usr/bin/env python3
"""Smoke test: ingest two related episodes (a kernel commit + its
revert) and verify the second triggers a SUPERSEDES edge."""
from __future__ import annotations

import json
import sys
import time

from experiments.v03.schema import connect, drop_all, init_schema
from experiments.v03.embed import Embedder
from experiments.v03.extract import ClaimExtractor
from experiments.v03.conflict import (
    EpisodeOllamaJudge,
    StructuralPlusOllama,
)
from experiments.v03.ingest import Ingestor


def main():
    drv = connect()
    drop_all(drv)
    init_schema(drv)

    embedder = Embedder()
    extractor = ClaimExtractor()
    judge = StructuralPlusOllama()
    ep_judge = EpisodeOllamaJudge()
    ing = Ingestor(drv, embedder, extractor,
                   conflict_judge=judge, episode_judge=ep_judge)

    # 1. Original kernel commit
    orig_text = (
        "net: ena: Add support for receive buffer queue caching. "
        "Introduce a small per-CPU cache that holds rx queue entries "
        "for re-use, reducing kfree/kalloc churn on the hot path."
    )
    r1 = ing.ingest_episode(text=orig_text, source="kernel_commit",
                            metadata={"sha": "aaaa1111"})
    print(f"[orig] claims={r1.n_claims} supersedes={r1.n_supersedes} "
          f"elapsed={r1.elapsed_ms}ms", flush=True)

    # 2. The revert
    rev_text = (
        "Revert 'net: ena: Add support for receive buffer queue caching'. "
        "The per-CPU rx queue cache introduced double-free bugs under "
        "heavy load. Reverting until a safer design is ready."
    )
    r2 = ing.ingest_episode(text=rev_text, source="kernel_commit",
                            metadata={"sha": "bbbb2222",
                                      "reverts": "aaaa1111"})
    print(f"[revert] claims={r2.n_claims} supersedes={r2.n_supersedes} "
          f"elapsed={r2.elapsed_ms}ms", flush=True)
    if r2.superseded:
        print("  superseded pairs:", r2.superseded, flush=True)

    print("\nstats:", json.dumps(ing.stats, indent=2,
                                 default=lambda x: round(float(x), 3)),
          flush=True)
    print("judge: calls=", judge.calls, "llm=", judge.llm_calls,
          "structural=", judge.structural_decisions, flush=True)

    # Quick Cypher peek
    with drv.session() as s:
        n_claims = s.run("MATCH (c:Claim) RETURN count(c) AS n").single()["n"]
        n_sup = s.run(
            "MATCH ()-[r:SUPERSEDES]->() RETURN count(r) AS n"
        ).single()["n"]
        n_inv = s.run(
            "MATCH (c:Claim) WHERE c.invalidated_at IS NOT NULL "
            "RETURN count(c) AS n"
        ).single()["n"]
        n_ent = s.run("MATCH (e:Entity) RETURN count(e) AS n").single()["n"]
        n_pred = s.run(
            "MATCH (p:Predicate) RETURN count(p) AS n"
        ).single()["n"]
    print(f"\nGraph state: claims={n_claims} sup_edges={n_sup} "
          f"invalidated={n_inv} entities={n_ent} predicates={n_pred}",
          flush=True)
    drv.close()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.time()
    main()
    print(f"\ntotal wall: {time.time() - t0:.1f}s", flush=True)
