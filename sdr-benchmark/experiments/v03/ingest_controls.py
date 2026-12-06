#!/usr/bin/env python3
"""
Append the 100 control commits to the existing kernel_v1_bitemporal_exp
schema so control questions have actual graph evidence to retrieve.

Reuses the same Ingestor configuration as eval_kernel_v1.py (structured
judge, kernel trailer adapter, entity_tau=0.72). Does NOT drop or
re-init the schema — just adds episodes.

Usage:
    DRIFTGRAPH_DB_URL=... OLLAMA_URL=http://localhost:11435 \
    python ingest_controls.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SDR_BENCH = HERE.parent.parent
sys.path.insert(0, str(SDR_BENCH))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from experiments.v03.schema import connect                       # noqa
from experiments.v03.embed import Embedder                       # noqa
from experiments.v03.extract import ClaimExtractor               # noqa
from experiments.v03.conflict import StructuralPlusOllama        # noqa
from experiments.v03.ingest import Ingestor                      # noqa
from experiments.v03.structured_judge import StructuredJudge     # noqa
from experiments.v03.kernel_adapter import KernelTrailerAdapter  # noqa


CORPUS = (SDR_BENCH / "experiments" / "kernel" / "data"
          / "drivers_net_2023-01-01_2025-01-01.json")
QUESTIONS = HERE / "bitemporal_questions_v1.json"


def commit_text(c: dict, max_body: int = 4000) -> str:
    body = (c.get("body") or "")[:max_body]
    return (f"{c.get('author', '')} committed: {c.get('subject', '')}. "
            f"{body}")


def main(args):
    if not CORPUS.exists():
        sys.exit(f"corpus missing: {CORPUS}")
    if not QUESTIONS.exists():
        sys.exit(f"questions missing: {QUESTIONS}")

    commits = json.loads(CORPUS.read_text(encoding="utf-8"))
    by_sha = {c["sha"]: c for c in commits}
    print(f"Loaded {len(commits)} commits", flush=True)

    qpayload = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    control_shas = [q["sha"] for q in qpayload["questions"]
                    if q["kind"] == "control" and q.get("sha")]
    print(f"Control shas to ingest: {len(control_shas)}", flush=True)

    ollama_url = args.ollama_url or os.environ.get(
        "OLLAMA_URL", "http://localhost:11434"
    )
    print(f"Ollama: {ollama_url}", flush=True)
    print(f"Project: {args.project}", flush=True)

    drv = connect()
    embedder = Embedder(endpoint=ollama_url)
    extractor = ClaimExtractor(endpoint=ollama_url)
    judge = StructuralPlusOllama(endpoint=ollama_url)
    ep_judge = StructuredJudge(endpoint=ollama_url)
    domain_adapter = KernelTrailerAdapter()

    ing = Ingestor(
        drv, embedder, extractor,
        conflict_judge=judge,
        episode_judge=ep_judge,
        domain_adapter=domain_adapter,
        episode_gate_min_score=0.70,
        episode_gate_topk=3,
        episode_gate_winner_takes_all=True,
        database=args.project,
    )

    n_ingested = 0
    n_skipped = 0
    t0 = time.time()
    for i, sha in enumerate(control_shas):
        c = by_sha.get(sha)
        if c is None:
            print(f"  [{i}] skip: sha {sha[:12]} not in corpus",
                  flush=True)
            n_skipped += 1
            continue
        try:
            ing.ingest_episode(
                text=commit_text(c),
                source="kernel_commit",
                metadata={"sha": sha[:12], "role": "control"},
                source_id=sha,
            )
            n_ingested += 1
        except Exception as e:
            print(f"  [{i}] ingest error on {sha[:12]}: {e!r}",
                  flush=True)
            n_skipped += 1
        if (i + 1) % 10 == 0 or i == len(control_shas) - 1:
            elapsed = time.time() - t0
            rate = (i + 1) / max(1.0, elapsed)
            eta = (len(control_shas) - i - 1) / max(rate, 1e-6)
            print(f"  [{i+1}/{len(control_shas)}] "
                  f"elapsed={elapsed:.0f}s eta={eta:.0f}s",
                  flush=True)

    elapsed = time.time() - t0
    print("\n" + "=" * 70)
    print(f"INGESTED {n_ingested} control commits ({n_skipped} skipped)")
    print(f"Wall: {elapsed:.0f}s")
    print(f"Ingest stats: {ing.stats}")
    print("=" * 70)
    drv.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="kernel_v1_bitemporal_exp")
    ap.add_argument("--ollama-url", default=None, dest="ollama_url")
    main(ap.parse_args())
