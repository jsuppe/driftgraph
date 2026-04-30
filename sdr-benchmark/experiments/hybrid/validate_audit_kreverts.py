#!/usr/bin/env python3
"""
At-scale validation of the audit listener on the k8s revert corpus.

Where LoCoMo dialogue rarely has real contradictions, the k8s 2024
revert-pair corpus has them by construction: each revert PR was
explicitly opened to invalidate a prior merged PR. This is the
high-precision test for whether the audit listener catches real
contradictions when they exist.

For each pair, we ingest the original PR, then the revert PR, and
record whether the listener fires a supersession event (NLI / Ollama
judge says contradiction). The ideal detector fires on every pair.

Usage:
    export OPENAI_API_KEY=sk-...
    python validate_audit_kreverts.py --judge ollama
    python validate_audit_kreverts.py --judge nli
    python validate_audit_kreverts.py --judge ollama --max-pairs 10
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
sys.path.insert(0, str(HERE))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from mem0_audit_listener import build_default_stack       # noqa: E402

CORPUS = (SDR_BENCH / "experiments" / "pr_drift" / "data"
          / "pr_kubernetes_kubernetes_2024-01-01_2025-01-01.jsonl")


def pr_text(pr: dict, max_body: int = 800) -> str:
    body = (pr.get("body") or "")[:max_body]
    return (f"PR #{pr.get('number')} by {pr.get('author', '')}: "
            f"{pr.get('title', '')}. {body}")


def main(args):
    if not CORPUS.exists():
        sys.exit(f"corpus not found: {CORPUS}")
    pairs = []
    with CORPUS.open(encoding="utf-8") as fh:
        for line in fh:
            pairs.append(json.loads(line))
            if args.max_pairs and len(pairs) >= args.max_pairs:
                break
    print(f"Loaded {len(pairs)} k8s revert pairs", flush=True)

    print(f"Building listener (judge={args.judge})...", flush=True)
    listener = build_default_stack(
        user_id=f"krev_{args.judge}",
        store_text=True,
        use_nli=True,
        judge_kind=args.judge,
        ollama_model=args.ollama_model,
    )

    detections = []
    t0 = time.time()
    for i, pair in enumerate(pairs):
        orig = pair["original_pr"]
        rev = pair["revert_pr"]

        # Ingest the original PR; should be a clean ADD (no prior nodes
        # for this pair).
        listener.add(
            [{"role": "user", "content": pr_text(orig)}],
            metadata={"pr_number": orig["number"], "role": "original"},
        )
        # Ingest the revert PR; if the listener works, this should fire
        # a supersession event against the original.
        result = listener.add(
            [{"role": "user", "content": pr_text(rev)}],
            metadata={"pr_number": rev["number"], "role": "revert"},
        )

        # Did any ADD+SDR_SUPERSEDES event fire on the revert ingest?
        fired_drift = any(
            e.get("event") == "ADD+SDR_SUPERSEDES"
            for e in result.get("ledger", [])
        )
        contradiction_p = None
        for e in result.get("ledger", []):
            if e.get("event") == "ADD+SDR_SUPERSEDES":
                contradiction_p = e.get("nli_contradiction")
                break

        detections.append({
            "pair_idx": i,
            "orig_pr_num": orig["number"],
            "rev_pr_num": rev["number"],
            "fired_drift": fired_drift,
            "contradiction_p": contradiction_p,
        })

        if (i + 1) % 5 == 0:
            elapsed = time.time() - t0
            n_fired = sum(1 for d in detections if d["fired_drift"])
            print(f"  [{i+1}/{len(pairs)}] fired={n_fired}/{i+1}  "
                  f"elapsed={elapsed:.0f}s", flush=True)

    elapsed = time.time() - t0
    n_fired = sum(1 for d in detections if d["fired_drift"])
    n_total = len(detections)

    print("\n" + "=" * 70)
    print(f"K8S-REVERT VALIDATION  —  judge={args.judge}, "
          f"{n_total} pairs")
    print("=" * 70)
    print(f"  Wall time:                  {elapsed:.0f} s")
    print(f"  Pairs:                      {n_total}")
    print(f"  Drift fired:                {n_fired} / {n_total}  "
          f"({n_fired / max(1, n_total):.1%})")
    print(f"  NLI checks:                 {listener.stats['n_nli_checks']}")
    print(f"  NLI contradictions:         "
          f"{listener.stats['n_nli_contradictions']}")
    print(f"  Supersedes edges:           "
          f"{listener.stats['n_supersedes_edges']}")
    print("=" * 70)

    if detections:
        print(f"\nFirst {min(5, len(detections))} detection records:")
        for d in detections[:5]:
            mark = "FIRED " if d["fired_drift"] else "MISS  "
            p = (f" p={d['contradiction_p']:.3f}"
                 if d["contradiction_p"] is not None else "")
            print(f"  {mark} pair {d['pair_idx']}: "
                  f"orig #{d['orig_pr_num']}, rev #{d['rev_pr_num']}{p}")

    out_path = HERE / f"audit_kreverts_{args.judge}.json"
    out_path.write_text(json.dumps({
        "judge": args.judge,
        "n_pairs": n_total,
        "n_fired": n_fired,
        "fire_rate": n_fired / max(1, n_total),
        "wall_seconds": elapsed,
        "stats": listener.stats,
        "detections": detections,
    }, indent=2), encoding="utf-8")
    print(f"\nFull results -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="ollama", choices=["nli", "ollama"])
    ap.add_argument("--ollama-model", default="llama3.1:8b",
                    dest="ollama_model")
    ap.add_argument("--max-pairs", type=int, default=None,
                    dest="max_pairs")
    main(ap.parse_args())
