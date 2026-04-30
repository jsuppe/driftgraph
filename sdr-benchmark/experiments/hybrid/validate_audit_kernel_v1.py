#!/usr/bin/env python3
"""
Kernel V1 revert-pair validation with audit-listener (Ollama judge).

Mirrors validate_audit_kreverts.py but on the Linux kernel V1 corpus
(drivers/net 2023-2025, 84 labeled revert pairs). For each pair we
ingest the original commit, then the revert commit, and check whether
the listener fires a supersession via SDR similarity + content-aware
Ollama judge.

Usage:
    export OPENAI_API_KEY=sk-...
    python validate_audit_kernel_v1.py
    python validate_audit_kernel_v1.py --max-pairs 10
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

CORPUS = (SDR_BENCH / "experiments" / "kernel" / "data"
          / "drivers_net_2023-01-01_2025-01-01.json")


def commit_text(c: dict, max_body: int = 1024) -> str:
    body = (c.get("body") or "")[:max_body]
    return (f"{c.get('author', '')} committed: {c.get('subject', '')}. "
            f"{body}")


def resolve_revert_pairs(commits: list[dict]) -> list[tuple[dict, dict]]:
    """For every commit with a Reverts: trailer resolving to an
    in-corpus target, build the (original, revert) pair."""
    by_sha: dict[str, dict] = {c["sha"]: c for c in commits}
    pairs: list[tuple[dict, dict]] = []
    for c in commits:
        for rev_target_prefix in (c.get("reverts") or []):
            # Reverts: trailers can use 12-char prefixes; match.
            target = None
            prefix = rev_target_prefix.lower()
            for full_sha in by_sha:
                if full_sha.lower().startswith(prefix):
                    target = by_sha[full_sha]
                    break
            if target is not None and target["sha"] != c["sha"]:
                pairs.append((target, c))
    return pairs


def main(args):
    if not CORPUS.exists():
        sys.exit(f"corpus not found: {CORPUS}")
    print(f"Loading kernel V1 corpus from {CORPUS.name}...", flush=True)
    commits = json.loads(CORPUS.read_text(encoding="utf-8"))
    print(f"  {len(commits)} commits", flush=True)

    pairs = resolve_revert_pairs(commits)
    print(f"  {len(pairs)} resolved revert pairs", flush=True)
    if args.max_pairs:
        pairs = pairs[:args.max_pairs]
        print(f"  (capped to {len(pairs)} for smoke)", flush=True)

    print(f"Building listener (judge={args.judge})...", flush=True)
    listener = build_default_stack(
        user_id=f"krev_v1_{args.judge}",
        store_text=True,
        use_nli=True,
        judge_kind=args.judge,
        ollama_model=args.ollama_model,
    )

    detections = []
    t0 = time.time()
    for i, (orig, rev) in enumerate(pairs):
        listener.add(
            [{"role": "user", "content": commit_text(orig)}],
            metadata={"sha": orig["sha"], "role": "original",
                      "subject": orig.get("subject", "")[:80]},
        )
        result = listener.add(
            [{"role": "user", "content": commit_text(rev)}],
            metadata={"sha": rev["sha"], "role": "revert",
                      "subject": rev.get("subject", "")[:80]},
        )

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
            "orig_sha": orig["sha"][:12],
            "orig_subject": orig.get("subject", "")[:80],
            "rev_sha": rev["sha"][:12],
            "rev_subject": rev.get("subject", "")[:80],
            "fired_drift": fired_drift,
            "contradiction_p": contradiction_p,
        })

        if (i + 1) % 10 == 0:
            elapsed = time.time() - t0
            n_fired = sum(1 for d in detections if d["fired_drift"])
            print(f"  [{i+1}/{len(pairs)}] fired={n_fired}/{i+1}  "
                  f"elapsed={elapsed:.0f}s", flush=True)

    elapsed = time.time() - t0
    n_fired = sum(1 for d in detections if d["fired_drift"])
    n_total = len(detections)

    print("\n" + "=" * 70)
    print(f"KERNEL V1 REVERT VALIDATION — judge={args.judge}, "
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

    misses = [d for d in detections if not d["fired_drift"]]
    if misses:
        print(f"\nMisses ({len(misses)}; first 5):")
        for d in misses[:5]:
            print(f"  pair {d['pair_idx']}: orig {d['orig_sha']} "
                  f"({d['orig_subject']!r})")
            print(f"                 rev  {d['rev_sha']} "
                  f"({d['rev_subject']!r})")

    out_path = HERE / f"audit_kernel_v1_{args.judge}.json"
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
