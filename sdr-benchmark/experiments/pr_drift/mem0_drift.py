#!/usr/bin/env python3
"""
Does Mem0 detect PR drift?

For each (original_pr, revert_pr) pair in the k8s corpus, feed both
PRs through a fresh Mem0 memory in chronological order and record
the event field returned by each add() call. Mem0's LLM decides
whether each new fact is ADD, UPDATE, DELETE, or NOOP relative to
existing memories.

This is the directly-comparable analog of our graph's
`spawn_confused` rate: "did Mem0's internal LLM recognize the revert
as contradicting the original?" → UPDATE or DELETE on the revert
add() means yes; ADD means no (treated as independent fact).

Fresh memory per pair so we don't confound with cross-pair
interactions. 31 pairs × 2 adds = 62 LLM extraction calls ≈ a few
cents.

Usage:
    export OPENAI_API_KEY=sk-...
    python mem0_drift.py --corpus data/pr_kubernetes_kubernetes_2024-01-01_2025-01-01.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import uuid
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def require_mem0():
    try:
        from mem0 import Memory
    except ImportError:
        print("ERROR: pip install mem0ai", file=sys.stderr)
        sys.exit(1)
    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY not set", file=sys.stderr)
        sys.exit(1)
    return Memory


def build_mem0(user_id: str, llm_model: str):
    Memory = require_mem0()
    qdrant_path = Path(tempfile.gettempdir()) / f"mem0_drift_{uuid.uuid4().hex[:8]}"
    config = {
        "llm": {"provider": "openai", "config": {"model": llm_model}},
        "embedder": {
            "provider": "huggingface",
            "config": {"model": "sentence-transformers/all-MiniLM-L6-v2"},
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": f"drift_{user_id}",
                "path": str(qdrant_path),
                "embedding_model_dims": 384,
            },
        },
    }
    return Memory.from_config(config)


def pr_messages(pr: dict) -> list[dict]:
    """One user turn per PR, title + truncated body + author prefix so
    the LLM sees the same representation our graph encodes."""
    body = (pr.get("body") or "")[:800]
    content = f"{pr.get('author','')} opened PR #{pr['number']}: {pr.get('title','')}. {body}"
    return [{"role": "user", "content": content}]


def extract_events(add_result) -> list[str]:
    """Mem0 2.x returns {"results": [{"memory":..., "event": "ADD"|"UPDATE"|...}]}.
    Older/newer versions vary. Handle a few shapes defensively."""
    if not add_result:
        return []
    results = (add_result.get("results")
               if isinstance(add_result, dict) else add_result)
    events = []
    for r in (results or []):
        if isinstance(r, dict) and r.get("event"):
            events.append(r["event"])
    return events


def run_pair(orig: dict, rev: dict, llm_model: str,
             verbose: bool = False) -> dict:
    user_id = f"pair_{orig['number']}_{rev['number']}"
    memory = build_mem0(user_id=user_id, llm_model=llm_model)

    orig_events: list[str] = []
    rev_events: list[str] = []
    try:
        r_orig = memory.add(pr_messages(orig), user_id=user_id,
                            metadata={"pr_number": orig["number"],
                                      "role": "original"})
        orig_events = extract_events(r_orig)
    except Exception as e:
        if verbose:
            print(f"    add(original #{orig['number']}) failed: {e}",
                  file=sys.stderr)

    # Small pacing — stays under TPM.
    time.sleep(0.4)

    try:
        r_rev = memory.add(pr_messages(rev), user_id=user_id,
                           metadata={"pr_number": rev["number"],
                                     "role": "revert"})
        rev_events = extract_events(r_rev)
    except Exception as e:
        if verbose:
            print(f"    add(revert #{rev['number']}) failed: {e}",
                  file=sys.stderr)

    drift_detected = any(ev in ("UPDATE", "DELETE") for ev in rev_events)
    return {
        "orig_pr":  orig["number"],
        "rev_pr":   rev["number"],
        "orig_events": orig_events,
        "rev_events":  rev_events,
        "drift_detected": drift_detected,
    }


def main(args):
    pairs = []
    with open(args.corpus, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            pairs.append((rec["original_pr"], rec["revert_pr"]))
    print(f"Loaded {len(pairs)} (original, revert) pairs from {args.corpus}",
          flush=True)

    per_pair = []
    drift_hits = 0
    event_counter = Counter()
    t0 = time.time()
    for i, (orig, rev) in enumerate(pairs):
        result = run_pair(orig, rev, llm_model=args.llm_model,
                          verbose=args.verbose)
        per_pair.append(result)
        if result["drift_detected"]:
            drift_hits += 1
        event_counter.update(result["rev_events"])
        if (i + 1) % 5 == 0 or (i + 1) == len(pairs):
            elapsed = time.time() - t0
            print(f"  [{i+1}/{len(pairs)}] drift_detected={drift_hits}  "
                  f"elapsed={elapsed:.0f}s", flush=True)

    out = {
        "corpus": args.corpus,
        "llm_model": args.llm_model,
        "n_pairs": len(pairs),
        "drift_detected": drift_hits,
        "precision": drift_hits / max(1, len(pairs)),
        "rev_event_distribution": dict(event_counter),
        "per_pair": per_pair,
    }
    out_path = Path(args.corpus).with_suffix(".mem0_drift.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n  Mem0 drift detection: "
          f"{drift_hits}/{len(pairs)} ({out['precision']:.1%})")
    print(f"  Revert-add event distribution: {dict(event_counter)}")
    print(f"  Wrote {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--llm-model", default="gpt-4o-mini", dest="llm_model")
    ap.add_argument("--verbose", action="store_true")
    main(ap.parse_args())
