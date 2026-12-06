#!/usr/bin/env python3
"""
Split an eval_bitemporal.py output into one scoring batch per arm.

For each arm, emits a JSON file with shape:
    {
      "arm": "A",
      "items": [
        {"qid", "kind", "expected_state", "feature_summary",
         "orig_sha", "rev_sha", "sha",
         "question", "answer"}, ...
      ]
    }

These are the inputs handed to per-arm scoring agents.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(args):
    eval_path = Path(args.eval)
    if not eval_path.exists():
        sys.exit(f"eval missing: {eval_path}")
    payload = json.loads(eval_path.read_text(encoding="utf-8"))
    records = payload["records"]
    arms = payload["arms"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    written = []
    for arm in arms:
        items = []
        for rec in records:
            arm_data = rec["arms"].get(arm, {})
            answer = arm_data.get("answer") if "answer" in arm_data else (
                f"(error: {arm_data.get('error', 'no answer')})"
            )
            items.append({
                "qid": rec["qid"],
                "kind": rec["kind"],
                "expected_state": rec["expected_state"],
                "feature_summary": rec.get("feature_summary", ""),
                "orig_sha": rec.get("orig_sha"),
                "rev_sha": rec.get("rev_sha"),
                "sha": rec.get("sha"),
                "question": rec["question"],
                "answer": answer,
            })
        out_path = out_dir / f"score_input_{arm}.json"
        out_path.write_text(json.dumps({
            "arm": arm, "n_items": len(items), "items": items,
        }, indent=2), encoding="utf-8")
        written.append((arm, len(items), out_path))
        print(f"  {arm}: {len(items)} items -> {out_path.name}",
              flush=True)
    print(f"\nWrote {len(written)} score-input files to {out_dir}",
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True,
                    help="eval_bitemporal.py output JSON")
    ap.add_argument("--out-dir", default="score_inputs",
                    dest="out_dir")
    main(ap.parse_args())
