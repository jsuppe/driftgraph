#!/usr/bin/env python3
"""
Pre-process the V1 kernel corpus into compact question-input batches.

Splits the heavy I/O (parsing a 16 MB corpus) from the LLM-heavy
question-construction. Outputs a single JSON file the question-gen
agent reads.

Output: experiments/v03/question_inputs_v1.json
{
    "drift_pairs": [
        {"pair_idx": 0, "orig_sha": "...", "rev_sha": "...",
         "orig_subject": "...", "orig_body_excerpt": "...",
         "rev_subject": "...",  "rev_body_excerpt": "..."},
        ...
    ],
    "control_commits": [
        {"idx": 0, "sha": "...", "subject": "...",
         "body_excerpt": "..."},
        ...
    ]
}
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SDR_BENCH = HERE.parent.parent

CORPUS_DEFAULT = (SDR_BENCH / "experiments" / "kernel" / "data"
                  / "drivers_net_2023-01-01_2025-01-01.json")
RESULTS_DIR = HERE / "results"
OUT_DEFAULT = HERE / "question_inputs_v1.json"


def excerpt(body: str, n: int = 600) -> str:
    body = (body or "").strip()
    if len(body) <= n:
        return body
    return body[:n] + "…"


def load_pairs_from_cache(results_dir: Path) -> list[tuple[str, str]]:
    cached = sorted(results_dir.glob("kernel_v1_*.json"))
    if not cached:
        return []
    latest = cached[-1]
    print(f"[pairs] from {latest.name}", flush=True)
    data = json.loads(latest.read_text(encoding="utf-8"))
    return [(d["orig_sha"], d["rev_sha"])
            for d in data.get("detections", [])
            if d.get("orig_sha") and d.get("rev_sha")]


def resolve_short_sha(short: str, by_sha: dict[str, dict]) -> str | None:
    s_low = short.lower()
    for full in by_sha:
        if full.lower().startswith(s_low):
            return full
    return None


def main(args):
    corpus_path = Path(args.corpus)
    if not corpus_path.exists():
        sys.exit(f"corpus missing: {corpus_path}")
    commits = json.loads(corpus_path.read_text(encoding="utf-8"))
    by_sha = {c["sha"]: c for c in commits}
    print(f"Loaded {len(commits)} commits", flush=True)

    short_pairs = load_pairs_from_cache(RESULTS_DIR)
    print(f"Loaded {len(short_pairs)} cached drift pairs", flush=True)

    drift_pairs = []
    for i, (o_short, r_short) in enumerate(short_pairs):
        o_full = resolve_short_sha(o_short, by_sha)
        r_full = resolve_short_sha(r_short, by_sha)
        if not o_full or not r_full:
            continue
        o, r = by_sha[o_full], by_sha[r_full]
        drift_pairs.append({
            "pair_idx": len(drift_pairs),
            "orig_sha": o_full,
            "rev_sha": r_full,
            "orig_subject": o["subject"],
            "orig_body_excerpt": excerpt(o["body"]),
            "rev_subject": r["subject"],
            "rev_body_excerpt": excerpt(r["body"]),
        })

    # Control sample: not in any pair, no Fixes/Reverts trailer.
    drift_shas = set()
    for p in drift_pairs:
        drift_shas.add(p["orig_sha"])
        drift_shas.add(p["rev_sha"])
    pool = [c for c in commits
            if c["sha"] not in drift_shas
            and not c.get("reverts")
            and not c.get("fixes")
            and len(c.get("subject", "")) > 10
            and len(c.get("body", "")) > 50]
    rng = random.Random(args.seed)
    rng.shuffle(pool)
    pool = pool[:args.n_control]
    control = [{
        "idx": i,
        "sha": c["sha"],
        "subject": c["subject"],
        "body_excerpt": excerpt(c["body"]),
    } for i, c in enumerate(pool)]

    out_path = Path(args.out)
    out_path.write_text(json.dumps({
        "drift_pairs": drift_pairs,
        "control_commits": control,
        "n_drift": len(drift_pairs),
        "n_control": len(control),
    }, indent=2), encoding="utf-8")
    print(f"Saved drift={len(drift_pairs)} control={len(control)}",
          flush=True)
    print(f"  -> {out_path}", flush=True)
    print(f"  size: {out_path.stat().st_size // 1024} KB", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CORPUS_DEFAULT))
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--n-control", type=int, default=100,
                    dest="n_control")
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args())
