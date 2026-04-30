#!/usr/bin/env python3
"""
False-positive review tool. Given a result JSON from eval_kernel_v1,
samples N "false positive" supersession candidates (judge said yes,
but the candidate was NOT the labeled original) and prints them
side-by-side with the actual commit text from the corpus, for manual
classification.

Manual classification target categories:
  TRUE_REVERT       — looking at the texts, the revert really does
                       supersede this candidate. The kernel ground
                       truth is incomplete.
  REVERT_CHAIN      — candidate is itself a revert of the labeled
                       original; revert-of-revert chain.
  RELATED           — candidate is meaningfully related (same
                       subsystem, overlapping change) but not
                       contradictory. Borderline.
  NOISE             — judge was simply wrong; candidate is unrelated.

Usage:
    python -m experiments.v03.fp_review \\
        experiments/v03/results/kernel_v1_xxx.json [--n 30]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
SDR_BENCH = HERE.parent.parent
CORPUS = (SDR_BENCH / "experiments" / "kernel" / "data"
          / "drivers_net_2023-01-01_2025-01-01.json")


def commit_text(c: dict, max_body: int = 500) -> str:
    body = (c.get("body") or "")[:max_body]
    return (f"{c.get('author', '')} committed: {c.get('subject', '')}.\n"
            f"  {body}")


def main(args):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print(f"Loading {args.result_path}...")
    data = json.loads(Path(args.result_path).read_text(encoding="utf-8"))

    print(f"Loading kernel V1 corpus...")
    commits = json.loads(CORPUS.read_text(encoding="utf-8"))
    by_sha = {c["sha"]: c for c in commits}

    # Build episode_id -> commit_sha mapping from detections.
    eid_to_sha: dict[str, str] = {}
    for d in data.get("detections", []):
        if "orig_episode_id" in d and "orig_sha" in d:
            eid_to_sha[d["orig_episode_id"]] = d["orig_sha"]
        if "rev_episode_id" in d and "rev_sha" in d:
            eid_to_sha[d["rev_episode_id"]] = d["rev_sha"]

    # For multi-target reverts, the same rev has multiple labeled
    # originals across multiple pair entries. Build a per-revert set of
    # labeled-original episode_ids so we don't classify them as FPs.
    rev_to_labeled_origs: dict[str, set[str]] = {}
    for d in data.get("detections", []):
        rev_to_labeled_origs.setdefault(
            d["rev_sha"], set()).add(d["orig_episode_id"])

    # Find all FP candidates: judge said yes, but the candidate
    # episode is NOT a labeled original of THIS revert (any pair).
    seen_pair_keys: set[tuple[str, str]] = set()
    fps = []
    for d in data.get("detections", []):
        rev_sha = d["rev_sha"]
        orig_sha = d["orig_sha"]
        labeled_origs_for_rev = rev_to_labeled_origs.get(rev_sha, set())
        for c in (d.get("rev_gate_candidates", []) or []):
            if not c.get("verdict_supersedes"):
                continue
            if c["episode_id"] in labeled_origs_for_rev:
                continue
            # Dedup: same rev + same candidate_episode_id appears once
            # per labeled pair of that revert; only review once.
            key = (rev_sha, c["episode_id"])
            if key in seen_pair_keys:
                continue
            seen_pair_keys.add(key)
            cand_sha = eid_to_sha.get(c["episode_id"])
            fps.append({
                "rev_sha": rev_sha,
                "labeled_orig_sha": orig_sha,
                "cand_sha_prefix": cand_sha,
                "cand_episode_id": c["episode_id"],
                "cosine": c["cosine"],
                "rationale": c.get("rationale", ""),
            })

    print(f"\nTotal FP candidates: {len(fps)}")
    if not fps:
        print("No FPs to review.")
        return

    rng = Random(args.seed)
    sample = rng.sample(fps, min(args.n, len(fps)))
    print(f"Reviewing {len(sample)} sampled FPs...\n")

    for i, f in enumerate(sample, 1):
        rev = next((c for c in commits
                    if c["sha"].startswith(f["rev_sha"])), None)
        labeled_orig = next((c for c in commits
                             if c["sha"].startswith(f["labeled_orig_sha"])),
                            None)
        cand_full = (by_sha.get(f["cand_sha_prefix"])
                     if f["cand_sha_prefix"] else None)
        if cand_full is None and f["cand_sha_prefix"]:
            cand_full = next((c for c in commits
                              if c["sha"].startswith(f["cand_sha_prefix"])),
                             None)

        print("=" * 78)
        print(f"FP #{i}/{len(sample)}  (cosine={f['cosine']:.3f})")
        print("=" * 78)
        print(f"REVERT [{f['rev_sha']}]:")
        if rev:
            print(f"  {commit_text(rev, max_body=300)}\n")
        else:
            print("  (not found in corpus)\n")
        print(f"LABELED ORIGINAL [{f['labeled_orig_sha']}]:")
        if labeled_orig:
            print(f"  {commit_text(labeled_orig, max_body=300)}\n")
        else:
            print("  (not found in corpus)\n")
        print(f"FP CANDIDATE [{f['cand_sha_prefix']}]:")
        if cand_full:
            print(f"  {commit_text(cand_full, max_body=300)}\n")
        else:
            print("  (not found in corpus)\n")
        print(f"JUDGE RATIONALE: {f['rationale'][:200]}")
        print()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("result_path")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args())
