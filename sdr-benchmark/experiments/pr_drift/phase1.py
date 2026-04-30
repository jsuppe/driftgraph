#!/usr/bin/env python3
"""
PR-revert drift detection — Phase 1.

Loads a corpus of (original_pr, revert_pr) pairs from pr_corpus.py,
ingests both PRs chronologically into SDRGraphMemory, and measures:

  For each revert_pr R whose target original_pr T is in the corpus,
  did SDRGraphMemory fire a `spawn_confused` action at ingest time
  for R?

This mirrors the kernel revert-pair experiment. A confusion event at
ingest time means the memory recognized R as contradicting an earlier
stored item (T) and forked a new node rather than overwriting.

Three label schemes, as in the kernel case:
  "tag"    — first label of the PR (e.g., kubernetes uses `kind/bug`,
             `sig/node`; the `Revert` on a revert-PR title becomes
             its own pseudo-tag via title-prefix fallback).
  "author" — PR author login.
  "none"   — uniform label; disables confusion. Null-result baseline.

Usage:
    python phase1.py --corpus data/pr_kubernetes_kubernetes_2024-01-01_2025-01-01.jsonl
    python phase1.py --corpus <path> --label-scheme author
    python phase1.py --corpus <path> --label-scheme none
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SDR_BENCH = HERE.parent.parent
sys.path.insert(0, str(SDR_BENCH))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from encoder import ContrastiveSDREncoder    # noqa: E402
from graph_memory import SDRGraphMemory      # noqa: E402

# Same config as kernel phase1 so results are comparable.
SDR_DIM = 2048
NUM_ACTIVE = 200
WHITEN_DIM = 256
MATCH_THRESHOLD = 0.05
NOVELTY_THRESHOLD = 0.30
LEARNING_RATE = 0.005
CONFUSION_PENALTY = 0.05
SEED = 42


# ──────────────────────────────────────────────────────────────────────
#  Corpus → chronological PR list
# ──────────────────────────────────────────────────────────────────────

def load_pair_corpus(path: Path) -> tuple[list[dict], list[tuple[int, int]]]:
    """
    Read JSONL of {revert_pr, original_pr, cite_text} records. Flatten
    to a chronologically-sorted list of unique PRs (on merged_at) and
    a list of (original_number, revert_number) target pairs.
    """
    pairs: list[tuple[int, int]] = []
    prs_by_num: dict[int, dict] = {}

    with path.open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            o = rec["original_pr"]
            r = rec["revert_pr"]
            pairs.append((o["number"], r["number"]))
            # Tag each PR with role metadata so the label scheme can
            # distinguish reverts without cheating (the role itself is
            # the "Revert:" tag we're ablating).
            prs_by_num[o["number"]] = {**o, "_role": "original",
                                       "_partner": r["number"]}
            prs_by_num[r["number"]] = {**r, "_role": "revert",
                                       "_partner": o["number"]}
    prs = sorted(prs_by_num.values(),
                 key=lambda p: (p.get("merged_at") or ""))
    return prs, pairs


def pr_text(pr: dict, max_body_chars: int = 1024) -> str:
    body = (pr.get("body") or "")[:max_body_chars]
    return (f"{pr.get('author', '')} opened PR: "
            f"{pr.get('title', '')}. {body}")


# ──────────────────────────────────────────────────────────────────────
#  Label schemes
# ──────────────────────────────────────────────────────────────────────

def label_for(pr: dict, scheme: str, label_map: dict) -> int | None:
    if scheme == "none":
        return None
    if scheme == "author":
        key = pr.get("author") or ""
    elif scheme == "tag":
        # Use the role marker as a tag proxy. "revert"-roled PRs get a
        # dedicated label; all originals share another. This is the
        # direct analog of the kernel subject-prefix `Revert:` tag and
        # gives confusion its cleanest signal — the same "tag-cheat"
        # upper bound we reported on kernel V1.
        key = pr.get("_role") or "unknown"
    elif scheme == "gh_label":
        # First GitHub label on the PR (e.g., `kind/bug`, `sig/node`).
        labels = pr.get("labels") or []
        key = labels[0] if labels else "(none)"
    else:
        raise ValueError(f"Unknown label scheme: {scheme}")
    return label_map.setdefault(key, len(label_map))


# ──────────────────────────────────────────────────────────────────────
#  Memory build + eval
# ──────────────────────────────────────────────────────────────────────

@dataclass
class Memory:
    graph: SDRGraphMemory
    sdr_enc: ContrastiveSDREncoder
    num_to_node: dict
    revert_confusion_at_ingest: dict  # PR number -> was_confused (bool)
    revert_supersedes: dict           # PR number -> node_id superseded (or None)
    revert_withdrew: dict             # PR number -> bool (Option A retraction)


def load_embedder(model_name="sentence-transformers/all-MiniLM-L6-v2"):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("pip install sentence-transformers", file=sys.stderr)
        sys.exit(1)
    return SentenceTransformer(model_name)


def embed_texts(embedder, texts: list[str]) -> np.ndarray:
    return embedder.encode(
        texts, convert_to_numpy=True, normalize_embeddings=False,
        show_progress_bar=False,
    ).astype(np.float32)


def build_memory(prs: list[dict], embedder, label_scheme: str) -> Memory:
    texts = [pr_text(p) for p in prs]
    print(f"  Embedding {len(texts)} PRs...", flush=True)
    feats = embed_texts(embedder, texts)

    sdr_enc = ContrastiveSDREncoder(
        input_dim=feats.shape[1],
        sdr_dim=SDR_DIM,
        num_active=NUM_ACTIVE,
        whiten_components=min(WHITEN_DIM, feats.shape[1] - 1),
        contrastive_lr=0.0,
        online_whitening=False,
        seed=SEED,
    )
    sdr_enc.fit(feats)

    graph = SDRGraphMemory(
        sdr_dim=SDR_DIM,
        match_threshold=MATCH_THRESHOLD,
        novelty_threshold=NOVELTY_THRESHOLD,
        max_neighbors=10,
        learning_rate=LEARNING_RATE,
        spawn_connect_k=5,
        confusion_penalty=CONFUSION_PENALTY,
        prune_after=10**9,
        prune_min_hits=1,
        seed=SEED,
    )

    label_map: dict = {}
    num_to_node: dict = {}
    revert_confused: dict = {}
    revert_supersedes: dict = {}
    revert_withdrew: dict = {}

    for idx, pr in enumerate(prs):
        sdr = sdr_enc.encode(feats[idx])
        label = label_for(pr, label_scheme, label_map)
        result = graph.learn(sdr, label=label, raw_feature=feats[idx])
        # best match at ingest time for downstream lookup
        best = graph._find_nearest(sdr, k=1)
        if best:
            num_to_node[pr["number"]] = best[0][0]
        if pr.get("_role") == "revert":
            revert_supersedes[pr["number"]] = result.get("supersedes")
            revert_withdrew[pr["number"]] = (result.get("action") == "withdraw")
            revert_confused[pr["number"]] = bool(result.get("confused", False))

    print(f"  Graph: {graph.num_nodes} nodes / {len(prs)} PRs "
          f"({len(prs)/max(1, graph.num_nodes):.2f}x compression)",
          flush=True)
    return Memory(graph=graph, sdr_enc=sdr_enc,
                  num_to_node=num_to_node,
                  revert_confusion_at_ingest=revert_confused,
                  revert_supersedes=revert_supersedes,
                  revert_withdrew=revert_withdrew)


def evaluate(pairs: list[tuple[int, int]], memory: Memory) -> dict:
    """
    Two metrics per revert pair:

      fire_rate  — did spawn_confused fire when the revert landed?
                   (the original coarse metric)

      target_correct — of the fires, did the supersession edge point
                       at the node that absorbed the actual target PR?
                       This is the stronger claim: "we detected drift
                       AND we know what it contradicted."
    """
    fired = 0
    not_fired = 0
    missing = 0
    target_correct = 0
    target_wrong = 0
    withdrew = 0
    for orig_num, rev_num in pairs:
        if rev_num not in memory.revert_confusion_at_ingest:
            missing += 1
            continue
        if memory.revert_withdrew.get(rev_num):
            withdrew += 1
        if memory.revert_confusion_at_ingest[rev_num]:
            fired += 1
            sup_node = memory.revert_supersedes.get(rev_num)
            orig_node = memory.num_to_node.get(orig_num)
            if sup_node is not None and sup_node == orig_node:
                target_correct += 1
            else:
                target_wrong += 1
        else:
            not_fired += 1
    total = fired + not_fired
    return {
        "total_resolved": total,
        "confusion_fired": fired,
        "confusion_not_fired": not_fired,
        "missing_revert_in_graph": missing,
        "precision_of_revert_on_confusion": fired / max(1, total),
        "supersedes_correct_target": target_correct,
        "supersedes_wrong_target": target_wrong,
        "precision_of_correct_supersession": target_correct / max(1, total),
        "withdrew": withdrew,  # Option A retractions
    }


# ──────────────────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────────────────

def run(corpus: Path, label_scheme: str) -> dict:
    print(f"━━━ PR-revert drift eval ━━━")
    print(f"  corpus: {corpus.name}")
    print(f"  label_scheme: {label_scheme}")

    prs, pairs = load_pair_corpus(corpus)
    print(f"  {len(prs)} unique PRs  |  {len(pairs)} revert pairs")

    embedder = load_embedder()
    t0 = time.time()
    memory = build_memory(prs, embedder, label_scheme)
    build_t = time.time() - t0
    results = evaluate(pairs, memory)

    print(f"\n  Confusion fired: "
          f"{results['confusion_fired']}/{results['total_resolved']}  "
          f"({results['precision_of_revert_on_confusion']:.1%})")
    print(f"  Supersession hit correct target: "
          f"{results['supersedes_correct_target']}/{results['total_resolved']}  "
          f"({results['precision_of_correct_supersession']:.1%})")
    print(f"  Option-A withdrawals: {results['withdrew']}")
    print(f"  Build time: {build_t:.1f}s")

    return {
        "params": {
            "corpus": str(corpus),
            "label_scheme": label_scheme,
            "sdr_dim": SDR_DIM,
            "num_active": NUM_ACTIVE,
            "match_threshold": MATCH_THRESHOLD,
            "novelty_threshold": NOVELTY_THRESHOLD,
            "seed": SEED,
        },
        "n_prs": len(prs),
        "n_pairs": len(pairs),
        "tier2_revert": results,
        "build_seconds": build_t,
    }


def main(args):
    results = run(Path(args.corpus), args.label_scheme)
    out = Path(args.corpus).with_suffix(f".phase1_{args.label_scheme}.json")
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n  Wrote results to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True,
                    help="JSONL produced by pr_corpus.py")
    ap.add_argument("--label-scheme", default="tag",
                    choices=["tag", "author", "gh_label", "none"])
    main(ap.parse_args())
