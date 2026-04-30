#!/usr/bin/env python3
"""
Evaluate Mem0-anchored drift detection on the k8s revert-pair corpus.

Runs the same 31-pair corpus through HybridMemory in two modes:

  baseline  — graph.learn() picks the drift anchor via raw SDR overlap
  anchor    — Mem0 is queried first; its top match anchors the drift check

For each mode and each label scheme (tag / author / gh_label / none),
report fire rate and correct-target precision (the supersedes edge
points at the node that absorbed the actual original PR).

Usage:
    export OPENAI_API_KEY=sk-...
    python eval_anchor.py
    python eval_anchor.py --schemes tag,author    # subset
    python eval_anchor.py --max-pairs 10          # smoke
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import uuid
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SDR_BENCH = HERE.parent.parent
sys.path.insert(0, str(SDR_BENCH))
sys.path.insert(0, str(SDR_BENCH / "experiments" / "pr_drift"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from encoder import ContrastiveSDREncoder         # noqa: E402
from graph_memory import SDRGraphMemory           # noqa: E402

# Reuse phase1 helpers so label semantics match exactly.
from phase1 import (                                # noqa: E402
    load_pair_corpus, pr_text, label_for,
    SDR_DIM, NUM_ACTIVE, WHITEN_DIM,
    MATCH_THRESHOLD, NOVELTY_THRESHOLD,
    LEARNING_RATE, CONFUSION_PENALTY, SEED,
)

CORPUS = (SDR_BENCH / "experiments" / "pr_drift" / "data"
          / "pr_kubernetes_kubernetes_2024-01-01_2025-01-01.jsonl")


# ────────────────────────────────────────────────────────────────────
#  Mem0 + embedder bootstrap
# ────────────────────────────────────────────────────────────────────

def require_mem0():
    try:
        from mem0 import Memory
    except ImportError:
        sys.exit("pip install mem0ai")
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY not set")
    return Memory


def fresh_mem0(user_id: str, llm_model: str):
    Memory = require_mem0()
    qdrant_path = Path(tempfile.gettempdir()) / f"anchor_{uuid.uuid4().hex[:8]}"
    cfg = {
        "llm": {"provider": "openai", "config": {"model": llm_model}},
        "embedder": {
            "provider": "huggingface",
            "config": {"model": "sentence-transformers/all-MiniLM-L6-v2"},
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": f"anchor_{user_id}",
                "path": str(qdrant_path),
                "embedding_model_dims": 384,
            },
        },
    }
    return Memory.from_config(cfg)


def load_embedder():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        sys.exit("pip install sentence-transformers")
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


# ────────────────────────────────────────────────────────────────────
#  One eval run
# ────────────────────────────────────────────────────────────────────

def run_one(prs: list[dict], pairs: list[tuple[int, int]],
            embedder, scheme: str, mem0_anchor: bool,
            llm_model: str) -> dict:
    """Ingest the chronologically-sorted PRs into a fresh
    HybridMemory-style stack. Returns fire rate + correct-target
    precision in the same shape as phase1.evaluate()."""
    user_id = f"{scheme}_{'anchor' if mem0_anchor else 'baseline'}_{uuid.uuid4().hex[:6]}"
    mem0 = fresh_mem0(user_id, llm_model)

    texts = [pr_text(p) for p in prs]
    feats = embedder.encode(texts, convert_to_numpy=True,
                            normalize_embeddings=False,
                            show_progress_bar=False).astype(np.float32)

    sdr_enc = ContrastiveSDREncoder(
        input_dim=feats.shape[1], sdr_dim=SDR_DIM,
        num_active=NUM_ACTIVE,
        whiten_components=min(WHITEN_DIM, feats.shape[1] - 1),
        contrastive_lr=0.0, online_whitening=False, seed=SEED,
    )
    sdr_enc.fit(feats)

    graph = SDRGraphMemory(
        sdr_dim=SDR_DIM, match_threshold=MATCH_THRESHOLD,
        novelty_threshold=NOVELTY_THRESHOLD, max_neighbors=10,
        learning_rate=LEARNING_RATE, spawn_connect_k=5,
        confusion_penalty=CONFUSION_PENALTY,
        prune_after=10**9, prune_min_hits=1, seed=SEED,
        enable_withdrawal=True,
    )

    label_map: dict = {}
    pid_to_node: dict[str, int] = {}
    revert_confused: dict[int, bool] = {}
    revert_supersedes: dict[int, int | None] = {}
    num_to_node: dict[int, int] = {}

    def mem0_anchor_node(text: str) -> int | None:
        try:
            res = mem0.search(query=text,
                              filters={"user_id": user_id}, limit=1)
        except Exception:
            return None
        items = res.get("results", res) if isinstance(res, dict) else res
        if not items:
            return None
        top = items[0]
        if not isinstance(top, dict):
            return None
        meta = top.get("metadata") or {}
        pid = meta.get("pid")
        return pid_to_node.get(pid) if pid else None

    for idx, pr in enumerate(prs):
        sdr = sdr_enc.encode(feats[idx])
        label_id = label_for(pr, scheme, label_map)

        # Mem0-anchored drift pre-check
        gres = None
        if mem0_anchor:
            anchor = mem0_anchor_node(pr_text(pr))
            if anchor is not None:
                anchor_node = graph.nodes.get(anchor)
                if (anchor_node is not None
                        and anchor_node.label is not None
                        and label_id is not None
                        and anchor_node.label != label_id):
                    gres = graph.spawn_with_supersession(
                        sdr, label=label_id,
                        supersede_node_id=anchor,
                        raw_feature=feats[idx])
        if gres is None:
            gres = graph.learn(sdr, label=label_id,
                               raw_feature=feats[idx])

        # pid_to_node + num_to_node tracking
        if (gres.get("action") == "withdraw"
                and gres.get("revalidated_ancestor") is not None):
            target_node = gres["revalidated_ancestor"]
        else:
            best = graph._find_nearest(sdr, k=1)
            target_node = best[0][0] if best else None
        if target_node is not None:
            pid_to_node[str(pr["number"])] = target_node
            num_to_node[pr["number"]] = target_node

        if pr.get("_role") == "revert":
            revert_confused[pr["number"]] = bool(gres.get("confused", False))
            revert_supersedes[pr["number"]] = gres.get("supersedes")

        # Push to Mem0 with metadata.pid for the next anchor query
        try:
            mem0.add(
                [{"role": "user", "content": pr_text(pr)}],
                user_id=user_id,
                metadata={"pid": str(pr["number"])},
            )
        except Exception as e:
            msg = str(e)
            if "rate_limit" in msg.lower():
                time.sleep(20)
                try:
                    mem0.add(
                        [{"role": "user", "content": pr_text(pr)}],
                        user_id=user_id,
                        metadata={"pid": str(pr["number"])},
                    )
                except Exception:
                    pass

    fired = not_fired = correct = wrong = 0
    for orig, rev in pairs:
        if rev not in revert_confused:
            continue
        if revert_confused[rev]:
            fired += 1
            sup = revert_supersedes.get(rev)
            if sup is not None and sup == num_to_node.get(orig):
                correct += 1
            else:
                wrong += 1
        else:
            not_fired += 1
    total = fired + not_fired
    return {
        "scheme": scheme,
        "mem0_anchor": mem0_anchor,
        "n_pairs_resolved": total,
        "fired": fired,
        "not_fired": not_fired,
        "fire_rate": fired / max(1, total),
        "correct_target": correct,
        "wrong_target": wrong,
        "correct_target_precision": correct / max(1, total),
    }


# ────────────────────────────────────────────────────────────────────
#  Main
# ────────────────────────────────────────────────────────────────────

def main(args):
    if not CORPUS.exists():
        sys.exit(f"corpus not found: {CORPUS}")
    prs, pairs = load_pair_corpus(CORPUS)
    if args.max_pairs:
        keep_nums = set()
        for orig, rev in pairs[:args.max_pairs]:
            keep_nums.update([orig, rev])
        prs = [p for p in prs if p["number"] in keep_nums]
        pairs = pairs[:args.max_pairs]
    print(f"Corpus: {len(prs)} unique PRs, {len(pairs)} revert pairs",
          flush=True)

    embedder = load_embedder()

    schemes = [s.strip() for s in args.schemes.split(",")]
    rows = []
    for scheme in schemes:
        for anchor in (False, True):
            print(f"\n━━━ scheme={scheme}  anchor={anchor} ━━━",
                  flush=True)
            t0 = time.time()
            res = run_one(prs, pairs, embedder, scheme, anchor,
                          args.llm_model)
            res["wall_seconds"] = time.time() - t0
            rows.append(res)
            print(f"  fire_rate={res['fire_rate']:.1%}  "
                  f"correct_target={res['correct_target_precision']:.1%}  "
                  f"({res['correct_target']}/{res['n_pairs_resolved']})  "
                  f"in {res['wall_seconds']:.0f}s",
                  flush=True)

    # Summary table
    print("\n" + "=" * 78)
    print(f"{'Scheme':<12}{'Mode':<10}{'Fired':>10}{'Fire rate':>12}"
          f"{'Correct':>10}{'Correct rate':>14}")
    print("=" * 78)
    for r in rows:
        mode = "anchor" if r["mem0_anchor"] else "baseline"
        print(f"{r['scheme']:<12}{mode:<10}"
              f"{r['fired']:>4}/{r['n_pairs_resolved']:<5}"
              f"{r['fire_rate']:>11.1%}"
              f"{r['correct_target']:>4}/{r['n_pairs_resolved']:<5}"
              f"{r['correct_target_precision']:>13.1%}")
    print("=" * 78)

    out = HERE / "anchor_eval.json"
    out.write_text(json.dumps({"rows": rows,
                               "params": vars(args)}, indent=2),
                   encoding="utf-8")
    print(f"\nResults -> {out}")


def main_subprocess_driver():
    """Run each scheme×mode in its own python subprocess. Avoids the
    memory accumulation that killed the original single-process run
    after ~5 model loads. Each subprocess runs `eval_anchor.py
    --single SCHEME ANCHOR` and exits cleanly."""
    import subprocess
    schemes = ["tag", "author", "gh_label", "none"]
    rows = []
    for scheme in schemes:
        for anchor in (False, True):
            tag = f"{scheme}_{'anchor' if anchor else 'baseline'}"
            print(f"\n━━━━━━ subprocess: {tag} ━━━━━━", flush=True)
            r = subprocess.run(
                [sys.executable, __file__, "--single",
                 scheme, str(int(anchor))],
                capture_output=True, text=True,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
            if r.returncode != 0:
                print(f"  subprocess FAILED rc={r.returncode}",
                      file=sys.stderr)
                print(r.stderr[-500:], file=sys.stderr)
                continue
            # The subprocess writes anchor_eval_partial.json each run.
            partial = HERE / f"anchor_partial_{tag}.json"
            if partial.exists():
                rows.append(json.loads(
                    partial.read_text(encoding="utf-8")))
                print(f"  -> {rows[-1]['fire_rate']:.1%} fire, "
                      f"{rows[-1]['correct_target_precision']:.1%} correct",
                      flush=True)
                partial.unlink()  # cleanup
    print("\n" + "=" * 78)
    print(f"{'Scheme':<12}{'Mode':<10}{'Fired':>10}{'Fire rate':>12}"
          f"{'Correct':>10}{'Correct rate':>14}")
    print("=" * 78)
    for r in rows:
        mode = "anchor" if r["mem0_anchor"] else "baseline"
        print(f"{r['scheme']:<12}{mode:<10}"
              f"{r['fired']:>4}/{r['n_pairs_resolved']:<5}"
              f"{r['fire_rate']:>11.1%}"
              f"{r['correct_target']:>4}/{r['n_pairs_resolved']:<5}"
              f"{r['correct_target_precision']:>13.1%}")
    print("=" * 78)
    out = HERE / "anchor_eval.json"
    out.write_text(json.dumps({"rows": rows, "driver": "subprocess"},
                              indent=2),
                   encoding="utf-8")
    print(f"\nResults -> {out}")


def main_single(scheme: str, anchor: bool):
    """Single scheme×mode run; writes a partial JSON file the driver
    picks up. Each call runs in a fresh interpreter so memory is fully
    reclaimed between schemes."""
    if not CORPUS.exists():
        sys.exit(f"corpus not found: {CORPUS}")
    prs, pairs = load_pair_corpus(CORPUS)
    embedder = load_embedder()
    res = run_one(prs, pairs, embedder, scheme, anchor, "gpt-4o-mini")
    tag = f"{scheme}_{'anchor' if anchor else 'baseline'}"
    out = HERE / f"anchor_partial_{tag}.json"
    out.write_text(json.dumps(res), encoding="utf-8")
    # Print to stdout for the driver's log
    print(f"  fire_rate={res['fire_rate']:.1%}  "
          f"correct_target={res['correct_target_precision']:.1%}  "
          f"({res['correct_target']}/{res['n_pairs_resolved']})",
          flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--single":
        main_single(sys.argv[2], bool(int(sys.argv[3])))
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("--schemes", default="tag,author,gh_label,none",
                        help="Comma-separated label schemes to evaluate.")
        ap.add_argument("--llm-model", default="gpt-4o-mini",
                        dest="llm_model")
        ap.add_argument("--max-pairs", type=int, default=None,
                        dest="max_pairs",
                        help="Cap pair count for a smoke test.")
        ap.add_argument("--subprocess-driver", action="store_true",
                        help="Run each scheme×mode in its own python "
                             "subprocess (recommended; avoids memory "
                             "accumulation across runs).")
        args = ap.parse_args()
        if args.subprocess_driver:
            main_subprocess_driver()
        else:
            main(args)
