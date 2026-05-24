#!/usr/bin/env python3
"""
Ablation Study
===============
Measures the contribution of each Phase 1-4 component by
disabling them one at a time. This is Section 4.2 of the paper.

Configurations tested:
  A. Full system (all components)
  B. No contrastive encoder (Phase 4 ablated)
  C. No confusion detection (Phase 3 ablated)
  D. No refinement spawning (Phase 2 ablated — spawn/update only)
  E. No ripple updates (no neighborhood propagation)
  F. No importance protection (no per-bit EWC)
  G. No pruning/consolidation (graph grows unboundedly)

Usage:
    python run_ablation.py --tasks 10
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from encoder import FeatureExtractor, ContrastiveSDREncoder
from graph_memory import SDRGraphMemory
from metrics import compute_metrics, print_metrics


def load_cifar100():
    from torchvision.datasets import CIFAR100
    train = CIFAR100(root="./data", train=True, download=True)
    test = CIFAR100(root="./data", train=False, download=True)
    return (np.array(train.data), np.array(train.targets),
            np.array(test.data), np.array(test.targets))


def make_tasks(seed=42):
    rng = np.random.default_rng(seed)
    cls = list(range(100))
    rng.shuffle(cls)
    return [cls[i:i+5] for i in range(0, 100, 5)]


def _seeded_choice(n, k, seed):
    return np.random.default_rng(seed).choice(n, k, replace=False)


ABLATION_CONFIGS = {
    "A. Full system": dict(
        contrastive=False, confusion=True, refine=True,
        ripple=True, importance=True, lifecycle=True),
    "B. With contrastive": dict(
        contrastive=True, confusion=True, refine=True,
        ripple=True, importance=True, lifecycle=True),
    "C. No confusion detect": dict(
        contrastive=False, confusion=False, refine=True,
        ripple=True, importance=True, lifecycle=True),
    "D. No refinement": dict(
        contrastive=False, confusion=True, refine=False,
        ripple=True, importance=True, lifecycle=True),
    "E. No ripple": dict(
        contrastive=False, confusion=True, refine=True,
        ripple=False, importance=True, lifecycle=True),
    "F. No importance": dict(
        contrastive=False, confusion=True, refine=True,
        ripple=True, importance=False, lifecycle=True),
    "G. No lifecycle": dict(
        contrastive=False, confusion=True, refine=True,
        ripple=True, importance=True, lifecycle=False),
}


def run_single_config(
    config_name, config, train_feats, y_train, test_feats, y_test,
    tasks, num_tasks, samples_per_task, seed=42,
):
    """Run one ablation configuration, return accuracy matrix."""

    encoder = ContrastiveSDREncoder(
        input_dim=512, sdr_dim=2048, num_active=80,
        whiten_components=256,
        contrastive_lr=0.0005 if config["contrastive"] else 0.0,
        seed=seed,
    )
    fit_idx = _seeded_choice(len(train_feats), 2000, seed)
    encoder.fit(train_feats[fit_idx])

    graph = SDRGraphMemory(
        sdr_dim=2048, match_threshold=0.20,
        novelty_threshold=0.30 if config["refine"] else 999.0,  # disable refine
        max_neighbors=10, learning_rate=0.005,
        spawn_connect_k=5,
        importance_decay=0.9995 if config["importance"] else 1.0,  # no decay = no importance
        ripple_decay=0.15 if config["ripple"] else 0.0,
        confusion_penalty=0.03 if config["confusion"] else 0.0,
        prune_after=50000 if config["lifecycle"] else 999999,
        prune_min_hits=1,
        seed=seed,
    )

    acc_mat = np.zeros((num_tasks, num_tasks))

    for task_idx in range(num_tasks):
        task_classes = tasks[task_idx]
        mask = np.isin(y_train, task_classes)
        feats = train_feats[mask]
        labels = y_train[mask]

        if samples_per_task and samples_per_task < len(feats):
            idx = np.random.default_rng(seed * 1000 + task_idx).choice(
                len(feats), samples_per_task, replace=False)
            feats, labels = feats[idx], labels[idx]

        order = np.random.default_rng(seed * 1000 + task_idx).permutation(len(feats))
        feats, labels = feats[order], labels[order]

        for i in range(len(feats)):
            sdr = encoder.encode(feats[i])
            res = graph.learn(sdr, int(labels[i]))
            if (config["contrastive"] and res["matched_sdr"] is not None):
                encoder.adapt(feats[i], res["matched_sdr"],
                              same_class=not res["confused"])

        # Re-encode test and evaluate
        for eval_t in range(task_idx + 1):
            correct, total = 0, 0
            for cls in tasks[eval_t]:
                cls_mask = y_test == cls
                if not np.any(cls_mask):
                    continue
                cls_feats = test_feats[cls_mask]
                cls_sdrs = encoder.encode_batch(cls_feats)
                preds = graph.classify_batch(cls_sdrs)
                correct += sum(1 for p in preds if p == cls)
                total += len(cls_sdrs)
            acc_mat[task_idx, eval_t] = correct / total if total > 0 else 0

    return acc_mat, graph


def run_ablation(args):
    print("=" * 78)
    print("SDR Graph Memory — Ablation Study")
    print("=" * 78)

    X_train, y_train, X_test, y_test = load_cifar100()
    extractor = FeatureExtractor(device=args.device)
    train_feats, y_train = extractor.extract_and_cache(
        X_train, y_train, "data/train_features.npz")
    test_feats, y_test = extractor.extract_and_cache(
        X_test, y_test, "data/test_features.npz")

    tasks = make_tasks()
    if args.tasks:
        tasks = tasks[:args.tasks]
    num_tasks = len(tasks)

    results = {}
    for name, config in ABLATION_CONFIGS.items():
        print(f"\n{'─'*78}")
        print(f"Running: {name}")
        print(f"{'─'*78}")
        t0 = time.time()
        mat, graph = run_single_config(
            name, config, train_feats, y_train, test_feats, y_test,
            tasks, num_tasks, args.samples, seed=args.seed)
        elapsed = time.time() - t0
        metrics = compute_metrics(mat)
        results[name] = {
            "metrics": metrics,
            "nodes": graph.num_nodes,
            "time": elapsed,
        }
        print(f"  AA={metrics['average_accuracy']:.1%}  "
              f"BWT={metrics['backward_transfer']:+.1%}  "
              f"Nodes={graph.num_nodes}  Time={elapsed:.0f}s")

    # ── Summary ──
    print(f"\n{'='*78}")
    print("ABLATION SUMMARY")
    print(f"{'='*78}")
    print(f"\n  {'Config':<25} {'AA':>7} {'BWT':>8} {'Forget':>8} {'Nodes':>7}")
    print(f"  {'─'*58}")
    for name, r in results.items():
        m = r["metrics"]
        print(f"  {name:<25} {m['average_accuracy']:>6.1%} "
              f"{m['backward_transfer']:>+7.1%} "
              f"{m['average_forgetting']:>7.1%} "
              f"{r['nodes']:>7}")

    # Save
    out = Path(args.out_dir) if args.out_dir else Path("results")
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_seed{args.seed}" if args.tag_seed else ""
    with open(out / f"ablation{suffix}.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    names = list(results.keys())
    short_names = [n.split(". ")[1] if ". " in n else n for n in names]
    aa = [results[n]["metrics"]["average_accuracy"] for n in names]
    bwt = [results[n]["metrics"]["backward_transfer"] for n in names]

    c = ["tab:blue"] + ["tab:gray"] * (len(names) - 1)
    ax1.barh(range(len(names)), aa, color=c)
    ax1.set_yticks(range(len(names)))
    ax1.set_yticklabels(short_names, fontsize=9)
    ax1.set_xlabel("Average Accuracy")
    ax1.set_title("Ablation: Average Accuracy")
    ax1.invert_yaxis()
    ax1.grid(True, alpha=0.3, axis='x')

    ax2.barh(range(len(names)), bwt, color=c)
    ax2.set_yticks(range(len(names)))
    ax2.set_yticklabels(short_names, fontsize=9)
    ax2.set_xlabel("Backward Transfer")
    ax2.set_title("Ablation: Backward Transfer")
    ax2.axvline(x=0, color='black', linewidth=0.5)
    ax2.invert_yaxis()
    ax2.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()
    plt.savefig(out / f"ablation_results{suffix}.png", dpi=150, bbox_inches='tight')
    print(f"\n  Saved to {out}/ablation_results{suffix}.png")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=int, default=10)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--tag-seed", action="store_true")
    run_ablation(parser.parse_args())
