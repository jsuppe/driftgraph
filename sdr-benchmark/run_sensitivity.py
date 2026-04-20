#!/usr/bin/env python3
"""
Hyperparameter Sensitivity Analysis
=====================================
Sweeps the 4 most impactful parameters and measures how robust
the system is to perturbation. This is the appendix that
convinces reviewers the results aren't fragile.

Usage:
    python run_sensitivity.py              # Full sweep (~2-4 hours on GPU)
    python run_sensitivity.py --quick      # Reduced sweep (~30 min)
"""

import argparse
import json
import time
import itertools
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from encoder import ContrastiveSDREncoder
from graph_memory import SDRGraphMemory
from metrics import compute_metrics


def load_data():
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    d = load_digits()
    X = d.data.astype(np.float32) / 16.0
    y = d.target.astype(int)
    return train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)


def load_cifar_features():
    """Load CIFAR-100 with ResNet-18 features (cached)."""
    from run_benchmark import load_cifar100, FeatureExtractor
    X_train, y_train, X_test, y_test = load_cifar100()
    extractor = FeatureExtractor(device="auto")
    train_feats, y_train = extractor.extract_and_cache(
        X_train, y_train, "data/train_features.npz")
    test_feats, y_test = extractor.extract_and_cache(
        X_test, y_test, "data/test_features.npz")
    return train_feats, test_feats, y_train, y_test


def run_single(params, X_tr, y_tr, X_te, y_te, class_order,
               samples=120, input_dim=64, whiten_components=48,
               prune_after=500):
    """Run one configuration, return average accuracy after all classes."""
    encoder = ContrastiveSDREncoder(
        input_dim=input_dim, sdr_dim=2048, num_active=80,
        whiten_components=whiten_components, contrastive_lr=0.0,
    )
    fit_idx = np.random.default_rng(42).choice(len(X_tr), min(2000, len(X_tr)), replace=False)
    encoder.fit(X_tr[fit_idx])

    graph = SDRGraphMemory(
        sdr_dim=2048,
        match_threshold=params["match_threshold"],
        novelty_threshold=params["novelty_threshold"],
        learning_rate=params["learning_rate"],
        ripple_decay=params["ripple_decay"],
        max_neighbors=10, spawn_connect_k=5,
        importance_decay=0.9995, confusion_penalty=0.03,
        prune_after=prune_after, prune_min_hits=1,
    )

    # Train sequentially
    for digit in class_order:
        mask = y_tr == digit
        idxs = np.where(mask)[0][:samples]
        np.random.default_rng(digit).shuffle(idxs)
        for idx in idxs:
            sdr = encoder.encode(X_tr[idx])
            graph.learn(sdr, label=digit)

    # Evaluate on all classes
    accs = []
    for digit in class_order:
        mask = y_te == digit
        idxs = np.where(mask)[0][:50]
        sdrs = encoder.encode_batch(X_te[idxs])
        preds = graph.classify_batch(sdrs)
        acc = sum(1 for p in preds if p == digit) / len(preds)
        accs.append(acc)

    return {
        "avg_accuracy": np.mean(accs),
        "min_accuracy": np.min(accs),
        "nodes": graph.num_nodes,
        "params": params.copy(),
    }


def run_sweep(args):
    print("Hyperparameter Sensitivity Analysis")
    print("=" * 60)

    if getattr(args, 'cifar', False):
        print("Mode: CIFAR-100 (ResNet-18 features)")
        X_tr, X_te, y_tr, y_te = load_cifar_features()
        num_tasks = args.tasks or 20
        samples = args.samples or 2500
        # Flatten task order into class list
        from run_benchmark import make_split_tasks
        tasks = make_split_tasks(100, 5, seed=42)[:num_tasks]
        class_order = [c for task in tasks for c in task]
        input_dim = 512
        whiten_components = 256
        prune_after = 50000
        print(f"Tasks: {num_tasks}, samples/task: {samples}, classes: {len(class_order)}")
        # Use CIFAR-tuned defaults
        defaults = {
            "match_threshold": 0.20,
            "novelty_threshold": 0.30,
            "learning_rate": 0.005,
            "ripple_decay": 0.15,
        }
        sweep_ranges = {
            "match_threshold": [0.15, 0.20, 0.30, 0.40],
            "novelty_threshold": [0.20, 0.30, 0.45],
            "learning_rate": [0.001, 0.005, 0.02],
            "ripple_decay": [0.0, 0.15, 0.40],
        }
    else:
        X_tr, X_te, y_tr, y_te = load_data()
        class_order = list(range(10))
        samples = 120
        input_dim = 64
        whiten_components = 48
        prune_after = 500

        defaults = {
            "match_threshold": 0.35,
            "novelty_threshold": 0.30,
            "learning_rate": 0.005,
            "ripple_decay": 0.15,
        }

        if args.quick:
            sweep_ranges = {
                "match_threshold": [0.25, 0.35, 0.50],
                "novelty_threshold": [0.20, 0.30, 0.45],
                "learning_rate": [0.001, 0.005, 0.02],
                "ripple_decay": [0.0, 0.15, 0.40],
            }
        else:
            sweep_ranges = {
                "match_threshold": [0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60],
                "novelty_threshold": [0.15, 0.20, 0.25, 0.30, 0.35, 0.45, 0.60],
                "learning_rate": [0.001, 0.002, 0.005, 0.01, 0.02, 0.05],
                "ripple_decay": [0.0, 0.05, 0.10, 0.15, 0.25, 0.40],
            }

    results = {}

    # Sweep each parameter independently (holding others at default)
    for param_name, values in sweep_ranges.items():
        print(f"\nSweeping {param_name}: {values}")
        results[param_name] = []

        for val in values:
            params = defaults.copy()
            params[param_name] = val
            t0 = time.time()
            result = run_single(params, X_tr, y_tr, X_te, y_te, class_order,
                                samples=samples, input_dim=input_dim,
                                whiten_components=whiten_components,
                                prune_after=prune_after)
            elapsed = time.time() - t0
            results[param_name].append(result)
            print(f"  {param_name}={val:.3f} → AA={result['avg_accuracy']:.1%} "
                  f"min={result['min_accuracy']:.1%} "
                  f"nodes={result['nodes']} ({elapsed:.1f}s)")

    # Summary: sensitivity score (std of AA across sweep values)
    print(f"\n{'='*60}")
    print("Sensitivity Summary")
    print(f"{'='*60}")
    print(f"\n  {'Parameter':<25} {'Mean AA':>8} {'Std AA':>8} {'Range':>8}")
    print(f"  {'─'*52}")

    sensitivities = {}
    for param_name, res_list in results.items():
        aas = [r["avg_accuracy"] for r in res_list]
        mean_aa = np.mean(aas)
        std_aa = np.std(aas)
        range_aa = max(aas) - min(aas)
        sensitivities[param_name] = std_aa
        print(f"  {param_name:<25} {mean_aa:>7.1%} {std_aa:>7.1%} {range_aa:>7.1%}")

    most_sensitive = max(sensitivities, key=sensitivities.get)
    least_sensitive = min(sensitivities, key=sensitivities.get)
    print(f"\n  Most sensitive:  {most_sensitive}")
    print(f"  Least sensitive: {least_sensitive}")

    # Save
    out = Path("results")
    out.mkdir(exist_ok=True)
    with open(out / "sensitivity.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (param_name, res_list) in zip(axes.flat, results.items()):
        vals = [r["params"][param_name] for r in res_list]
        aas = [r["avg_accuracy"] for r in res_list]
        nodes = [r["nodes"] for r in res_list]

        ax.plot(vals, aas, 'o-', color='tab:blue', linewidth=2, markersize=6)
        ax.axvline(x=defaults[param_name], color='red', linestyle='--',
                   alpha=0.5, label=f'default={defaults[param_name]}')
        ax.set_xlabel(param_name)
        ax.set_ylabel("Average accuracy")
        ax.set_title(f"Sensitivity: {param_name}")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        ax2 = ax.twinx()
        ax2.plot(vals, nodes, 's--', color='tab:orange', markersize=4, alpha=0.6)
        ax2.set_ylabel("Nodes", color='tab:orange')
        ax2.tick_params(axis='y', labelcolor='tab:orange')

    plt.tight_layout()
    plt.savefig(out / "sensitivity_results.png", dpi=150, bbox_inches='tight')
    print(f"\n  Plot saved to {out}/sensitivity_results.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="Quick sweep on digits dataset")
    parser.add_argument("--cifar", action="store_true",
                        help="Run on CIFAR-100 (much slower, more meaningful)")
    parser.add_argument("--tasks", type=int, default=None,
                        help="Number of CIFAR-100 tasks (default: 20)")
    parser.add_argument("--samples", type=int, default=None,
                        help="Max samples per task (default: all ~2500)")
    args = parser.parse_args()
    if args.tasks or args.samples:
        args.cifar = True  # --tasks or --samples implies CIFAR mode
    run_sweep(args)
