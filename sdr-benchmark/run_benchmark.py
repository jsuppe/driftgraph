#!/usr/bin/env python3
"""
Split-CIFAR-100 Benchmark
==========================
Run the SDR Graph Memory against baselines on the standard
Split-CIFAR-100 continual learning benchmark.

Usage:
    python run_benchmark.py                    # Full run (20 tasks)
    python run_benchmark.py --tasks 5          # Quick test (5 tasks)
    python run_benchmark.py --contrastive     # Enable contrastive encoder
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

# Force UTF-8 so unicode arrows/box-drawing don't crash cp1252 consoles.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from encoder import FeatureExtractor, ContrastiveSDREncoder
from graph_memory import SDRGraphMemory
from baselines import KNNBaseline, EWCPrototypeBaseline, NaiveBaseline
from metrics import compute_metrics, print_metrics, build_accuracy_matrix


def load_cifar100():
    """Load CIFAR-100 via torchvision."""
    from torchvision.datasets import CIFAR100
    train = CIFAR100(root="./data", train=True, download=True)
    test = CIFAR100(root="./data", train=False, download=True)

    X_train = np.array(train.data)        # (50000, 32, 32, 3) uint8
    y_train = np.array(train.targets)     # (50000,) int
    X_test = np.array(test.data)          # (10000, 32, 32, 3) uint8
    y_test = np.array(test.targets)       # (10000,) int

    return X_train, y_train, X_test, y_test


def make_split_tasks(num_classes: int = 100, classes_per_task: int = 5,
                     seed: int = 42) -> list[list[int]]:
    """Create Split-CIFAR-100 task order. Returns list of class-ID lists."""
    rng = np.random.default_rng(seed)
    all_classes = list(range(num_classes))
    rng.shuffle(all_classes)
    tasks = []
    for i in range(0, num_classes, classes_per_task):
        tasks.append(all_classes[i:i + classes_per_task])
    return tasks


def run_benchmark(args):
    print("=" * 78)
    print(f"SDR Graph Memory — Split-CIFAR-100 Benchmark  (seed={args.seed})")
    print("=" * 78)

    # ── Load data ──
    X_train, y_train, X_test, y_test = load_cifar100()
    print(f"CIFAR-100: {len(X_train)} train, {len(X_test)} test, "
          f"{len(set(y_train))} classes")

    # ── Extract features ──
    print("\nExtracting ResNet-18 features...")
    extractor = FeatureExtractor(device=args.device)
    train_feats, y_train = extractor.extract_and_cache(
        X_train, y_train, "data/train_features.npz")
    test_feats, y_test = extractor.extract_and_cache(
        X_test, y_test, "data/test_features.npz")
    print(f"Features: train {train_feats.shape}, test {test_feats.shape}")

    # ── Build tasks ──
    tasks = make_split_tasks(num_classes=100, classes_per_task=5, seed=args.seed)
    if args.tasks:
        tasks = tasks[:args.tasks]
    num_tasks = len(tasks)
    print(f"\n{num_tasks} tasks, {5} classes each")
    print(f"Task order: {tasks[:5]}{'...' if num_tasks > 5 else ''}")

    # ── Init encoder ──
    # At CIFAR-100 scale, contrastive adaptation causes encoder drift
    # that hurts more than it helps. Default is frozen encoder.
    # Use --contrastive to opt in.
    use_contrastive = args.contrastive
    encoder = ContrastiveSDREncoder(
        input_dim=512, sdr_dim=2048, num_active=80,
        whiten_components=256,
        contrastive_lr=0.0005 if use_contrastive else 0.0,
        online_whitening=args.online_whitening,
        whitening_warmup=200,
        seed=args.seed,
    )
    if not args.online_whitening:
        fit_idx = np.random.default_rng(args.seed).choice(
            len(train_feats), 2000, replace=False)
        encoder.fit(train_feats[fit_idx])
        print(f"Encoder: batch whitening on 2000 samples")
    else:
        print(f"Encoder: online whitening (warmup={encoder.whitening_warmup})")
    print(f"  512d → whiten {encoder.whiten_components}d → 2048 SDR (80 active)"
          f"{' [contrastive ON]' if use_contrastive else ' [frozen]'}")

    # ── Init systems ──
    graph = SDRGraphMemory(
        sdr_dim=2048, match_threshold=0.20, novelty_threshold=0.40,
        max_neighbors=10, learning_rate=0.005, spawn_connect_k=5,
        importance_decay=0.9995, ripple_decay=0.15,
        confusion_penalty=0.05, prune_after=5000, prune_min_hits=1,
        seed=args.seed,
    )
    knn = KNNBaseline(k=7)
    ewc = EWCPrototypeBaseline(sdr_dim=2048, per_class=20, lr=0.01,
                               seed=args.seed)
    naive = NaiveBaseline(sdr_dim=2048, per_class=20, lr=0.05,
                          seed=args.seed)

    graph_name = "Graph+Contrastive" if use_contrastive else "SDR Graph Memory"
    systems = {
        graph_name: (graph, True),
        "KNN (store-all)": (knn, False),
        "EWC prototypes": (ewc, False),
        "Naive (no protect)": (naive, False),
    }

    # ── Pre-encode test by class ──
    test_sdrs_by_class = {}
    for cls in range(100):
        mask = y_test == cls
        if np.any(mask):
            test_sdrs_by_class[cls] = encoder.encode_batch(test_feats[mask])

    # ── Accuracy matrices: one per system ──
    acc_matrices = {name: np.zeros((num_tasks, num_tasks))
                    for name in systems}
    all_results = {name: [] for name in systems}

    total_t0 = time.time()

    for task_idx, task_classes in enumerate(tasks):
        print(f"\n{'━'*78}")
        print(f"Task {task_idx+1}/{num_tasks}: classes {task_classes}")
        print(f"{'━'*78}")

        # Get training data for this task
        task_mask = np.isin(y_train, task_classes)
        task_feats = train_feats[task_mask]
        task_labels = y_train[task_mask]

        task_rng = np.random.default_rng(args.seed * 1000 + task_idx)
        if args.samples and args.samples < len(task_feats):
            idx = task_rng.choice(len(task_feats), args.samples, replace=False)
            task_feats = task_feats[idx]
            task_labels = task_labels[idx]

        # Shuffle
        order = task_rng.permutation(len(task_feats))
        task_feats = task_feats[order]
        task_labels = task_labels[order]

        t0 = time.time()
        action_counts = defaultdict(int)
        confusions = 0

        # ── Train all systems ──
        for i in range(len(task_feats)):
            raw = task_feats[i]
            sdr = encoder.encode(raw)
            label = int(task_labels[i])

            # Graph (with optional encoder feedback)
            res = graph.learn(sdr, label, raw_feature=raw)
            action_counts[res["action"]] += 1
            if res["confused"]:
                confusions += 1
            if res["matched_sdr"] is not None and use_contrastive:
                encoder.adapt(raw, res["matched_sdr"],
                              same_class=not res["confused"])

            # Baselines (frozen encoder — always the same SDR)
            knn.learn(sdr, label)
            ewc.learn(sdr, label)
            naive.learn(sdr, label)

        # ── After contrastive updates: re-encode ALL graph nodes ──
        if use_contrastive:
            n_reencoded = graph.reencode_all(encoder.encode)
            print(f"  Re-encoded {n_reencoded} graph nodes after encoder update")

        elapsed = time.time() - t0
        acts_str = " ".join(f"{k}={v}" for k, v in sorted(action_counts.items()))
        print(f"  {len(task_feats)} samples | {elapsed:.1f}s | {acts_str}")
        print(f"  Graph: {graph.num_nodes} nodes | "
              f"KNN: {knn.size} | EWC: {ewc.size} | "
              f"Confusions: {confusions}")

        # Overlap diagnostic (first task only)
        if task_idx == 0 and graph.num_nodes > 5:
            # Sample some test SDRs and check overlap with graph nodes
            sample_cls = task_classes[0]
            if sample_cls in test_sdrs_by_class:
                test_sample = test_sdrs_by_class[sample_cls][:10]
                overlaps = []
                for ts in test_sample:
                    nearest = graph._find_nearest(ts, k=1)
                    if nearest:
                        overlaps.append(nearest[0][1])
                if overlaps:
                    print(f"  Overlap diagnostic: mean={np.mean(overlaps):.3f} "
                          f"min={np.min(overlaps):.3f} max={np.max(overlaps):.3f} "
                          f"(threshold={graph.match_threshold})")

        # ── Re-encode test set only if encoder changed ──
        if use_contrastive:
            for cls in range(100):
                mask = y_test == cls
                if np.any(mask):
                    test_sdrs_by_class[cls] = encoder.encode_batch(test_feats[mask])

        # ── Evaluate all systems on tasks 0..task_idx ──
        print(f"\n  {'Task':<8}", end="")
        for name in systems:
            print(f" {name[:12]:>12}", end="")
        print()
        print(f"  {'─'*60}")

        for eval_task_idx in range(task_idx + 1):
            eval_classes = tasks[eval_task_idx]
            print(f"  T{eval_task_idx:<6}", end="")

            for sys_name, (system, _) in systems.items():
                # Accuracy on this task = accuracy across its classes
                correct = 0
                total = 0
                for cls in eval_classes:
                    if cls not in test_sdrs_by_class:
                        continue
                    preds = system.classify_batch(test_sdrs_by_class[cls])
                    correct += sum(1 for p in preds if p == cls)
                    total += len(test_sdrs_by_class[cls])

                acc = correct / total if total > 0 else 0
                acc_matrices[sys_name][task_idx, eval_task_idx] = acc
                print(f" {acc:>11.0%}", end="")
            print()

        # Print averages
        print(f"  {'Avg':<8}", end="")
        for sys_name in systems:
            avg = np.mean(acc_matrices[sys_name][task_idx, :task_idx + 1])
            print(f" {avg:>11.1%}", end="")
        print()

    total_elapsed = time.time() - total_t0

    # ── Final Report ──
    print(f"\n{'='*78}")
    print(f"FINAL REPORT ({total_elapsed:.0f}s total)")
    print(f"{'='*78}")

    for name in systems:
        m = compute_metrics(acc_matrices[name])
        print_metrics(m, name)

    # Storage comparison
    print(f"\n  Storage:")
    print(f"    Graph:  {graph.num_nodes} nodes")
    print(f"    KNN:    {knn.size} stored samples")
    print(f"    EWC:    {ewc.size} prototypes")
    print(f"    Naive:  {naive.size} prototypes")
    if graph.num_nodes > 0:
        print(f"    KNN/Graph compression: {knn.size / graph.num_nodes:.1f}x")

    # Graph structure
    s = graph.summary()
    print(f"\n  Graph structure:")
    for k, v in s.items():
        if k == "nodes_per_class":
            print(f"    {k}: ({len(v)} classes represented)")
        else:
            print(f"    {k}: {v}")

    # ── Save results ──
    results_dir = Path(args.out_dir) if args.out_dir else Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"_seed{args.seed}" if args.tag_seed else ""

    # Save accuracy matrices
    for name in systems:
        safe_name = name.replace(" ", "_").replace("(", "").replace(")", "")
        np.save(results_dir / f"acc_matrix_{safe_name}{suffix}.npy",
                acc_matrices[name])

    # Save metrics as JSON
    all_metrics = {}
    for name in systems:
        all_metrics[name] = compute_metrics(acc_matrices[name])
    with open(results_dir / f"metrics{suffix}.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    # ── Plot ──
    if not args.no_plot:
        plot_benchmark(acc_matrices, systems, tasks, results_dir)

    print(f"\nResults saved to {results_dir}/")
    return acc_matrices


def plot_benchmark(acc_matrices, systems, tasks, results_dir):
    """Generate publication-quality plots."""
    num_tasks = len(tasks)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    colors = {
        "Graph+Contrastive": "tab:blue",
        "SDR Graph Memory": "tab:blue",
        "KNN (store-all)": "tab:red",
        "EWC prototypes": "tab:green",
        "Naive (no protect)": "tab:orange",
    }

    # ── Top-left: average accuracy over tasks ──
    ax = axes[0, 0]
    for name in systems:
        avgs = [np.mean(acc_matrices[name][t, :t+1])
                for t in range(num_tasks)]
        ax.plot(range(1, num_tasks + 1), avgs,
                'o-' if "Graph" in name or "SDR" in name else '--',
                color=colors.get(name, "tab:blue"),
                label=name, markersize=4,
                linewidth=2 if "Graph" in name or "SDR" in name else 1.5)
    ax.set(xlabel="Tasks learned", ylabel="Average accuracy",
           title="Average accuracy over time")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # ── Top-right: final accuracy per task ──
    ax = axes[0, 1]
    x = np.arange(num_tasks)
    width = 0.2
    for i, name in enumerate(systems):
        final = acc_matrices[name][-1, :]
        ax.bar(x + i * width, final, width, label=name,
               color=colors.get(name, "gray"), alpha=0.8)
    ax.set(xlabel="Task", ylabel="Final accuracy",
           title="Per-task accuracy after all training")
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels([str(i) for i in range(num_tasks)], fontsize=7)
    ax.legend(fontsize=6)
    ax.grid(True, alpha=0.3, axis='y')

    # ── Bottom-left: forgetting heatmap (graph) ──
    ax = axes[1, 0]
    mat = list(acc_matrices.values())[0]  # graph is always first
    # Only show lower triangle (tasks that have been learned)
    display = np.full_like(mat, np.nan)
    for i in range(num_tasks):
        for j in range(i + 1):
            display[i, j] = mat[i, j]
    im = ax.imshow(display, cmap="RdYlGn", vmin=0, vmax=1, aspect='auto')
    ax.set(xlabel="Eval task", ylabel="After training task",
           title="Graph accuracy matrix")
    plt.colorbar(im, ax=ax, shrink=0.8)

    # ── Bottom-right: backward transfer comparison ──
    ax = axes[1, 1]
    names = list(systems.keys())
    bwts = []
    for name in names:
        m = compute_metrics(acc_matrices[name])
        bwts.append(m["backward_transfer"])
    bars = ax.bar(range(len(names)), bwts,
                  color=[colors.get(n, "gray") for n in names])
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n[:15] for n in names], fontsize=7, rotation=15)
    ax.set(ylabel="Backward Transfer (BWT)",
           title="Backward Transfer (higher = less forgetting)")
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(results_dir / "benchmark_results.png",
                dpi=150, bbox_inches='tight')
    print(f"  Plot saved to {results_dir}/benchmark_results.png")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SDR Graph Memory — Split-CIFAR-100 Benchmark")
    parser.add_argument("--tasks", type=int, default=None,
                        help="Number of tasks (default: all 20)")
    parser.add_argument("--samples", type=int, default=None,
                        help="Max samples per task (default: all ~2500)")
    parser.add_argument("--device", default="auto",
                        help="PyTorch device (auto/cuda/cpu)")
    parser.add_argument("--contrastive", action="store_true",
                        help="Enable contrastive encoder adaptation (off by default)")
    parser.add_argument("--online-whitening", action="store_true",
                        help="Use incremental whitening (no data peeking)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Master RNG seed (task order, encoder, graph, baselines)")
    parser.add_argument("--out-dir", type=str, default=None,
                        help="Override results directory (default: results/)")
    parser.add_argument("--tag-seed", action="store_true",
                        help="Append _seed{N} to output filenames (for multi-seed)")
    parser.add_argument("--no-plot", action="store_true",
                        help="Skip matplotlib plotting (useful for multi-seed)")
    args = parser.parse_args()
    run_benchmark(args)
