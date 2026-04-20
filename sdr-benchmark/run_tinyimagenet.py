#!/usr/bin/env python3
"""
Split-Tiny-ImageNet Benchmark
==============================
40 tasks × 5 classes (standard CL protocol for Tiny-ImageNet).

Mirrors run_benchmark.py but uses Tiny-ImageNet (200 classes, 500
train + 50 val per class, 64x64 RGB). Same SDR pipeline, same
baselines, same metrics.

Usage:
    python run_tinyimagenet.py                    # full 40-task run
    python run_tinyimagenet.py --tasks 5 --samples 200   # smoke test
    python run_tinyimagenet.py --seed 42 --tag-seed      # multi-seed friendly
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from encoder import FeatureExtractor, ContrastiveSDREncoder
from graph_memory import SDRGraphMemory
from baselines import KNNBaseline, EWCPrototypeBaseline, NaiveBaseline
from metrics import compute_metrics, print_metrics
from tinyimagenet import load_tinyimagenet


def make_split_tasks(num_classes: int = 200, classes_per_task: int = 5,
                     seed: int = 42) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    all_classes = list(range(num_classes))
    rng.shuffle(all_classes)
    return [all_classes[i:i + classes_per_task]
            for i in range(0, num_classes, classes_per_task)]


def run_benchmark(args):
    print("=" * 78)
    print(f"SDR Graph Memory — Split-Tiny-ImageNet Benchmark  (seed={args.seed})")
    print("=" * 78)

    # ── Load data ──
    X_train, y_train, X_test, y_test = load_tinyimagenet()
    print(f"Tiny-ImageNet: {len(X_train)} train, {len(X_test)} test, "
          f"{len(set(y_train))} classes", flush=True)

    # ── Extract features ──
    print("\nExtracting ResNet-18 features...", flush=True)
    extractor = FeatureExtractor(device=args.device)
    train_feats, y_train = extractor.extract_and_cache(
        X_train, y_train, "data/tiny_train_features.npz")
    test_feats, y_test = extractor.extract_and_cache(
        X_test, y_test, "data/tiny_test_features.npz")
    print(f"Features: train {train_feats.shape}, test {test_feats.shape}",
          flush=True)

    # ── Build tasks ──
    tasks = make_split_tasks(num_classes=200, classes_per_task=5, seed=args.seed)
    if args.tasks:
        tasks = tasks[:args.tasks]
    num_tasks = len(tasks)
    num_classes_total = 200
    print(f"\n{num_tasks} tasks, 5 classes each")
    print(f"Task order: {tasks[:3]}{'...' if num_tasks > 3 else ''}", flush=True)

    # ── Init encoder ──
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
          f"{' [contrastive ON]' if use_contrastive else ' [frozen]'}",
          flush=True)

    # ── Init systems (same params as CIFAR-100) ──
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
    for cls in range(num_classes_total):
        mask = y_test == cls
        if np.any(mask):
            test_sdrs_by_class[cls] = encoder.encode_batch(test_feats[mask])

    acc_matrices = {name: np.zeros((num_tasks, num_tasks)) for name in systems}
    total_t0 = time.time()

    for task_idx, task_classes in enumerate(tasks):
        print(f"\n{'━'*78}")
        print(f"Task {task_idx+1}/{num_tasks}: classes {task_classes}", flush=True)
        print(f"{'━'*78}")

        task_mask = np.isin(y_train, task_classes)
        task_feats = train_feats[task_mask]
        task_labels = y_train[task_mask]

        task_rng = np.random.default_rng(args.seed * 1000 + task_idx)
        if args.samples and args.samples < len(task_feats):
            idx = task_rng.choice(len(task_feats), args.samples, replace=False)
            task_feats = task_feats[idx]
            task_labels = task_labels[idx]

        order = task_rng.permutation(len(task_feats))
        task_feats = task_feats[order]
        task_labels = task_labels[order]

        t0 = time.time()
        action_counts = defaultdict(int)
        confusions = 0

        for i in range(len(task_feats)):
            raw = task_feats[i]
            sdr = encoder.encode(raw)
            label = int(task_labels[i])

            res = graph.learn(sdr, label, raw_feature=raw)
            action_counts[res["action"]] += 1
            if res["confused"]:
                confusions += 1
            if res["matched_sdr"] is not None and use_contrastive:
                encoder.adapt(raw, res["matched_sdr"],
                              same_class=not res["confused"])

            knn.learn(sdr, label)
            ewc.learn(sdr, label)
            naive.learn(sdr, label)

        if use_contrastive:
            n_reencoded = graph.reencode_all(encoder.encode)
            print(f"  Re-encoded {n_reencoded} graph nodes after encoder update")

        elapsed = time.time() - t0
        acts_str = " ".join(f"{k}={v}" for k, v in sorted(action_counts.items()))
        print(f"  {len(task_feats)} samples | {elapsed:.1f}s | {acts_str}",
              flush=True)
        print(f"  Graph: {graph.num_nodes} nodes | "
              f"KNN: {knn.size} | EWC: {ewc.size} | "
              f"Confusions: {confusions}", flush=True)

        if use_contrastive:
            for cls in range(num_classes_total):
                mask = y_test == cls
                if np.any(mask):
                    test_sdrs_by_class[cls] = encoder.encode_batch(test_feats[mask])

        # Evaluate on seen tasks
        for eval_task_idx in range(task_idx + 1):
            eval_classes = tasks[eval_task_idx]
            for sys_name, (system, _) in systems.items():
                correct, total = 0, 0
                for cls in eval_classes:
                    if cls not in test_sdrs_by_class:
                        continue
                    preds = system.classify_batch(test_sdrs_by_class[cls])
                    correct += sum(1 for p in preds if p == cls)
                    total += len(test_sdrs_by_class[cls])
                acc = correct / total if total > 0 else 0
                acc_matrices[sys_name][task_idx, eval_task_idx] = acc

        # Compact per-task summary
        avgs = [f"{sn[:10]}={np.mean(acc_matrices[sn][task_idx, :task_idx+1]):.1%}"
                for sn in systems]
        print("  " + " | ".join(avgs), flush=True)

    total_elapsed = time.time() - total_t0

    print(f"\n{'='*78}")
    print(f"FINAL REPORT ({total_elapsed:.0f}s total)")
    print(f"{'='*78}")
    for name in systems:
        m = compute_metrics(acc_matrices[name])
        print_metrics(m, name)

    # ── Save ──
    results_dir = Path(args.out_dir) if args.out_dir else Path("results/tinyimagenet")
    results_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_seed{args.seed}" if args.tag_seed else ""

    for name in systems:
        safe = name.replace(" ", "_").replace("(", "").replace(")", "")
        np.save(results_dir / f"acc_matrix_{safe}{suffix}.npy",
                acc_matrices[name])

    all_metrics = {name: compute_metrics(acc_matrices[name]) for name in systems}
    with open(results_dir / f"metrics{suffix}.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    print(f"\nResults saved to {results_dir}/")
    return acc_matrices


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=int, default=None)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--contrastive", action="store_true")
    parser.add_argument("--online-whitening", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--tag-seed", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    run_benchmark(parser.parse_args())
