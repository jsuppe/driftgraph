#!/usr/bin/env python3
"""
Multi-seed Split-CIFAR-100 Benchmark
=====================================
Runs run_benchmark.py across N seeds and aggregates mean/std for
Average Accuracy, Backward Transfer, and Forgetting per system.

Usage:
    python run_multi_seed.py --seeds 42 43 44              # 3 seeds, all tasks
    python run_multi_seed.py --seeds 42 43 44 --tasks 5    # smoke test
    python run_multi_seed.py --n-seeds 5                   # 5 seeds (42..46)
"""

import argparse
import json
import sys
import time
from argparse import Namespace
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from metrics import compute_metrics


def aggregate(per_seed_metrics: dict) -> dict:
    """
    per_seed_metrics[system][seed] = metrics dict.
    Returns per-system {metric: {mean, std, values}}.
    """
    out = {}
    for sys_name, by_seed in per_seed_metrics.items():
        seeds = sorted(by_seed.keys())
        aa = np.array([by_seed[s]["average_accuracy"] for s in seeds])
        bwt = np.array([by_seed[s]["backward_transfer"] for s in seeds])
        fgt = np.array([by_seed[s]["average_forgetting"] for s in seeds])
        out[sys_name] = {
            "seeds": seeds,
            "average_accuracy": {"mean": float(aa.mean()),
                                 "std": float(aa.std(ddof=1) if len(aa) > 1 else 0.0),
                                 "values": aa.tolist()},
            "backward_transfer": {"mean": float(bwt.mean()),
                                  "std": float(bwt.std(ddof=1) if len(bwt) > 1 else 0.0),
                                  "values": bwt.tolist()},
            "average_forgetting": {"mean": float(fgt.mean()),
                                   "std": float(fgt.std(ddof=1) if len(fgt) > 1 else 0.0),
                                   "values": fgt.tolist()},
        }
    return out


def print_summary(agg: dict):
    print(f"\n{'='*78}")
    print("MULTI-SEED SUMMARY")
    print(f"{'='*78}")
    print(f"\n  {'System':<22} {'AA (mean ± std)':>20} {'BWT (mean ± std)':>20} "
          f"{'Forget (mean ± std)':>22}")
    print(f"  {'─'*84}")
    for sys_name, stats in agg.items():
        aa = stats["average_accuracy"]
        bwt = stats["backward_transfer"]
        fgt = stats["average_forgetting"]
        print(f"  {sys_name:<22} "
              f"{aa['mean']:>10.1%} ± {aa['std']:>5.1%}  "
              f"{bwt['mean']:>+9.1%} ± {bwt['std']:>5.1%}  "
              f"{fgt['mean']:>10.1%} ± {fgt['std']:>5.1%}")


def plot_aggregated(agg: dict, out_path: Path):
    """Bar chart with error bars for each metric."""
    systems = list(agg.keys())
    x = np.arange(len(systems))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = ["tab:blue" if "Graph" in n or "SDR" in n else "tab:gray"
              for n in systems]

    for ax, key, title in [
        (axes[0], "average_accuracy", "Average Accuracy"),
        (axes[1], "backward_transfer", "Backward Transfer"),
        (axes[2], "average_forgetting", "Average Forgetting"),
    ]:
        means = [agg[s][key]["mean"] for s in systems]
        stds = [agg[s][key]["std"] for s in systems]
        ax.bar(x, means, yerr=stds, color=colors, alpha=0.85,
               capsize=6, edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([s[:14] for s in systems], rotation=20, fontsize=8)
        ax.set_title(title)
        ax.grid(True, alpha=0.3, axis='y')
        if key == "backward_transfer":
            ax.axhline(y=0, color='black', linewidth=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def main(args):
    if args.dataset == "tinyimagenet":
        from run_tinyimagenet import run_benchmark
    else:
        from run_benchmark import run_benchmark

    seeds = args.seeds if args.seeds else list(range(42, 42 + args.n_seeds))
    print(f"\n{'#'*78}")
    print(f"# Multi-seed run ({args.dataset}): {len(seeds)} seeds = {seeds}")
    print(f"# tasks={args.tasks or 'all'}  samples={args.samples or 'all'}  "
          f"contrastive={args.contrastive}")
    print(f"{'#'*78}\n")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_seed_metrics = {}   # system -> seed -> metrics dict
    per_seed_matrices = {}  # system -> seed -> acc matrix
    wall_times = {}

    total_t0 = time.time()

    for seed in seeds:
        print(f"\n{'#'*78}\n# SEED {seed}\n{'#'*78}", flush=True)
        t0 = time.time()

        metrics_path = out_dir / f"metrics_seed{seed}.json"
        if metrics_path.exists() and not args.force:
            print(f"  → existing results at {metrics_path}, loading (use --force to rerun)",
                  flush=True)
            acc_matrices = {}
            for sys_name in ["SDR Graph Memory", "Graph+Contrastive",
                             "KNN (store-all)", "EWC prototypes", "Naive (no protect)"]:
                safe = sys_name.replace(" ", "_").replace("(", "").replace(")", "")
                mat_path = out_dir / f"acc_matrix_{safe}_seed{seed}.npy"
                if mat_path.exists():
                    acc_matrices[sys_name] = np.load(mat_path)
            wall_times[seed] = 0.0
        else:
            run_args = Namespace(
                tasks=args.tasks,
                samples=args.samples,
                device=args.device,
                contrastive=args.contrastive,
                online_whitening=args.online_whitening,
                seed=seed,
                out_dir=str(out_dir),
                tag_seed=True,
                no_plot=True,
            )
            acc_matrices = run_benchmark(run_args)  # noqa: F821
            wall_times[seed] = time.time() - t0

        for sys_name, mat in acc_matrices.items():
            per_seed_matrices.setdefault(sys_name, {})[seed] = mat
            per_seed_metrics.setdefault(sys_name, {})[seed] = compute_metrics(mat)

    total_elapsed = time.time() - total_t0

    # ── Aggregate and save ──
    agg = aggregate(per_seed_metrics)
    print_summary(agg)
    print(f"\n  Total wall time: {total_elapsed/60:.1f} min  "
          f"(avg {np.mean(list(wall_times.values()))/60:.1f} min/seed)")

    summary = {
        "seeds": seeds,
        "args": {"tasks": args.tasks, "samples": args.samples,
                 "contrastive": args.contrastive},
        "wall_times_sec": wall_times,
        "aggregated": agg,
    }
    with open(out_dir / "multi_seed.json", "w") as f:
        json.dump(summary, f, indent=2)

    plot_aggregated(agg, out_dir / "multi_seed.png")
    print(f"\n  Saved {out_dir}/multi_seed.json and {out_dir}/multi_seed.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-seed CL benchmark (CIFAR-100 or Tiny-ImageNet)")
    parser.add_argument("--dataset", choices=["cifar100", "tinyimagenet"],
                        default="cifar100",
                        help="Which dataset to run (default: cifar100)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Explicit seed list, e.g. --seeds 42 43 44")
    parser.add_argument("--n-seeds", type=int, default=3,
                        help="Number of consecutive seeds starting at 42 (if --seeds omitted)")
    parser.add_argument("--tasks", type=int, default=None,
                        help="Number of tasks (default: all 20)")
    parser.add_argument("--samples", type=int, default=None,
                        help="Max samples per task (default: all ~2500)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--contrastive", action="store_true")
    parser.add_argument("--online-whitening", action="store_true")
    parser.add_argument("--out-dir", type=str, default="results/multi_seed",
                        help="Output directory for per-seed files and aggregate")
    parser.add_argument("--force", action="store_true",
                        help="Rerun seeds even if their metrics file already exists")
    main(parser.parse_args())
