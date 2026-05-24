#!/usr/bin/env python3
"""
run_ablation_multiseed.py
=========================
Drive run_ablation.py across N seeds and aggregate mean/std per config.
"""
import argparse
import json
import math
import sys
import time
from argparse import Namespace
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from run_ablation import run_ablation


def _stats(values):
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "values": []}
    mean = sum(values) / n
    std = 0.0 if n == 1 else math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    return {"mean": mean, "std": std, "values": values}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--tasks", type=int, default=10)
    p.add_argument("--samples", type=int, default=500)
    p.add_argument("--device", default="auto")
    p.add_argument("--out-dir", default="results/ablation_3seed")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_seed = {}  # seed -> {config_name: results_dict}
    t0 = time.time()
    for seed in args.seeds:
        print(f"\n{'#'*78}\n# SEED {seed}\n{'#'*78}", flush=True)
        run_args = Namespace(
            tasks=args.tasks, samples=args.samples, device=args.device,
            seed=seed, out_dir=str(out_dir), tag_seed=True,
        )
        per_seed[seed] = run_ablation(run_args)

    # ── Aggregate ──
    configs = list(next(iter(per_seed.values())).keys())
    agg = {}
    for cname in configs:
        aa = [per_seed[s][cname]["metrics"]["average_accuracy"] for s in args.seeds]
        bwt = [per_seed[s][cname]["metrics"]["backward_transfer"] for s in args.seeds]
        fgt = [per_seed[s][cname]["metrics"]["average_forgetting"] for s in args.seeds]
        nodes = [per_seed[s][cname]["nodes"] for s in args.seeds]
        agg[cname] = {
            "seeds": list(args.seeds),
            "average_accuracy": _stats(aa),
            "backward_transfer": _stats(bwt),
            "average_forgetting": _stats(fgt),
            "nodes": _stats(nodes),
        }

    elapsed = time.time() - t0
    print(f"\n{'='*78}\n3-SEED ABLATION SUMMARY ({elapsed/60:.1f} min total)\n{'='*78}")
    print(f"\n  {'Config':<25} {'AA mean±std':>14} {'BWT mean':>10} {'Fgt mean':>10} {'Nodes mean':>11}")
    print(f"  {'─'*72}")
    for cname, s in agg.items():
        aa = s["average_accuracy"]
        print(f"  {cname:<25} {aa['mean']*100:>6.1f} ± {aa['std']*100:>4.1f}% "
              f"{s['backward_transfer']['mean']*100:>+9.1f}% "
              f"{s['average_forgetting']['mean']*100:>+9.1f}% "
              f"{s['nodes']['mean']:>10.0f}")

    (out_dir / "ablation_multiseed.json").write_text(json.dumps({
        "seeds": list(args.seeds),
        "args": {"tasks": args.tasks, "samples": args.samples},
        "aggregated": agg,
        "per_seed": per_seed,
    }, indent=2, default=str))
    print(f"\n  Saved {out_dir}/ablation_multiseed.json")


if __name__ == "__main__":
    main()
