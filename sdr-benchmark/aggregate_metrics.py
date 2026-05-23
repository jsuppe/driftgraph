#!/usr/bin/env python3
"""
aggregate_metrics.py
====================
Standalone aggregator: scan a multi-seed directory for metrics_seed*.json
files and emit multi_seed.json with mean/std per system.

Doesn't touch torch — safe to run alongside an in-flight benchmark
that's still using GPU.

Usage:
    python aggregate_metrics.py results/cifar100_5seed
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _stats(values: list[float]) -> dict:
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "values": []}
    mean = sum(values) / n
    if n == 1:
        std = 0.0
    else:
        var = sum((v - mean) ** 2 for v in values) / (n - 1)  # sample std
        std = math.sqrt(var)
    return {"mean": mean, "std": std, "values": values}


def main(out_dir: Path) -> None:
    seed_pattern = re.compile(r"metrics_seed(\d+)\.json$")
    per_seed: dict[int, dict] = {}
    for p in sorted(out_dir.glob("metrics_seed*.json")):
        m = seed_pattern.search(p.name)
        if not m:
            continue
        seed = int(m.group(1))
        per_seed[seed] = json.loads(p.read_text())

    if not per_seed:
        sys.exit(f"No metrics_seed*.json under {out_dir}")

    seeds = sorted(per_seed.keys())
    systems = list(per_seed[seeds[0]].keys())

    aggregated: dict[str, dict] = {}
    for sys_name in systems:
        aa = [per_seed[s][sys_name]["average_accuracy"] for s in seeds]
        bwt = [per_seed[s][sys_name]["backward_transfer"] for s in seeds]
        fgt = [per_seed[s][sys_name]["average_forgetting"] for s in seeds]
        aggregated[sys_name] = {
            "seeds": seeds,
            "average_accuracy": _stats(aa),
            "backward_transfer": _stats(bwt),
            "average_forgetting": _stats(fgt),
        }

    summary = {
        "seeds": seeds,
        "args": {"tasks": None, "samples": None, "contrastive": False},
        "wall_times_sec": {},  # historical; would need to be parsed from logs
        "aggregated": aggregated,
    }

    out_path = out_dir / "multi_seed.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Aggregated {len(seeds)} seeds {seeds} → {out_path}")
    for sys_name in systems:
        a = aggregated[sys_name]["average_accuracy"]
        print(f"  {sys_name:<22} AA {a['mean']*100:.1f} ± {a['std']*100:.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    main(args.out_dir)
