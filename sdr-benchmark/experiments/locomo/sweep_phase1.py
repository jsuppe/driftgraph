#!/usr/bin/env python3
"""
Phase 1b — parameter sweep on LoCoMo.

Sweeps the three SDR-graph tuning knobs sequentially:
  1. match_threshold   (controls when spawn vs update fires)
  2. num_active        (WTA sparsity — raw bit overlap)
  3. novelty_threshold (controls when refine vs update fires)

Stage N uses the best param found in stages 1..N-1. Reuses the
embedding model across runs so the sweep is ~30 s/config instead
of ~45 s (model load takes ~15 s).

Usage:
    python sweep_phase1.py                 # full sweep, all 10 convos
    python sweep_phase1.py --convos 3      # smoke (3 convos, fast)
    python sweep_phase1.py --metric delta  # optimise Graph − RAG instead
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from phase1 import run_experiment, load_embedder  # noqa: E402


def score_from_result(res: dict, metric: str) -> float:
    """
    Convert a phase1 result dict into a scalar to maximise.
      overall   — overall graph recall
      delta     — graph recall − rag recall (overall)
      multihop  — graph recall on category 2 (multi-hop QA)
      delta_mh  — delta on category 2
    """
    if metric == "overall":
        return res["overall"]["graph_recall_mean"]
    if metric == "delta":
        return res["overall"]["delta"]
    if metric == "multihop":
        return res["by_category"].get("2", {}).get("graph_recall_mean", 0.0)
    if metric == "delta_mh":
        return res["by_category"].get("2", {}).get("delta", 0.0)
    raise ValueError(f"Unknown metric: {metric}")


def print_row(tag, res, metric):
    score = score_from_result(res, metric)
    ov = res["overall"]
    comp = res["compression"]
    print(f"  {tag:<30} "
          f"score={score:+.4f}  "
          f"g={ov['graph_recall_mean']:.3f}  "
          f"r={ov['rag_recall_mean']:.3f}  "
          f"Δ={ov['delta']:+.3f}  "
          f"compr={comp['mean']:.2f}x",
          flush=True)


def run_stage(stage_name, sweeps, fixed, embedder, convos, metric):
    print(f"\n{'='*72}\nSTAGE: {stage_name}\n{'='*72}", flush=True)
    print(f"  Fixed: {fixed}", flush=True)
    print(f"  Sweeping: {sweeps}", flush=True)
    print(flush=True)

    results = []
    for sweep_values in sweeps["values"]:
        params = {**fixed, sweeps["name"]: sweep_values}
        tag = f"stage_{stage_name}_{sweeps['name']}_{sweep_values}".replace(
            ".", "p")
        res = run_experiment(
            convos=convos,
            match_threshold=params.get("match_threshold", 0.20),
            novelty_threshold=params.get("novelty_threshold", 0.40),
            num_active=params.get("num_active", 80),
            save_json=True, tag=tag, quiet=True,
            embedder=embedder,
        )
        res["_sweep_value"] = sweep_values
        res["_sweep_param"] = sweeps["name"]
        results.append(res)
        print_row(f"{sweeps['name']}={sweep_values}", res, metric)

    best = max(results, key=lambda r: score_from_result(r, metric))
    print(f"\n  → best {sweeps['name']} = {best['_sweep_value']}  "
          f"(score={score_from_result(best, metric):+.4f})", flush=True)
    return best, results


def main(args):
    t0 = time.time()
    print(f"Phase 1b sweep  |  convos={args.convos or 'all'}  "
          f"|  metric={args.metric}")

    # Load the embedder once; reuse for every run
    embedder = load_embedder("sentence-transformers/all-MiniLM-L6-v2")

    all_results = {"stages": {}, "baseline": None}

    # Baseline (current defaults)
    print(f"\n{'='*72}\nBASELINE (current defaults)\n{'='*72}", flush=True)
    baseline = run_experiment(
        convos=args.convos, save_json=True, tag="baseline",
        quiet=True, embedder=embedder,
    )
    print_row("default (mt=0.20,n=80,nv=0.40)", baseline, args.metric)
    all_results["baseline"] = baseline

    # ── Stage 1: match_threshold ──
    best_mt, stage1 = run_stage(
        "match_threshold",
        {"name": "match_threshold",
         "values": [0.02, 0.05, 0.08, 0.12, 0.16, 0.20]},
        fixed={"num_active": 80, "novelty_threshold": 0.40},
        embedder=embedder, convos=args.convos, metric=args.metric,
    )
    all_results["stages"]["match_threshold"] = {
        "best_value": best_mt["_sweep_value"],
        "results": [{"value": r["_sweep_value"],
                     "overall": r["overall"],
                     "compression": r["compression"]}
                    for r in stage1],
    }

    # ── Stage 2: num_active (at best match_threshold) ──
    best_na, stage2 = run_stage(
        "num_active",
        {"name": "num_active",
         "values": [40, 80, 120, 160, 240]},
        fixed={"match_threshold": best_mt["_sweep_value"],
               "novelty_threshold": 0.40},
        embedder=embedder, convos=args.convos, metric=args.metric,
    )
    all_results["stages"]["num_active"] = {
        "best_value": best_na["_sweep_value"],
        "results": [{"value": r["_sweep_value"],
                     "overall": r["overall"],
                     "compression": r["compression"]}
                    for r in stage2],
    }

    # ── Stage 3: novelty_threshold (at best mt, best na) ──
    best_nv, stage3 = run_stage(
        "novelty_threshold",
        {"name": "novelty_threshold",
         "values": [0.20, 0.30, 0.40, 0.50, 0.60]},
        fixed={"match_threshold": best_mt["_sweep_value"],
               "num_active": best_na["_sweep_value"]},
        embedder=embedder, convos=args.convos, metric=args.metric,
    )
    all_results["stages"]["novelty_threshold"] = {
        "best_value": best_nv["_sweep_value"],
        "results": [{"value": r["_sweep_value"],
                     "overall": r["overall"],
                     "compression": r["compression"]}
                    for r in stage3],
    }

    best_mt_val = best_mt["_sweep_value"]
    best_na_val = best_na["_sweep_value"]
    best_nv_val = best_nv["_sweep_value"]

    # ── Final winning configuration (re-run so we have its full profile) ──
    print(f"\n{'='*72}\nFINAL BEST CONFIGURATION\n{'='*72}", flush=True)
    final = run_experiment(
        convos=args.convos,
        match_threshold=best_mt_val,
        num_active=best_na_val,
        novelty_threshold=best_nv_val,
        save_json=True, tag="final_best", quiet=True, embedder=embedder,
    )
    print(f"  mt={best_mt_val}  n={best_na_val}  nv={best_nv_val}")
    print_row("final", final, args.metric)

    # Per-category breakdown for the final
    print(f"\n  {'Cat':<6} {'Graph':>8} {'RAG':>8} {'Δ':>8} {'n':>6}")
    print(f"  {'─'*40}")
    for cat in sorted(final["by_category"].keys()):
        c = final["by_category"][cat]
        print(f"  {cat:<6} {c['graph_recall_mean']:>8.3f} "
              f"{c['rag_recall_mean']:>8.3f} {c['delta']:>+8.3f} "
              f"{c['n']:>6}")
    ov = final["overall"]
    print(f"  {'─'*40}")
    print(f"  {'over':<6} {ov['graph_recall_mean']:>8.3f} "
          f"{ov['rag_recall_mean']:>8.3f} {ov['delta']:>+8.3f} {ov['n']:>6}")
    print(f"\n  Compression: {final['compression']['mean']:.2f}x "
          f"(min={final['compression']['min']:.2f}, "
          f"max={final['compression']['max']:.2f})")

    # Baseline vs best
    print(f"\n  Baseline overall delta: {baseline['overall']['delta']:+.3f}")
    print(f"  Final    overall delta: {final['overall']['delta']:+.3f}")
    print(f"  Improvement: "
          f"{final['overall']['delta'] - baseline['overall']['delta']:+.3f}")

    all_results["final"] = {
        "params": {"match_threshold": best_mt_val,
                   "num_active": best_na_val,
                   "novelty_threshold": best_nv_val},
        "overall": final["overall"],
        "by_category": final["by_category"],
        "compression": final["compression"],
    }
    all_results["total_seconds"] = time.time() - t0

    out = HERE / "sweep_phase1_results.json"
    out.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\n  Full sweep → {out}")
    print(f"  Total time: {all_results['total_seconds']:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--convos", type=int, default=None,
                        help="Use first N conversations (default: all 10)")
    parser.add_argument("--metric", default="overall",
                        choices=["overall", "delta", "multihop", "delta_mh"],
                        help="Objective to optimise (default: overall graph recall)")
    main(parser.parse_args())
