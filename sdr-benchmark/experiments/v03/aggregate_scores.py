#!/usr/bin/env python3
"""
Aggregate per-arm scoring agent outputs into one summary report.

Expects one file per arm in --in-dir matching pattern
`score_output_<arm>.json` with shape:
    {
      "arm": "A",
      "scores": [
        {"qid", "kind", "correctness": <0|0.5|1>,
         "provenance_fidelity": <0|1>,
         "hallucination": <0|1>,
         "notes": "..."},
        ...
      ]
    }

Produces:
  - results/bitemporal_summary_<run_id>.json
  - prints a per-arm × subset (all / drift / control) summary table.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def aggregate(per_arm: dict[str, list[dict]]) -> dict:
    out = {}
    for arm, scores in per_arm.items():
        n = len(scores)
        if n == 0:
            continue
        drift = [s for s in scores if s["kind"] == "drift"]
        ctrl = [s for s in scores if s["kind"] == "control"]
        nd, nc = max(1, len(drift)), max(1, len(ctrl))

        def m(items, key, default=0.0):
            if not items:
                return 0.0
            return sum(float(s.get(key, default)) for s in items) / len(items)

        out[arm] = {
            "n": n,
            "n_drift": len(drift),
            "n_ctrl": len(ctrl),
            "mean_correctness": m(scores, "correctness"),
            "mean_correctness_drift": m(drift, "correctness"),
            "mean_correctness_ctrl": m(ctrl, "correctness"),
            "mean_provenance_drift": m(drift, "provenance_fidelity"),
            "mean_hallucination": m(scores, "hallucination"),
            "mean_hallucination_drift": m(drift, "hallucination"),
            "mean_hallucination_ctrl": m(ctrl, "hallucination"),
        }
    return out


def main(args):
    in_dir = Path(args.in_dir)
    files = sorted(in_dir.glob("score_output_*.json"))
    if not files:
        sys.exit(f"no score_output_*.json under {in_dir}")
    per_arm: dict[str, list[dict]] = {}
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        per_arm[data["arm"]] = data["scores"]
        print(f"  loaded {f.name}: arm={data['arm']} "
              f"n={len(data['scores'])}", flush=True)
    summary = aggregate(per_arm)

    arms_order = ["A", "B1", "B2", "B3", "C"]
    arms_present = [a for a in arms_order if a in summary]

    print("\n" + "=" * 84)
    print("BITEMPORAL EXPERIMENT — per-arm summary")
    print("=" * 84)
    hdr = (f"  {'arm':<4} {'n':>4} {'drft':>4} {'ctrl':>4}   "
           f"{'all':>6} {'drift':>6} {'ctrl':>6}   "
           f"{'prov':>6}   {'halluc':>7}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for a in arms_present:
        s = summary[a]
        print(f"  {a:<4} {s['n']:>4} {s['n_drift']:>4} {s['n_ctrl']:>4}   "
              f"{s['mean_correctness']:>6.3f} "
              f"{s['mean_correctness_drift']:>6.3f} "
              f"{s['mean_correctness_ctrl']:>6.3f}   "
              f"{s['mean_provenance_drift']:>6.3f}   "
              f"{s['mean_hallucination']:>7.3f}")

    if "A" in summary and "B2" in summary:
        d = (summary["A"]["mean_correctness_drift"]
             - summary["B2"]["mean_correctness_drift"])
        c = (summary["A"]["mean_correctness_ctrl"]
             - summary["B2"]["mean_correctness_ctrl"])
        print()
        print(f"  Load-bearing A vs B2 (vanilla graph RAG, no bitemporal):")
        print(f"    drift   delta = {d:+.3f}")
        print(f"    control delta = {c:+.3f}")
        print(f"  (positive drift delta + near-zero control delta supports the "
              f"pitch's bitemporal claim)")

    run_id = time.strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out) if args.out else (
        RESULTS_DIR / f"bitemporal_summary_{run_id}.json"
    )
    out_path.write_text(json.dumps({
        "run_id": run_id,
        "n_arms": len(arms_present),
        "summary": summary,
        "per_arm_scores": per_arm,
    }, indent=2), encoding="utf-8")
    print(f"\n  Saved -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="score_outputs",
                    dest="in_dir")
    ap.add_argument("--out", default=None)
    main(ap.parse_args())
