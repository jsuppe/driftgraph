#!/usr/bin/env python3
"""
update_results_tex.py
=====================
Take a multi-seed summary (results/cifar100_5seed/multi_seed.json) and
patch paper/results.tex with mean/std macros.

Usage:
    python update_results_tex.py results/cifar100_5seed/multi_seed.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


SYSTEM_TO_PREFIX = {
    "SDR Graph Memory":     "Graph",
    "KNN (store-all)":      "KNN",
    "EWC prototypes":       "EWC",
    "Naive (no protect)":   "Naive",
}


def _fmt_pct(x: float, places: int = 1) -> str:
    """Format a fraction as a percentage string with the given decimals."""
    return f"{x * 100:.{places}f}"


def _replace_macro(text: str, name: str, value: str) -> str:
    """Replace \\newcommand{\\name}{...} with the supplied value."""
    pattern = rf"(\\newcommand\{{\\{re.escape(name)}\}}\{{)[^}}]*(\}})"
    new, n = re.subn(pattern, rf"\g<1>{value}\g<2>", text)
    if n == 0:
        print(f"  WARN: macro \\{name} not found in results.tex", file=sys.stderr)
    return new


def main():
    p = argparse.ArgumentParser()
    p.add_argument("multi_seed_json", type=Path)
    p.add_argument("--results-tex", type=Path,
                   default=Path(__file__).resolve().parent.parent / "paper" / "results.tex")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the patched file without writing it.")
    args = p.parse_args()

    if not args.multi_seed_json.exists():
        sys.exit(f"missing {args.multi_seed_json}")
    if not args.results_tex.exists():
        sys.exit(f"missing {args.results_tex}")

    summary = json.loads(args.multi_seed_json.read_text())
    agg = summary["aggregated"]
    seeds = summary["seeds"]
    text = args.results_tex.read_text(encoding="utf-8")

    print(f"  Updating {args.results_tex} from {args.multi_seed_json}")
    print(f"  Seeds: {seeds}")

    # ── Per-system macros: AA, BWT, Forget (mean + std) ──
    for sys_name, prefix in SYSTEM_TO_PREFIX.items():
        if sys_name not in agg:
            print(f"  WARN: system '{sys_name}' not in multi_seed.json", file=sys.stderr)
            continue
        s = agg[sys_name]
        aa_m, aa_s = s["average_accuracy"]["mean"], s["average_accuracy"]["std"]
        bwt_m, bwt_s = s["backward_transfer"]["mean"], s["backward_transfer"]["std"]
        fgt_m, fgt_s = s["average_forgetting"]["mean"], s["average_forgetting"]["std"]

        text = _replace_macro(text, f"{prefix}AA",        _fmt_pct(aa_m))
        text = _replace_macro(text, f"{prefix}AAStd",     _fmt_pct(aa_s))
        if prefix == "Graph":
            text = _replace_macro(text, "GraphBWT",       f"{bwt_m * 100:+.1f}")
            text = _replace_macro(text, "GraphBWTStd",    _fmt_pct(bwt_s))
            text = _replace_macro(text, "GraphForget",    _fmt_pct(fgt_m))
            text = _replace_macro(text, "GraphForgetStd", _fmt_pct(fgt_s))
        elif prefix == "KNN":
            text = _replace_macro(text, "KNNBWT",         f"{bwt_m * 100:+.1f}")
            text = _replace_macro(text, "KNNForget",      _fmt_pct(fgt_m))
        elif prefix == "EWC":
            text = _replace_macro(text, "EWCBWT",         f"{bwt_m * 100:+.1f}")
            text = _replace_macro(text, "EWCForget",      _fmt_pct(fgt_m))
        elif prefix == "Naive":
            text = _replace_macro(text, "NaiveBWT",       f"{bwt_m * 100:+.1f}")
            text = _replace_macro(text, "NaiveForget",    _fmt_pct(fgt_m))

        print(f"  {prefix:>5}: AA {_fmt_pct(aa_m)}±{_fmt_pct(aa_s)}%  "
              f"BWT {bwt_m*100:+.1f}±{bwt_s*100:.1f}%  "
              f"Fgt {_fmt_pct(fgt_m)}±{_fmt_pct(fgt_s)}%")

    # ── Cross-system derived numbers ──
    if "SDR Graph Memory" in agg and "EWC prototypes" in agg:
        gap = (agg["SDR Graph Memory"]["average_accuracy"]["mean"]
               - agg["EWC prototypes"]["average_accuracy"]["mean"]) * 100
        text = _replace_macro(text, "AAGapOverEWC", f"{gap:.1f}")
        print(f"  AAGapOverEWC = {gap:.1f}")

    if "SDR Graph Memory" in agg and "KNN (store-all)" in agg:
        frac = (agg["SDR Graph Memory"]["average_accuracy"]["mean"]
                / agg["KNN (store-all)"]["average_accuracy"]["mean"]) * 100
        text = _replace_macro(text, "KNNFraction", f"{frac:.0f}")
        print(f"  KNNFraction = {frac:.0f}")

    # ── Seed bookkeeping ──
    seed_list_tex = ",".join(str(s) for s in seeds)
    text = _replace_macro(text, "NumSeeds", str(len(seeds)))
    text = _replace_macro(text, "SeedsList", seed_list_tex)
    print(f"  NumSeeds={len(seeds)}, SeedsList={seed_list_tex}")

    if args.dry_run:
        sys.stdout.write(text)
    else:
        args.results_tex.write_text(text, encoding="utf-8")
        print(f"  Wrote {args.results_tex}")


if __name__ == "__main__":
    main()
