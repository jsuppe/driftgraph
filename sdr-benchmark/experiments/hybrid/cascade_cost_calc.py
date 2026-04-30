#!/usr/bin/env python3
"""
Cascade-mode cost calculator for HybridMemory.

Cascade mode skips a Mem0 LLM extraction call when the SDR graph
classifies a new write as a pure near-duplicate ("update" action).
This script projects the cost savings as a function of:

  - duplicate_rate : fraction of writes that are pure duplicates
  - writes_per_day : ingest volume
  - cost_per_call  : marginal $ per Mem0 add() (LLM extraction +
                     embedding tokens)

Defaults are calibrated to the gpt-4o-mini run we measured:
  ~2.5s per add(), ~9k token spike per call, ~$0.005 per call.

Outputs:
  1. A sweep table over realistic duplicate rates (0%, 10%, 25%,
     50%, 75%, 90%, 95%) and ingest volumes (1k, 100k, 10M / day).
  2. Break-even threshold -- at what duplicate rate does cascade
     pay for the small operational complexity it adds?
  3. Annual-savings projection at three realistic deployment sizes.

Run:
    python cascade_cost_calc.py
    python cascade_cost_calc.py --cost-per-call 0.0025  # haiku rate
    python cascade_cost_calc.py --writes-per-day 1e7
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

DUPLICATE_RATES = [0.00, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
VOLUMES = [
    ("1k/day",  1_000,             "small SaaS app, agent traffic"),
    ("100k/day", 100_000,          "mid-size product, busy logs"),
    ("10M/day",  10_000_000,       "kernel-scale + agent fleet"),
]
DEFAULT_COST_PER_CALL = 0.005  # USD; gpt-4o-mini at the rate we observed


def annual_cost(writes_per_day: float, dup_rate: float,
                cost_per_call: float, cascade: bool) -> float:
    """Yearly $ spent on Mem0 add() calls."""
    daily_writes = writes_per_day
    if cascade:
        daily_calls = daily_writes * (1 - dup_rate)
    else:
        daily_calls = daily_writes
    return daily_calls * cost_per_call * 365


def render_sweep(cost_per_call: float):
    print(f"\nMem0 add() cost: ${cost_per_call:.4f}/call "
          f"(adjust with --cost-per-call)\n")
    print("Annual Mem0 cost (USD), cascade vs always:")
    print()
    header = (f"{'Volume':<12}{'Always':>14}" +
              "".join(f"  dup={d*100:>2.0f}%   " for d in DUPLICATE_RATES))
    print(header)
    print("-" * len(header))
    for label, writes_per_day, _ in VOLUMES:
        always = annual_cost(writes_per_day, 0, cost_per_call, cascade=False)
        row = f"{label:<12}${always:>12,.0f}"
        for d in DUPLICATE_RATES:
            cas = annual_cost(writes_per_day, d, cost_per_call, cascade=True)
            saved = always - cas
            row += f"  ${saved:>9,.0f}"
        print(row)
    print()


def render_breakeven(cost_per_call: float, ops_overhead_usd: float = 200):
    """Break-even: at what duplicate rate does cascade savings >
    one engineer-day per year of operational overhead (~$200)?"""
    print(f"Break-even threshold (cascade pays for ${ops_overhead_usd}/yr "
          f"of operational overhead):")
    for label, writes_per_day, note in VOLUMES:
        always = annual_cost(writes_per_day, 0, cost_per_call, cascade=False)
        if always == 0:
            continue
        # cas = always * (1 - d); savings = always * d. d = ops/always.
        d = ops_overhead_usd / always
        if d > 0.99:
            print(f"  {label:<12} (volume too low -- savings always < "
                  f"${ops_overhead_usd}/yr regardless of dup rate)")
        else:
            print(f"  {label:<12} duplicate_rate &gt;= "
                  f"{d*100:.2f}%   ({note})")
    print()


def render_realistic(cost_per_call: float):
    """Three plausible deployment scenarios with reasonable dup rates."""
    print("Realistic deployment scenarios (annual savings):")
    scenarios = [
        ("Agent fleet (CI loops, retries; ~30% dup)",
         100_000, 0.30),
        ("Kernel/large-codebase ingestion (low dup ~10%)",
         10_000_000, 0.10),
        ("Log-stream pre-screen (~80% dup; idempotent payloads)",
         1_000_000, 0.80),
    ]
    for desc, vol, dup in scenarios:
        a = annual_cost(vol, 0, cost_per_call, cascade=False)
        c = annual_cost(vol, dup, cost_per_call, cascade=True)
        saved = a - c
        print(f"  {desc}")
        print(f"    Always-Mem0 cost: ${a:>14,.0f}/yr")
        print(f"    Cascade cost:     ${c:>14,.0f}/yr")
        print(f"    Saved:            ${saved:>14,.0f}/yr  "
              f"({saved/a*100 if a else 0:.0f}% reduction)")
        print()


def main(args):
    cost = args.cost_per_call

    print("=" * 76)
    print("Cascade cost calculator -- HybridMemory deployment projection")
    print("=" * 76)
    render_sweep(cost)
    render_breakeven(cost)
    render_realistic(cost)

    if args.dump_json:
        rows = []
        for label, vol, _ in VOLUMES:
            always = annual_cost(vol, 0, cost, cascade=False)
            for d in DUPLICATE_RATES:
                cas = annual_cost(vol, d, cost, cascade=True)
                rows.append({
                    "volume_label": label,
                    "writes_per_day": vol,
                    "duplicate_rate": d,
                    "annual_cost_always_usd": always,
                    "annual_cost_cascade_usd": cas,
                    "annual_savings_usd": always - cas,
                })
        out = HERE / "cascade_cost_projection.json"
        out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"Detailed grid -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost-per-call", type=float,
                    default=DEFAULT_COST_PER_CALL,
                    dest="cost_per_call")
    ap.add_argument("--dump-json", action="store_true", dest="dump_json")
    main(ap.parse_args())
