#!/bin/bash
# run_phase24_reeval.sh
#
# Re-evaluate Phase 2-4 experiments under current code
# (post-3bec974 lazy bit_importance + 513cbec bit-packed sdr_index).
# Driven by bash because PowerShell+TaskScheduler+redirect kept failing.
#
# Each step:
#   - cd to its experiment dir
#   - run dev/.venv's python with -X utf8
#   - redirect to <name>.log / <name>.err
#   - touch <name>.flag on success
# Skips a step if its .flag already exists (resume-friendly).

set -u
ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT="$ROOT/results/phase24_reeval"
mkdir -p "$OUT"

PY='/c/Users/<win-user>/dev/sdr-graph-memory/sdr-benchmark/.venv/Scripts/python.exe'
[ -x "$PY" ] || { echo "venv python not found at $PY"; exit 2; }

OVERALL="$OUT/overall.log"
echo "=== Phase 2-4 re-eval started $(date '+%Y-%m-%d %H:%M:%S %z') ===" > "$OVERALL"

run_step() {
    local name="$1" cwd="$2" out="$3"; shift 3
    local log="$OUT/$out.log" err="$OUT/$out.err" flag="$OUT/$out.flag"
    if [ -f "$flag" ]; then
        echo "[$name] skip (flag exists)" | tee -a "$OVERALL"
        return
    fi
    echo "[$name] starting at $(date '+%H:%M:%S')" | tee -a "$OVERALL"
    (cd "$cwd" && "$PY" -X utf8 "$@") > "$log" 2> "$err"
    local exit=$?
    echo "[$name] exit=$exit at $(date '+%H:%M:%S')" | tee -a "$OVERALL"
    if [ "$exit" -eq 0 ]; then date '+%Y-%m-%d %H:%M:%S' > "$flag"; fi
}

KERNEL="$ROOT/experiments/kernel"
LME="$ROOT/experiments/longmemeval"
LOCOMO="$ROOT/experiments/locomo"
V1='data/drivers_net_2023-01-01_2025-01-01.json'
V2A='data/drivers_net_2020-01-01_2025-01-01.json'

# Quick (~7 min each)
run_step 'V1 tag labels'    "$KERNEL" 'v1_tag'     phase1.py --corpus "$V1"  --label-scheme tag    --out "$OUT/v1_tag.json"
run_step 'V1 author labels' "$KERNEL" 'v1_author'  phase1.py --corpus "$V1"  --label-scheme author --out "$OUT/v1_author.json"
run_step 'V1 no labels'     "$KERNEL" 'v1_nolabel' phase1.py --corpus "$V1"  --no-label             --out "$OUT/v1_nolabel.json"

# Medium
run_step 'LongMemEval labeled' "$LME" 'lme_labeled' phase1.py
run_step 'LongMemEval nolabel' "$LME" 'lme_nolabel' phase1.py --no-label

run_step 'V2a tag labels' "$KERNEL" 'v2a_tag' phase1.py --corpus "$V2A" --label-scheme tag --out "$OUT/v2a_tag.json"

# Slow (~few hours)
run_step 'LoCoMo tuned config' "$LOCOMO" 'locomo' phase1.py --match-threshold 0.05 --novelty-threshold 0.30 --num-active 160 --tag _2026reeval

echo "=== Phase 2-4 re-eval finished $(date '+%Y-%m-%d %H:%M:%S %z') ===" | tee -a "$OVERALL"
date '+%Y-%m-%d %H:%M:%S' > "$OUT/all_done.flag"
