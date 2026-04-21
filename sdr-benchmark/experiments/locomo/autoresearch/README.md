# AutoResearch on LoCoMo

Karpathy-style autonomous research loop for improving the SDR graph
memory's retrieval on LoCoMo.

## Files

| File | Role | Editable? |
|---|---|---|
| `program.md` | Agent's charter — what to optimize, how to iterate | human |
| `experiment.py` | The single file the agent modifies | agent |
| `run.py` | Fixed driver — evaluates experiment.py, prints `SCORE=...` | human |
| `log.txt` | Append-only experiment log (agent writes after each iteration) | agent |
| `final_report.md` | Agent's writeup at the end of the run | agent |

## The contract

`run.py` imports `build_memory` and `retrieve` from `experiment.py`,
loads LoCoMo, scores against QA evidence, and prints one line:

```
SCORE=<float>  DELTA=<float>  COMPR=<float>  WALL=<float>
```

The agent's loop: **propose edit → run → parse SCORE → keep or revert.**

## Baseline check

Before launching an agent, verify the baseline works:

```bash
# From sdr-benchmark/experiments/locomo/autoresearch/
python run.py --convos 2          # ~6 s, smoke
python run.py                     # ~30 s, full 10 convos
```

You should see SCORE around `-0.067` and COMPR around `1.00` — matching
the Phase 1 numbers in `../phase1_results_k10.json`.

## Launching an agent

Point Claude Code (or Codex, or any agent) at this directory and give it:

```
Read program.md and start the autoresearch loop. Before each change,
run python run.py to record baseline SCORE. After each change, run again,
parse the SCORE line, and git commit (if improved) or git checkout --
experiment.py (if not). Log every iteration to log.txt. Stop after 30
iterations or 10 no-improvements in a row.
```

The agent works in the main repo's git. Changes are isolated to
`experiment.py` so nothing else can be broken by accident.

## Speed knobs

For faster iteration during debugging, pass `--convos 3` — experiments
cut from ~30 s to ~9 s. For the real run, use all 10.
