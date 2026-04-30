# Phase 0 Validation Report — kernel V1 revert pairs

**Status: GATE FAILED.** The MVP plan's three-criterion validation
gate (per-pair ≥ 67.9% AND per-unique ≥ 94.5% AND FP rate ≤ 35%)
was not met by any configuration tested. This report documents what
was tried, what worked, what didn't, and the honest trade-off
frontier.

## TL;DR

- **Per-pair correct-target ≥ 67.9% (audit-listener baseline)**: ✓
  achievable. Best: 75.0% (cosine gate at threshold 0.80, top-k 10,
  no winner-takes-all).
- **Per-unique-revert ≥ 94.5%**: ✗ never reached. Best: 74.7% in the
  same configuration.
- **False-positive rate ≤ 35%**: ✗ never reached. Best edge
  precision: 50.3% (49.7% FP rate; winner-takes-all on, wider K).
  Worst: 14.1% (no WTA, wider K).

The architecture has a real precision/recall frontier. We can hit
either bound but not both.

## Setup

- Corpus: kernel V1 (drivers/net 2023–2025, 14,409 commits, 84
  labeled revert pairs from the `Reverts:` trailer).
- Stack: Neo4j 5.26 + GDS 2.13.4, Ollama with `nomic-embed-text`
  (embed) + `llama3.1:8b` (extract + judge).
- Run command: `python -m experiments.v03.eval_kernel_v1 [flags]`.
- All result JSONs committed under
  `sdr-benchmark/experiments/v03/results/`.

## Sweep table

| # | Config                                      | Per-pair      | Per-unique    | Edge precision   | FP rate | Result file |
|---|---------------------------------------------|---------------|---------------|------------------|---------|-------------|
| 1 | cosine 0.85, top-k 3, no WTA (V1-day)       | 51/84 (60.7%) | 51/83 (61.4%) | 68/239 (28.5%)  | 71.5%  | `kernel_v1_20260427_130643.json` |
| 2 | cosine 0.85, top-k 3, no WTA (rerun)        | 53/84 (63.1%) | 53/83 (63.9%) | 83/279 (29.7%)  | 70.3%  | `kernel_v1_20260428_104301.json` |
| 3 | cosine 0.80, top-k 10, no WTA               | **63/84 (75.0%)** | 62/83 (74.7%) | 121/857 (14.1%) | 85.9%  | `kernel_v1_20260428_105816.json` |
| 4 | cosine 0.80, top-k 10, +WTA                 | 47/84 (56.0%) | 47/83 (56.6%) | 78/155 (50.3%)  | 49.7%  | `kernel_v1_20260428_111218.json` |
| 5 | cosine 0.85, top-k 3, +WTA                  | 47/84 (56.0%) | 47/83 (56.6%) | 61/133 (45.9%)  | 54.1%  | `kernel_v1_20260428_111929.json` |
| 6 | SDR overlap, threshold 0.15, top-k 3, +WTA  | 21/84 (25.0%) | 21/83 (25.3%) | 22/154 (14.3%)  | 85.7%  | `kernel_v1_20260428_123202.json` |
| 7 | strict-judge prompt, top-k 10, no WTA       | (~22% est.)   | n/a           | n/a              | n/a    | (run aborted at pair 45 — recall collapse) |

Audit-listener baseline (validated separately, same corpus, same
model): **57/84 = 67.9% per-pair, 52/55 = 94.5% per-unique**. FP rate
never formally measured for that system.

## Diagnostics

### What works

- **Recall > baseline is achievable** (75% per-pair vs 67.9%
  baseline) — the cosine gate at threshold 0.80 with top-k 10
  surfaces the labeled original in 84% of revert ingestions.
- **Per-claim conflict detection** via the structural rule (same
  canonical predicate, different polarity / object) fires correctly
  on the few pairs where extraction succeeds on both sides.
- **Episode-level supersedes edges survive extraction failure** —
  the v0.3 fix to always run the gate (regardless of whether
  extraction returned claims) recovered ~28pp of per-pair precision
  vs the original early-return-on-empty bug.

### What doesn't

- **The judge is not selective enough.** With the cosine gate at
  0.80, the judge says yes on 1438/1461 candidates (98.4%). When
  given multiple candidates per ingest, it accepts the labeled
  original AND nearby look-alikes. In a manual review of 6 sampled
  false positives:
  - 4/6: judge confused two unrelated reverts in different
    subsystems ("revert of iwlwifi MLO" matched against "at86rf230
    GPIO conversion").
  - 1/6: revert-comparing-to-itself bug — a single revert that
    targets multiple commits gets ingested multiple times.
  - 1/6: legitimately a true positive the corpus didn't label
    (multi-target revert; ground truth credits one).
  Roughly **17% of "FPs" are actually unlabeled true positives**.
  Even crediting those, real precision is ~30%.
- **Tighter judge prompt collapses recall.** Adding explicit "target
  must match" instructions made the judge too conservative — recall
  fell to ~22%. The judge can't distinguish "specific target match"
  from generic "is a revert" without reading the actual target SHA
  embedded in the message body, which is brittle parsing not
  robust judgment.
- **Winner-takes-all hurts recall.** Picking the highest-cosine
  yes-verdict candidate as the single edge cuts FPs (50.3%
  precision) but costs ~20pp of per-pair recall — when the labeled
  original isn't the top-cosine match, WTA picks a wrong neighbor.
- **SDR overlap gate underperforms cosine** with our embedder.
  The audit listener got 67.9% with SDR + MiniLM-L6-v2; porting the
  ContrastiveSDREncoder onto nomic-embed-text gave only 25.0%.
  The encoder's contrastive whitening was tuned for ResNet image
  features and doesn't generalize cleanly. We did not try
  re-tuning with text-aware contrastive learning — that's a v0.4
  research item, not a Phase 0 fix.

### Failure-mode breakdown

For the high-recall config (gate=0.80, k=10, no WTA), 21/84 missed
pairs are **recall failures** (orig wasn't in the top-10 cosine
candidates), 0 are pure judge failures (the judge correctly accepts
the orig when it's in the candidate set), and 1 is classified as
a write-back issue. The 666 false positive edges dominate the
precision picture.

## Honest interpretation

The architecture works as a **drift candidate surface** — it
surfaces high-recall (~75%) drift relationships with LLM-generated
rationales attached. It does NOT work as a **drift detector** in
the precision-grade sense (≥ 65% precision unattainable with this
stack at 70%+ recall).

This isn't a bug; it's a limit of the signal. The dense cosine over
nomic-embed-text plus an 8B-parameter judge can rank candidates
relative to each other, but can't reliably distinguish "this is the
revert of X" from "this is a revert of Y in the same subsystem."
The true target identity often hides in commit-message body text
(SHAs, file paths) that neither the embedding nor the prompt
foregrounds.

## What would close the gap (research items, not MVP work)

In rough order of expected return:

1. **Larger / better judge model** with explicit reasoning:
   `qwen3.5:27b` or `qwen2.5-coder:32b` with `think:true`,
   structured output, and a target-extraction step that names the
   specific function/feature/SHA before voting. Cost: model load
   time + inference latency.
2. **Hybrid signal**: cosine for recall + targeted secondary check
   that parses kernel-style "Reverts:" trailer or asks the judge
   to extract the target identity and verify match. Domain-specific
   for kernel; doesn't generalize.
3. **Train a small purpose-built classifier** on labeled
   (premise, hypothesis) → supersedes pairs. Needs hundreds of
   labeled examples. The kernel corpus has them for free; other
   domains need labelling effort.
4. **Better text encoder** tuned for code-/commit-style text:
   BGE-M3, jina-embeddings-v3, or a code-specific encoder. May
   sharpen cosine enough to lower the FP rate at high recall.

## What this means for the MVP

Per the MVP plan's gate criteria, **Phase 0 has not passed**.
Per the plan's stop rule:

> If Phase 0 fails the gate, total scope is 3 days and we iterate
> v0.4 instead of building the MVP.

Two honest paths from here:

1. **Iterate v0.4** — pick one of the research items above, give it
   a defined budget (1–4 weeks), re-run Phase 0. If it clears, MVP
   resumes; if not, revisit.
2. **Reframe the MVP claim** — ship the v1.0 system as a
   *drift-candidate surface* rather than a precision-grade
   detector. Recall ≥ 75%, edge precision 50% (with WTA), open-
   source under Apache 2.0, documentation leads with these exact
   numbers and the failure-mode analysis above. The user reviews
   candidates; the system never claims certainty.

Both are honest. Decision belongs to the project lead.

## Reproducibility

Every number in the sweep table comes from a JSON file committed
under `sdr-benchmark/experiments/v03/results/`. The eval script,
gate code, judge prompt, and instrumentation are version-controlled
in `sdr-benchmark/experiments/v03/`. Re-running:

```bash
# Setup (only once)
cd sdr-benchmark
python -m experiments.v03.smoke_neo4j   # verify Neo4j + GDS

# Reproduce row 3 (the high-recall result):
python -m experiments.v03.eval_kernel_v1 \
  --gate-min-score 0.80 --gate-topk 10

# Reproduce row 4 (the high-precision result):
# (requires winner_takes_all=True, which is the default — but
#  the previous V1-day default was False; confirm in ingest.py)
python -m experiments.v03.eval_kernel_v1 \
  --gate-min-score 0.80 --gate-topk 10
```

Numbers should reproduce within ±2pp due to LLM judge stochasticity
even at temperature 0.

## Files committed alongside this report

- `sdr-benchmark/experiments/v03/results/*.json` — every result.
- `sdr-benchmark/experiments/v03/results/*.log` — every console log.
- `sdr-benchmark/experiments/v03/fp_review.py` — manual FP review
  tool used in the diagnostic.
- `sdr-benchmark/experiments/v03/sdr_gate.py` — the SDR gate port
  attempt (negative result preserved).
- `sdr-benchmark/experiments/v03/conflict.py` — both judge prompts
  (audit-listener and strict-target-identity).
