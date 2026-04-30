# v0.4 Research Plan

> Scope: close the Phase 0 validation gap (per-pair recall ≥ 67.9%
> AND per-unique ≥ 94.5% AND FP rate ≤ 35%). Phase 0 hit per-pair
> 75% but failed precision. The dominant failure mode is the judge
> over-firing on revert-framing similarity rather than target
> identity match.
>
> Budget: **2-week hard cap.** If no hypothesis clears the gate by
> end of week 2, we revisit framing.

## Gate retest criteria (verbatim from MVP_PLAN.md Phase 0)

A configuration **passes** the v0.4 gate when:

1. Per-pair correct-target ≥ 67.9% on kernel V1 (84 pairs).
2. Per-unique-revert ≥ 94.5%.
3. False-positive rate ≤ 35% (edge precision ≥ 65%).
4. Reproducible from a single command on a clean Neo4j install in
   <15 minutes (looser than Phase 0's 10 min — judge inference
   dominates if we go to bigger models).

The MUST-PASS criterion is the conjunction of all four.

## Diagnostic recap (from `docs/VALIDATION.md`)

The architecture has a real precision/recall frontier with the
current judge:
- Wider gate → high recall, terrible precision (75% / 14%).
- Tighter gate or WTA → halfway precision, recall hit (56% / 50%).
- SDR overlap → catastrophic recall (25%).
- Stricter judge prompt → recall collapse (~22%).

Manual FP review showed the judge confuses unrelated reverts
("revert of iwlwifi" matched against "revert of mlx5") because both
share revert-framing language. The judge isn't reading for target
identity, just for "is this a state change."

## Hypotheses, in expected-return order

### H1 — Larger judge model with structured target-extraction

The current judge (llama3.1:8b, ~5 GB VRAM) emits a yes/no on whole
text. A larger model with explicit reasoning + JSON output could
extract the *specific target* of each side (function, file, feature,
SHA) before voting on whether they match.

Candidate models:
- `qwen2.5-coder:32b` (32B, non-thinking, JSON-friendly, ~20 GB).
- `qwen3.5:27b` with explicit `think:false` to skip reasoning
  budget consumption (~17 GB). Risk: prompts that worked on smaller
  models may not transfer.
- `gpt-oss:latest` (20.9B, MXFP4 quant, ~14 GB).

Plan:
1. Implement a `StructuredJudge` that asks the LLM to extract
   `{target_type, target_identifier}` for each side, then judge
   identity match. Two-call protocol per candidate pair (extract,
   then compare).
2. Cache target extractions per episode_id so we don't re-extract
   the new episode's target across all candidates.
3. Run kernel V1 eval at the high-recall config (gate=0.80, k=10,
   no WTA) with the structured judge.

Expected outcome: recall maintained at 70-80%, precision lifts to
60-80% because the judge can decline mismatched-target candidates.

Effort: 2 days implementation + 1 day eval/tuning = 3 days.

### H2 — Hybrid signal: parsed `Reverts:` trailer + judge

Kernel revert messages contain a `Reverts: <SHA>` or
`This reverts commit <SHA>` line. Parsing it gives 100% precision
on labeled pairs *for the kernel domain*.

Plan:
1. Add a domain adapter that, before the cosine gate, parses the
   episode text for revert-trailer SHAs and pre-resolves them to
   episode_ids (when present in the graph).
2. Trailer-resolved episodes get a SUPERSEDES edge with
   `decided_by="trailer"`, bypassing the judge.
3. Episodes without a parseable trailer fall through to the cosine
   gate + judge path.

Expected outcome: recall ≥ 80% on kernel V1 (most reverts have the
trailer); precision ≥ 95% on the trailer-resolved subset. The non-
trailer pairs still rely on the judge, which will dominate the
overall precision.

Critical caveat: this is **kernel-specific.** It doesn't generalize
to general drift detection (Loom, requirements, chat dialogue). For
v0.4 we use it as a precision floor and to validate the
architecture's pluggability. We will not claim general-purpose
drift detection numbers from this experiment.

Effort: 1 day implementation + 0.5 day eval = 1.5 days.

### H3 — Better text encoder (BGE-M3 or jina-v3)

Replace `nomic-embed-text` with a stronger embedder. BGE-M3
(BAAI/bge-m3) and jina-embeddings-v3 (jinaai/jina-embeddings-v3)
both score significantly higher than nomic on code-text retrieval
benchmarks.

Plan:
1. Add `BGEM3Embedder` and `JinaV3Embedder` as drop-in alternatives
   to `Embedder`. Both use sentence-transformers; both produce
   similar-dim embeddings (1024 and 1024 respectively). Update
   schema vector dim if needed; reset Neo4j.
2. Re-run the gate=0.80 k=10 no-WTA config with each.

Expected outcome: sharper cosine separation between true reverts
and same-subsystem look-alikes. Precision improvement at the same
recall, possibly enough to push some configurations into the
acceptable range.

Effort: 1 day implementation + 1 day eval (two embedders × at
least one config each) = 2 days.

### H4 — Two-pass judge: extract-target then verify

A judge architecture that explicitly extracts the candidate's
target identity then asks the model to verify match. Different from
H1 in that it uses the same model size (llama3.1:8b) but in a
two-step protocol.

Plan:
1. Step 1 ("extract"): given an episode, return JSON
   `{change_type: "revert" | "introduce" | "modify", target: "..."}`.
2. Step 2 ("verify"): given two extracts, return JSON
   `{match: true|false, reasoning: "..."}`.
3. Cache step-1 results per episode_id.

Expected outcome: structurally similar to H1 but with the small
model. May or may not work depending on whether 8B can reliably
extract targets.

Effort: 1.5 days implementation + 1 day eval = 2.5 days.

### H5 — Train a small purpose-built classifier (V1.5 territory)

A two-tower classifier fine-tuned on (premise, hypothesis) →
{contradiction, neutral} pairs. Training data: kernel V1 labels +
synthetic negatives. Inference is a single forward pass per
candidate, much faster and more selective than an LLM judge.

Effort: 1 week implementation + 0.5 week eval = ~1.5 weeks.

This is bigger than the v0.4 budget; deferring unless H1–H4 fail.

## Sequencing

**Days 1–3: H1 (structured judge).** Highest-expected-return single
intervention. If H1 alone clears the gate, we're done.

**Days 4–5: H3 (better encoder)** in parallel. Drop-in replacement,
bounded effort.

**Days 6–7: H2 (kernel-trailer hybrid)** as a precision-floor
demonstration. Validates the pluggability story even if the
generic numbers stay below gate.

**Days 8–10: H4 (two-pass small judge)** as fallback if H1's bigger
model is too slow for the MVP latency budget.

**Days 11–14: integrate the winning combination, re-run full
eval, write `docs/VALIDATION_v04.md`.** Final gate retest.

If at the end of day 14 no combination clears the gate, we revisit
framing (back to "drift candidate surface" reframe) with the v0.4
findings as additional evidence.

## What's deliberately out of v0.4 scope

- Multi-modal source adapters.
- Production deployment.
- Web UI.
- Loom / agent-memory corpora — these stay deferred until kernel
  validation clears.
- H5 (trained classifier) — too big for the v0.4 budget unless
  H1–H4 all fail.
- Switching away from llama3.1 / qwen3.5 family of models —
  staying with Ollama-served local models for reproducibility.

## Reproducibility contract (continues from MVP plan)

Every v0.4 experiment commits its result JSON and console log.
Numbers in any v0.4 writeup must reproduce within ±2pp from those
JSON files. Same as Phase 0.

## Decision log

The Phase 0 sweep table and hypothesis verdicts live in
`docs/VALIDATION.md`. v0.4 results go in `docs/VALIDATION_v04.md`
once that document exists. Both documents are append-only; we don't
silently revise prior numbers.
