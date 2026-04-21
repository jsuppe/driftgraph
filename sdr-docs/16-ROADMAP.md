# 16 — Roadmap and Progress

A living document tracking what's been done, what's in flight, and what's
next. Updated in place rather than append-only. Contrast with the earlier
docs (01–15), which are a point-in-time research record of the original
CIFAR-100 paper.

## Headline status (April 2026)

- **Original paper (CIFAR-100 continual learning)** — code complete, single-seed
  results committed, LaTeX paper written and building to PDF, 5-seed
  reproducibility run in progress.
- **Application pivot (agent / org memory)** — active work. Architecture
  ports to text but the distinctive mechanisms (consolidation, confusion
  detection) stay dormant on conversational data. Hypothesis: they need
  *redundant, drifting* corpora to activate, which conversational
  benchmarks don't provide.
- **Domain target** — enterprise conversations (team discussions,
  evolving products, deadline drift) identified as the likely natural
  habitat. GitHub OSS discussions serve as the public proxy.

## Phase 1 — CIFAR-100 foundation  ✓ Complete

**Goal.** Prove the core architecture (SDR encoding + three-action graph
learning + confusion detection) works on a standard continual-learning
benchmark.

**What was built.**

- Reference implementation in `sdr-benchmark/`: encoder, graph memory,
  inverted index, three baselines (KNN, EWC, Naive), metrics,
  sensitivity analysis, ablation, theory.
- Split-CIFAR-100 single-seed run: Graph 31.7% avg accuracy vs KNN 36.0%,
  EWC 18.1%, Naive 18.0%. 3.7× compression over store-all.
- 7-configuration ablation isolating each component's contribution.
- 4-parameter sensitivity sweep.
- Theoretical analysis of capacity, forgetting, ripple convergence
  (`theory.py`).
- LaTeX paper (`paper/paper.tex`) with placeholder macros in
  `paper/results.tex` for swapping in multi-seed numbers.
- Git repo published at `github.com/jsuppe/sdr-graph-memory` (private).

**Key findings verified during Phase 1.**

1. Per-bit importance weighting contributes effectively zero at scale
   (theory + ablation agree). The anti-forgetting mechanism is
   **structural** (spawn + confusion-adaptive thresholds), not
   weight-based.
2. Refinement spawning is the only component with a measurable ablation
   delta (~+1.2 pts when kept).
3. At CIFAR scale, match threshold and WTA sparsity are the only
   high-sensitivity parameters.

## Phase 1b — Reproducibility hardening  🔄 In flight

**Goal.** Multi-seed results for the paper; fix determinism bugs found
during the port.

**Completed.**

- Fixed two unseeded RNGs (`graph_memory.py:_update_sdr`,
  `encoder.py` warmup path) that made single-seed runs non-reproducible.
- Plumbed `--seed` through `run_benchmark.py`, encoder, graph memory,
  and baselines.
- `run_multi_seed.py` wrapper with resume-on-crash logic.
- Tiny-ImageNet loader (`tinyimagenet.py`) + standalone runner
  (`run_tinyimagenet.py`) as the second dataset for the paper.

**In progress.**

- 5-seed Split-CIFAR-100 run (background job `bmm6nrdsh`, log at
  `sdr-benchmark/results/cifar100_5seed/run.log`). When it finishes:
  - Update `paper/results.tex` macros with means ± stds
  - Commit final `multi_seed.json` and `multi_seed.png`
  - Rebuild `paper/paper.pdf`
- Tiny-ImageNet dataset cached (`data/tinyimagenet_arrays.npz`,
  1.17 GB). Feature extraction queued for after CIFAR finishes (both
  need GPU).

**Pending.**

- Tiny-ImageNet 3-seed run after feature extraction (~overnight).
- Paper Section 5.3 added once TinyImageNet results land.

## Phase 2 — LoCoMo port  ✓ Informative negative result

**Goal.** Test whether the architecture transfers from images to
conversational episodic memory. Benchmark: LoCoMo (Maharana et al., ACL
2024) — 10 long multi-session dialogues with 1,982 QA annotations
across 5 categories.

**What was built.**

- `sdr-benchmark/experiments/locomo/phase1.py` — the port.
  Sentence-transformer embeddings → existing SDR encoder → existing
  graph memory. Same code path as CIFAR, different encoder.
- `sweep_phase1.py` — sequential 3-parameter sweep over
  `match_threshold`, `num_active`, `novelty_threshold`.
- `autoresearch/` — Karpathy-style autonomous research loop
  (`run.py` + `experiment.py` + `program.md`).

**What happened.**

1. **Initial port loses.** Default-config graph recall 0.247 vs. flat
   RAG 0.314 (−0.067 overall). Compression stuck at 1.00× — the
   architecture's unique features never activated.
2. **Parameter sweep recovers the gap.** Best config
   (`match_threshold=0.05, num_active=160, novelty_threshold=0.30`)
   reaches graph 0.310 vs RAG 0.314 (−0.004 overall, **+0.087 on
   multi-hop QA**). The critical knob was WTA sparsity; the original
   80/2048 was too sparse for text.
3. **Autoresearch agent iterates 25 rounds.** Found real architectural
   wins (cosine rerank, 1-hop neighbour walk, blended SDR + cosine
   scoring) contributing ~+0.068 SCORE. Also found a text
   preprocessing trick — prepending `{speaker} said:` — that gained
   another +0.12 SCORE, **but only on the graph side due to a harness
   bug** (RAG baseline was re-reading raw text).
4. **Harness fix + fair rerun.** Giving both paths identical
   preprocessing collapses the apparent edge: graph 0.455 vs RAG 0.451
   (+0.004 overall, +0.026 multi-hop). Graph ties RAG; autoresearch's
   architecture-only wins shrink but don't disappear.

**Key takeaway.** Conversational text lacks the redundancy the
architecture was designed to exploit. LoCoMo's 10 distinct
conversations don't produce genuinely similar turns, so no
consolidation happens, and the graph reduces to a binary vector DB.
The autoresearch loop worked as a methodology — it made real
architectural improvements and exposed a harness bug. But it couldn't
manufacture redundancy that isn't in the data.

**Artifacts.**

- `sdr-benchmark/experiments/locomo/sweep_phase1_results.json` — full
  sweep numbers
- `sdr-benchmark/experiments/locomo/autoresearch/log.txt` — 26-line
  iteration log
- `sdr-benchmark/experiments/locomo/autoresearch/final_report.md` —
  agent's self-assessment
- Branch: `autoresearch/locomo-mh` — all LoCoMo commits

## Phase 3 — LongMemEval  ⏭ Next up

**Goal.** Run the architecture on the purpose-built long-term memory
benchmark (Wu et al., ICLR 2025). 500 QA pairs, 5 categories including
the critical `knowledge_update` category where user statements revise
earlier ones — exactly the drift case confusion detection should catch.

**Why this matters.**

LoCoMo tests retrieval; LongMemEval tests *memory-as-a-capability*,
including explicit knowledge revision. If the architecture's
confusion-detection primitive has any real advantage, it should show up
in LongMemEval's `knowledge_update` category. If it doesn't, we have
clean evidence the primitive doesn't help on conversational text (and
should move to redundant-streaming domains).

**Planned changes.**

- Adopt the agent's tuned config as the starting point (`match_threshold=0.05`,
  `num_active=200`, cosine rerank, 1-hop walk).
- Change label semantics from `session_num` → `outcome` (derived
  per-turn from downstream revision signals), so confusion detection
  fires on genuine contradiction rather than session boundaries.
- Evaluate per-category, especially `knowledge_update`.
- Baselines: raw-text RAG, prefixed-text RAG, MemGPT reference if
  available.

**Stopping criteria.**

- **Strong positive** (graph > RAG by 5+ points on `knowledge_update`):
  advance to Phase 4 with enthusiasm, write workshop paper.
- **Tie / mixed** (within ~1 pt): the architecture is "fine" for
  conversations but not a clear win. Still usable, but the pitch shifts
  to engineering merits (online, inverted index, interpretable) rather
  than quality.
- **Strong negative** (worse than RAG):  the architecture's niche
  really isn't conversation. Skip Phase 4 for now and pivot to the
  redundant-streaming path (logs, tool traces).

## Phase 4 — Enterprise knowledge memory  🔮 Contingent

**Goal.** Apply the architecture to its most natural habitat:
**repetitive, drifting, streaming knowledge bases** such as an
organization's accumulated discussions, meetings, tickets, and docs.

**Why this is the real target.** Three properties align almost
perfectly with the architecture's unique mechanisms:

1. **Redundancy.** "Status of feature X" asked weekly for a quarter →
   many semantically similar turns → consolidation activates.
2. **Drift.** Scope changes, deadline slippage, reversed decisions →
   confusion detection fires on entity-level value changes.
3. **Topology.** Concepts cross-reference each other (tickets, PRs,
   meetings, roadmap items) → graph structure matches the data's
   native shape.

**Public validation corpus: GitHub OSS discussions.**

Real organizational data is private and sensitive. But GitHub OSS
projects have the same structural properties, plus free ground-truth
annotations via cross-references, rename events, revert events, and
outcome labels (merged / closed-wontfix / reopened).

Candidate projects (ranked by cost/value):

1. **Rust RFCs** — ~3k RFCs, half merged / half closed, explicit
   supersede chains, clean ground truth. Ideal proof-of-concept scope.
2. **PyTorch issues + PRs** — ~150k, deeper technical history,
   reviewers know the project. Second stop.
3. **Kubernetes KEPs + SIGs + issues** — three-tier granularity
   (design docs, discussions, bugs). Largest but most interesting
   drift.

**Practical build plan (post-LongMemEval).**

1. **Scrape** one 6-month window from the chosen project via `gh api`.
2. **Synthesize evaluation queries** by mining forward-references:
   "as decided in #X" → synthesize "what was decided about Y?" with
   #X as ground-truth evidence.
3. **Construct drift subset** from reverted PRs, reopened issues,
   deprecated APIs. These are the questions where confusion detection
   should differentiate.
4. **Run** the LongMemEval-tuned config. Target: COMPR ≥ 2× (real
   consolidation), graph beats RAG on the drift subset by a
   measurable margin.

## Phase 5 — Product / MCP server  🔮 Downstream of Phase 4

If Phase 4 results are strong, package as an MCP server exposing:

    remember(episode) -> confirmation
    recall(query, k) -> list[episode]
    reflect() -> list[contested_node]         # surfaces drift
    walk(node_id, hops=2) -> neighborhood

Intended use: a local memory service that watches an agent's
work (Claude Code, Codex, custom agents), accumulates episodes, and
surfaces contested / drifted state on demand.

## Decision log

Entries in reverse chronological order.

- **2026-04-21** — Pivoted from agent-memory as primary target to
  enterprise-knowledge-memory. Rationale: LoCoMo results showed
  conversational text lacks the redundancy the architecture exploits;
  organizational streaming data has the right redundancy + drift
  profile.
- **2026-04-21** — Fixed autoresearch fairness bug (RAG baseline
  re-embedding raw text while graph got preprocessed text). Corrected
  numbers show graph ties RAG overall, small multi-hop edge.
- **2026-04-20** — Karpathy AutoResearch loop adopted as exploration
  methodology. 25-iteration run on LoCoMo produced real architectural
  gains (+0.068) plus exposed the harness bug.
- **2026-04-20** — LoCoMo parameter sweep identified `num_active` as
  the critical knob for text; the original paper's 80/2048 sparsity
  was calibrated to ResNet features, not sentence embeddings.
- **2026-04-20** — Multi-seed infrastructure built and 5-seed CIFAR
  run launched. Two RNG bugs fixed during the process.
- **2026-04-20** — Repository published at
  `github.com/jsuppe/sdr-graph-memory` (private). MIT licensed.
- **2026-04-20** — LaTeX paper scaffold built; compiles to 12-page
  PDF with placeholder result macros.

## Open tasks

See the task list in the active session. Current state:

- #12 ✓ Autoresearch loop on LoCoMo (completed, harness bug exposed,
  fair numbers recorded)
- #13 ⏳ Port Phase 1 pipeline to LongMemEval (next up)

Longer-horizon candidates not yet turned into tasks:

- Domain-adapt the sentence-transformer embedder on the target corpus
  (potentially a separate paper or appendix).
- GitHub OSS scraping + benchmark construction for Phase 4.
- MCP server packaging (Phase 5).
- Camera-ready paper changes: deanonymise author, update repo URL,
  add TinyImageNet section once its run finishes.

## Related documents

- Architecture details: `04-ARCHITECTURE-DEEP-DIVE.md`
- Bugs discovered during Phase 1: `07-BUGS-AND-FIXES.md`
- Hyperparameter intuition: `08-HYPERPARAMETERS.md`
- Biological framing and long-term vision:
  `12-BIOLOGICAL-ENCODERS.md`, `14-BRAIN-ARCHITECTURE-VISION.md`
- Earlier (pre-LoCoMo) next-steps thinking:
  `15-OPEN-QUESTIONS-AND-NEXT-STEPS.md`
