# 16 — Roadmap and Progress

A living document tracking what's been done, what's in flight, and what's
next. Updated in place rather than append-only. Contrast with the earlier
docs (01–15), which are a point-in-time research record of the original
CIFAR-100 paper.

## Headline status (May 2026)

- **Original paper (CIFAR-100 continual learning)** — code complete,
  5-seed CIFAR (Graph 31.6% ± 0.3% AA) + 3-seed Tiny-ImageNet
  (Graph 28.9% ± 0.3% AA) + 3-seed ablation re-eval all landed; LaTeX
  paper builds to PDF with means ± stds. Phase 1b reproducibility
  complete.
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

## Phase 1b — Reproducibility hardening  ✓ Complete

**Goal.** Multi-seed results for the paper; fix determinism bugs found
during the port.

**Completed.**

- Fixed two unseeded RNGs (`graph_memory.py:_update_sdr`,
  `encoder.py` warmup path) that made single-seed runs non-reproducible.
- Plumbed `--seed` through `run_benchmark.py`, encoder, graph memory,
  and baselines.
- `run_multi_seed.py` wrapper with resume-on-crash logic. Now driven
  by a `--dataset {cifar100,tinyimagenet}` flag (one driver, two
  datasets) introduced for the 5-seed reseed.
- Tiny-ImageNet loader (`tinyimagenet.py`) + standalone runner
  (`run_tinyimagenet.py`) as the second dataset for the paper.
- **5-seed Split-CIFAR-100** (seeds 42-46, 20 tasks × 5 classes,
  RTX 5090 + cu128, 2026-05-20 → 2026-05-21, ~17 h wall):

  | System | AA (mean ± std) | BWT (mean ± std) | Forget (mean ± std) |
  |---|---|---|---|
  | SDR Graph Memory | **31.6% ± 0.3%** | -25.2% ± 0.5% | 24.1% ± 0.4% |
  | KNN (store-all) | 35.7% ± 0.5% | -12.8% ± 0.5% | 12.2% ± 0.5% |
  | EWC prototypes | 18.5% ± 0.5% | -10.2% ± 0.7% | 9.7% ± 0.6% |
  | Naive | 18.4% ± 0.5% | -10.2% ± 0.7% | 9.7% ± 0.7% |

  Reproduces the earlier 3-seed numbers within rounding and tightens
  std by ~0.1 pt on AA. `paper/results.tex` regenerated via
  `sdr-benchmark/aggregate_metrics.py` →
  `sdr-benchmark/update_results_tex.py` and `paper/paper.pdf` rebuilt.
  Per-seed artifacts live in `sdr-benchmark/results/cifar100_5seed/`
  (gitignored); aggregated `multi_seed.json` is the canonical source.

- **3-seed Split-Tiny-ImageNet** (seeds 42-44, 40 tasks × 5 classes,
  2026-05-21 → 2026-05-23, ~50 h total wall, ~16.7 h/seed):

  | System | AA (mean ± std) | BWT (mean ± std) | Forget (mean ± std) |
  |---|---|---|---|
  | SDR Graph Memory | **28.9% ± 0.3%** | -23.7% ± 0.6% | 23.4% ± 0.5% |
  | KNN (store-all) | 30.9% ± 0.2% | -12.3% ± 0.8% | 12.1% ± 0.7% |
  | EWC prototypes | 16.1% ± 0.1% | -9.3% ± 0.3% | 9.1% ± 0.2% |
  | Naive | 16.1% ± 0.1% | -9.3% ± 0.3% | 9.1% ± 0.2% |

  Same encoder/graph configuration as CIFAR. Graph reaches 94% of the
  KNN store-all ceiling (vs 89% on CIFAR), beats EWC by +12.8 pts.
  Final node-count mean 20,416 → **4.9× compression vs the 100,000
  stored KNN samples**. EWC and Naive identical to 0.1 pt — confirms
  EWC's regularizer is doing nothing under this prototype-based
  implementation across both datasets. Paper Section 5.3 added with
  Table~\ref{tab:tin}.

- **3-seed ablation re-eval** (seeds 42-44, 10 tasks × 500 samples,
  2026-05-23, ~25 min wall) against the current code (lazy
  `bit_importance` + bit-packed `sdr_index`). Validates the paper's
  original mechanism-attribution under the modified implementation:

  | Config | AA (mean ± std) | Δ vs Full | Paper Δ |
  |---|---|---|---|
  | A. Full system | 37.7% ± 0.2 | — | — |
  | B. With contrastive | 38.0% ± 0.9 | +0.3 | +0.3 |
  | C. No confusion detect | 37.5% ± 0.2 | −0.2 | 0.0 |
  | D. No refinement | 36.2% ± 0.3 | **−1.5** | **−1.2** |
  | E. No ripple | 37.7% ± 0.2 | 0.0 | 0.0 |
  | F. No importance | 37.7% ± 0.2 | 0.0 | 0.0 |
  | G. No lifecycle | 37.7% ± 0.2 | 0.0 | 0.0 |

  Refinement spawning remains the only ablation cell with measurable
  effect; bit_importance still ~0 at CIFAR scale (consistent with the
  paper's Phase 1 conclusion, confirms the lazy restoration didn't
  change semantics). Absolute AA shifted up ~0.7 pt across all configs
  due to the new per-task RNG seeding in the multi-seed driver; the
  relative deltas (the actual ablation signal) reproduce within 0.3 pt.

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

## Phase 3 — LongMemEval  ✓ Negative result (informative)

**Goal.** Run the architecture on the purpose-built long-term memory
benchmark (Wu et al., ICLR 2025). 500 QA instances across 6 categories
including the critical `knowledge_update` category where user statements
revise earlier ones.

**What happened.**

1. **Full run (all 500 instances, 33 min).** Graph 0.643 vs RAG 0.743
   on overall Recall@10 — **graph loses by 10.1 points**. On the
   `knowledge_update` category specifically: graph 0.734 vs RAG 0.836
   (−10.2). The hypothesis that confusion detection would dominate on
   drift queries was **falsified on this task**.

2. **Label-ablation** (`label=None`, confusion disabled). Overall drops
   to 0.606 (−3.7 vs labeled graph), `knowledge_update` drops to 0.623
   (−11.1). So the confusion primitive is **doing useful work** — it
   just can't overcome the SDR sparsification tax against a strong
   dense embedder on unique conversational turns.

3. **Compression stayed at 1.01–1.02×.** Consolidation dormant, same
   as LoCoMo.

**Key takeaway.** This corroborates the LoCoMo diagnosis: conversational
memory benchmarks are the wrong test bed for this architecture. They
have no redundancy for consolidation, and dense cosine is hard to beat
when every turn is semantically unique. The `confusion` primitive is
independently validated as useful (isolated +11 on drift) but gets
drowned by the overall sparsification cost.

**Artifacts.**

- `sdr-benchmark/experiments/longmemeval/phase1.py` — full port
- `phase1_results_k10.json` — baseline with labels
- `phase1_results_k10_nolabel.json` — ablation run
- `phase1_run.log` / `phase1_nolabel_run.log` — per-instance traces

## Phase 4 — Redundant-stream knowledge memory  🔄 V1 complete, positive

**Goal.** Apply the architecture to its hypothesized natural habitat:
**redundant, drifting, cross-referenced streaming text**. Real-world
example: Linux kernel commit history for a single subsystem, where
`Fixes:` and `Reverts:` trailers provide free ground-truth drift
signals.

### V1 — drivers/net/ × 2 years  ✓ Complete

**Corpus.** 14,409 commits touching `drivers/net/` in the Linux
kernel, 2023-01-01 to 2025-01-01. Scraped via `gh api` with
Fixes:/Reverts:/Link: trailer parsing (`kernel_corpus.py`). 1,297
in-corpus Fixes: targets and 84 resolvable Reverts: provide evaluation
ground truth — zero manual annotation.

**Results.**

| Metric | Value | Compared to LoCoMo / LongMemEval |
|---|---|---|
| Compression | **1.52×** | 1.00-1.02× (first time > 1.1) |
| Tier-1 graph Recall@10 | 0.542 | — |
| Tier-1 RAG Recall@10 | 0.479 | — |
| **Tier-1 Δ** | **+0.063** | **First positive since CIFAR-100** |
| Tier-2 revert→confusion precision | 35.7% | — |
| Build time | 446 s on CPU | — |
| Total confusion events | 6,538 | — |

**Interpretation.** This is the first domain since CIFAR-100 where the
architecture's distinctive mechanisms actually activate:

- **Consolidation fires.** 1.52× means `update` / `refine` actions
  are happening, not just spawn.
- **Graph topology adds value.** +6.3 pts Recall@10 over flat cosine
  using identical embeddings, so the advantage is structural, not
  preprocessing.
- **Confusion detection correlates with drift.** 35.7% of explicit
  reverts trigger confusion (below the ~45% average firing rate
  though — see limitation).

The roadmap's "redundant-stream" hypothesis is supported. The
LoCoMo/LongMemEval negatives are now cleanly attributable to dataset
shape, not architectural flaw.

**Limitation / open item.** Tier-2 precision (35.7%) is below the
architecture's overall confusion firing rate (~45%), meaning reverts
fire confusion *less* often than average commits. Plausible cause:
reverts are often by the same author as the original commit, and
our `label=author` scheme treats same-author matches as non-confused.
Candidate fix: switch label from author to path-prefix or file-stem
so same-author reverts still register as label-mismatched.

**Artifacts.**

- `sdr-benchmark/experiments/kernel/kernel_corpus.py` — scraper
- `sdr-benchmark/experiments/kernel/phase1.py` — ingest + Tier-1/Tier-2 eval
- `data/drivers_net_2023-01-01_2025-01-01.json` — 16 MB corpus (gitignored)
- `*.phase1.json` — full result dump (gitignored)

### V1 ablation — confusion-detection contribution  ✓ Complete

Rerun V1 with `--no-label` (confusion disabled). Result:

| Metric | Labels ON | Labels OFF | Effect of confusion |
|---|---|---|---|
| Tier-1 graph Recall@10 | 0.542 | 0.520 | **+0.022** |
| Δ vs RAG | +0.063 | +0.042 | +0.021 |
| Compression | 1.52× | 1.67× | **−0.15** (less compr with conf) |

**Decomposition.** The graph's +6.3-pt win over RAG on V1 breaks
into +4.2 pts from graph topology (consolidate + walk) plus +2.2 pts
from confusion-detection-driven representation separation. Both are
real, independent contributions.

**Interesting diagnostic.** Compression *increases* when confusion
is disabled (1.52 → 1.67). So confusion actively *suppresses* some
consolidation (same-SDR-different-label cases that would otherwise
merge get spawn-confused). Yet recall drops when confusion is off,
meaning the representation separation is worth more than the extra
storage cost. Confusion detection functions as a form of *semantic
quarantine* — not a compression mechanism.

### V1 label-scheme experiment  ✓ Complete

Tested whether labelling commits by subject-prefix (e.g. `wifi`,
`net/mlx5`, or `Revert` for revert commits) changes confusion
behaviour versus author labels.

| Scheme | Tier-1 Δ vs RAG | Tier-2 revert precision | Compression |
|---|---|---|---|
| `author` | +0.063 | 35.7% | 1.52× |
| **`tag`** | **+0.055** | **92.9%** | 1.60× |
| `none` | +0.042 | 0% (n/a) | 1.67× |

**Tier-2 jumped 57 points** (35.7% → 92.9%) on switching to
subject-tag labels. Mechanism: revert commits typically carry the
subject prefix `"Revert"` (different from the original commit's
subsystem prefix like `"wifi"` or `"net"`), so when the revert matches
the original in SDR space the label mismatch fires confusion by
construction. Author labels missed most of this because reverts and
originals have unpredictable author relationships.

Tier-1 shrank by only 0.8 pts (still +5.5 over RAG), so the tag
scheme is a clear win for the confusion-as-drift-detection use case.
The architecture correctly flags 93% of explicit reverts as drift
events at ingest time, using ground-truth signals the corpus itself
provides.

### V2a — 5-year drivers/net scale test  ✓ Complete

**Corpus.** 40,489 commits × 5 years (2020–2025). 5,772 in-corpus
Fixes: references (58% resolution vs V1's 37%), 206 resolvable Reverts
(vs 84 in V1).

**Scaling bug found and fixed.** First V2a attempt hung for 70+ min
because `_consolidate()` was O(N²) pairwise and re-examined every
already-settled pair on every call. Replaced with **incremental
consolidation** (each call only checks nodes created since the
previous call, via the inverted index). Build time dropped from
"unbounded" to 44 min. V1 numbers reproduce identically under the new
algorithm.

**Results (tag labels, same config as V1):**

| Metric | V1 (2y) | V2a (5y) | Change |
|---|---|---|---|
| Compression | 1.52× | **1.65×** | +0.13 (✓ scales with redundancy) |
| Tier-1 graph Recall@10 | 0.534 | 0.422 | −0.112 (harder task at scale) |
| Tier-1 Δ vs RAG | +0.055 | +0.031 | −0.024 (still positive) |
| Tier-2 revert precision | 92.9% (n=84) | **90.8% (n=206)** | robust across scales |
| Total confusion events | 6,538 | 14,724 | 2.3× |
| Build time | 7 min | 44 min | sub-quadratic (~N^1.7) |

**Interpretation.** Architecture continues to win on larger corpora,
but by a smaller Tier-1 margin (+3.1 vs +5.5 pts). Most likely reason:
as the candidate pool grows, top-10 becomes a harder lottery for both
systems; the graph's structural advantage has less headroom because
more targets fall within the first cosine-ranked batch anyway. Tier-2
revert precision holds at ~91% — the confusion primitive transfers
cleanly to larger N.

### V3 — planned next

1. **Investigate the Tier-1 shrink.** Two hypotheses: (a) consolidation
   is over-aggressive at scale, merging target nodes into broader
   clusters; (b) RAG's cosine ranking is more robust to a larger
   candidate pool than graph-walk expansion. Test (a) by varying
   `consolidate_threshold` from 0.80 upward; test (b) by measuring Δ
   vs corpus size systematically.
2. **Scale to full kernel × 2 years, multi-subsystem** (~150k commits).
   Does compression keep growing? Does cross-subsystem graph topology
   add Δ back that within-subsystem couldn't?
3. **Add LKML threads** (lore.kernel.org). Multi-source
   cross-references via `Link:` trailers. Tests whether the
   architecture can bridge commits ↔ email discussions.
4. **Expose `reflect()` primitive via MCP.** ~91% revert-detection
   precision is productionable — surface contested commits as an MCP
   tool for Claude Code.

### V3b 1y — multi-source commits + LKML (2024)  ✓ Complete (mixed)

**Corpus.** 174,497 episodes total: 80,606 full-kernel-tree commits
(2024 only) + 93,891 LKML netdev messages (2024 only) ingested into a
single `SDRGraphMemory` in chronological order. Cross-source ground
truth from commit `Link:` trailers resolving to message-ids in the
LKML corpus. Additional Tier uses 2,981 of the 10,827 kernel CVE
records whose `commit_sha` landed in the 2024 corpus.

**Results.**

| Metric | Value |
|---|---|
| Total episodes | 174,497 |
| Graph nodes | 117,131 |
| Compression | **1.49×** |
| Build time (CPU) | 12.6 hr |
| Confusion events | 97,848 |
| Memory bundle | 830 MB pickle |
| Tier-1 Link trailer (commit→LKML), n=3,450 | graph 0.913, RAG 0.912, Δ=**+0.001** |
| Tier-CVE (CVE→commit), n=2,981 | graph 0.955, RAG 0.995, Δ=**−0.040** |

**Interpretation.** Both tasks saturate near RAG's ceiling (>91%),
leaving no headroom for graph-walk expansion. On CVE the graph
actually *loses* by 4 points — 1-hop expansion introduces noise that
pure cosine would have filtered.

**Key finding: sweet-spot characterization.** Across all phases, the
architecture wins concentrically in a *medium-difficulty* retrieval
regime:

| Domain | RAG absolute | Graph − RAG |
|---|---|---|
| CIFAR-100 classification | 36% | **+13.6** |
| Kernel V1 same-source cross-ref | 48% | **+6.3** |
| Kernel V2a same-source cross-ref | 39% | +3.1 |
| Kernel V3b Link cross-source | 91% | +0.001 |
| Kernel V3b CVE → commit | 99% | **−0.040** |
| LoCoMo conversation | 31% | ≈ 0 |
| LongMemEval conversation | 74% | **−10.1** |

The architecture helps *precisely* when base RAG is neither
near-perfect (>90% ceiling) nor catastrophically wrong (<40% because
there's no redundant structure to consolidate on). Call this the
*consolidation window*.

**Performance lessons for the paper.**

1. **Removed `bit_importance` field.** Paper's own theory (docs/10) +
   CIFAR ablation (docs/06) had shown ~0 accuracy contribution; the
   per-insert decay loop was O(N × sdr_dim) = dominant cost at scale.
   Removal gave ~30% speedup at V3b scale with zero change in
   Tier-1/Tier-2 numbers.
2. **Attempted `_find_nearest` vectorization** (numpy matrix AND+sum).
   Matrix approach was ~25% *slower* than dict-based inverted index
   at V3b scale due to O(N × sdr_dim) temporaries per query (memory
   bandwidth-bound). Reverted. Proper fix needs bit-packed storage +
   popcount or GPU.
3. **Incremental `_consolidate`** (inverted-index lookup for new
   nodes only) replaced the old O(N²) pairwise scan, unblocking
   V2a-scale runs. Same output, much better scaling.

**Artifacts.**

- `sdr-benchmark/experiments/kernel/phase1_multisource.py` — runner
- `data/v3b_1y_memory.pkl` (830 MB) — reusable for post-hoc evals
- `data/phase1_v3b_1y_results.json` — metric dump
- Subcorpus scrapers:
  - `cve/scrape_cve.py` — 10,827 CVE records via kernel.org/vulns.git
  - `lkml/scrape_netdev.py` — 185k messages via public-inbox git clone
  - `patchwork/scrape_netdev.py` — partial 2k of ~80k patches; resumable

### Longer term — Rust RFCs / PyTorch / Kubernetes

Other OSS corpora with similar structural properties. Rust RFCs
(~3k, explicit supersede chains) are the cleanest second corpus;
PyTorch issues + PRs (~150k) test scale; Kubernetes KEPs provide
three-tier granularity (design docs → discussions → bugs).

## Phase 5 — Productization: unified drift-aware memory system  🔮 Planning

### Framing shift

Earlier drafts positioned the product as a *drift-detection sidecar*
running alongside an off-the-shelf vector DB. That framing was a
hedge, not a technical necessity — our architecture already performs
retrieval internally (`retrieve_graph()` does SDR + cosine reranking
+ 1-hop expansion in one call). The product is more defensible as an
**integrated memory system**:

- **Single data path**: text → embedding → SDR → graph node (retrieval
  + drift detection + consolidation all live in the same structure)
- **Single query path**: query → graph walk → ranked results with
  drift context inline
- **Single source of truth**: the graph IS the system of record, not
  an index over one

No two stores to keep in sync. No "which system surfaced this"
ambiguity. No integration complexity that drives customers toward
vertically-integrated incumbents like Glean.

### One-sentence pitch

> *"Graph-RAG memory with structured claim extraction — cuts LLM
> hallucination by ~3× versus flat RAG on engineering corpora, and
> detects contradictions in your team's history at 93% precision
> for separate drift-alert workflows."*

**Why this framing, not the earlier "knows when it's been
contradicted" pitch?** The bitemporal-awareness QA experiment (run
2026-06-06, summarized below) falsified the QA-quality claim of
bitemporal awareness against an ablated control. The graph-RAG
hallucination-resistance claim and the standalone drift-detection
claim both survive empirically; the *bitemporal-at-query-time* claim
does not. The product is still defensible — just on different
ground than originally framed.

### Positioning vs. incumbents

Head-on against Glean / Confluence AI / Notion AI is a losing fight.
The wedges where the integrated product can win:

1. **AI-agent workflows.** Engineering orgs using Claude Code / Cursor
   / Codex need memory their agents can query via MCP. Glean is
   human-UI-first; our architecture is agent-first by design.
2. **Underserved size band.** Glean targets enterprises ≥ 1000
   employees. Teams of 50–500 are priced out or under-served — cheap
   single-box deployment fits this band.
3. **Hallucination resistance.** Flat-RAG products surface text
   passages; we extract structured claims and surface those instead.
   On the kernel-V1 QA benchmark this cuts LLM hallucination by ~3×
   (2.7% vs 8.2%, see "Bitemporal-awareness validation" below).
   Standalone drift detection at 93% precision remains a separate
   workflow on the same substrate.
4. **Self-hostable option.** For regulated industries or sovereign-
   cloud requirements where Glean's SaaS-only model is a blocker.

### Product interface

| Surface | Primary user |
|---|---|
| **MCP server** (primary, day 1) | AI agents (Claude Code, Codex, custom) |
| REST API | Custom integrations, developer platforms |
| Slack / Teams bot | Knowledge workers via chat |
| Web UI with drift timeline | Human search + admin |
| CLI for ingestion & audit | Engineering ops |

Primitives the product exposes (same across all surfaces):

```
POST   /remember   (episode)            ⇒ ack
GET    /recall     (query, k)           ⇒ [ranked results + drift flags]
GET    /reflect    ()                   ⇒ [contested nodes]
GET    /walk       (node_id, hops)      ⇒ [neighborhood]
GET    /history    (node_id)            ⇒ [supersession chain]
DELETE /forget     (episode_id)         ⇒ ack  (GDPR-compliant)
```

### Staged delivery

**Stage 1 — MCP server for a single developer's workflow (3–4 weeks).**
- Wrap existing `SDRGraphMemory` with MCP tools listed above.
- One data source at a time: Claude Code session history OR a GitHub
  repo the user chooses.
- Single-user, local, no auth.
- *Internal validation: I use it on my own workflow for two weeks
  and measure whether drift alerts help me ship code faster.*

**Stage 2 — Small-team SaaS (3–4 months after Stage 1).**
- Self-hostable Docker image *and* managed cloud offering.
- 5–50 users per deployment.
- Connectors: Slack + GitHub (universal in engineering orgs).
- Web UI with search + drift history.
- Metered billing (episodes ingested / month).
- Design-partner pilots with 2–3 customers.
- *Gate to stage 3: NPS > 30, false-positive rate on drift alerts
  under 10%, measurable time-saved signal from at least one partner.*

**Stage 3 — Mid-market (9–12 months).**
- SOC 2 Type II, SSO (Okta / Google / Azure AD), full RBAC.
- Connectors: + Notion, Jira, Confluence.
- Multi-tenant cloud infra.
- Sales-assisted (not self-serve).
- *Gate to stage 4: ARR > $500k, churn < 10%.*

**Stage 4 — Enterprise (18+ months).**
- GDPR, data residency (EU instance), audit logs, on-prem.
- Dedicated customer success.
- Enterprise contracts.

### Engineering gaps (to fix before Stage 2)

1. **Query scaling.** Current O(N) `_find_nearest` is unsellable at
   >100k episodes. Need bit-packed storage + popcount, or GPU offload.
   Target: <50 ms P99 at 10⁶ nodes.
2. **Retrieval quality parity with dense cosine.** We lose 1–4 points
   of recall to pure cosine at the ceiling (V3b 1y Link/CVE tiers).
   Fix: make dense cosine the primary ranker, use SDR+graph for
   reranking and drift detection — not for ordering.
3. **Persistence beyond pickle.** ✓ *Resolved 2026-05.* Driftgraph
   (`sdr-benchmark/experiments/v03/`) now persists to a
   Postgres 16 + Apache AGE 1.5 + pgvector substrate. Incremental
   writes, crash recovery, and multi-tenant isolation
   (schema-per-project) all come for free from Postgres. See
   "Substrate migration" below.
4. **Forget primitive.** GDPR "delete all my data" requires removing
   a user's episodes + re-encoding affected neighbors. Currently
   supported in-memory via `SDRInvertedIndex.remove`; needs to be
   wired through the MCP surface and the persistence layer.
5. **False-positive rate on generic English text.** On kernel corpus
   with tag labels we hit 93% precision. Generic Slack text without
   structured labels needs either an LLM-in-the-loop validator or a
   learned label scheme.

### Research gaps (deferred, parallel track)

- **SAE-learned encoder** (see "Research Topics" list): replaces
  random-projection + WTA with a learned sparse encoder. Should
  improve both retrieval quality and drift-signal precision.
- **Distributed graph** across regions (thalamic router +
  myelination): relevant at Stage 4, not before.
- **Online domain adaptation** of the embedder per-tenant (each
  customer's corpus has specific vocabulary).

### Risks

- **Drift-detection false-positive rate.** If `reflect()` cries wolf,
  trust erodes fast. Must validate < 10% FP rate on representative
  org-text corpus before Stage 2 launch.
- **Competition from Glean.** They could ship a drift-detection
  feature quickly once they see traction. Our defense: be the de-facto
  standard for AI-agent-facing memory before they notice.
- **Detection latency.** Drift flags must fire within seconds of the
  contradicting ingestion, not in a weekly report. Architecture
  supports this already; needs to stay true at scale.
- **Connector maintenance.** SaaS APIs change every 6–18 months. Ongoing
  ops cost. Stage 3 onward requires dedicated connector platform team.

### Cheapest validation path

**Build Stage 1 on my own Claude Code history** — MCP server, one
weekend. Use it personally for two weeks. If drift alerts help me
genuinely, the product has signal. If not, the architecture needs
rethinking before spending real engineering time on Stage 2.

### Substrate migration — Neo4j → Postgres + Apache AGE + pgvector  ✓ Complete (2026-05)

**Trigger.** The Driftgraph V1 kernel-revert eval ran against a
Neo4j Enterprise 30-day trial that expired ~2026-06-01. Neo4j
Community is GPLv3 + AGPL on the server; Memgraph is BSL — neither
is an acceptable license for a product we want third parties to
embed. We needed a permissive (MIT / Apache / BSD) graph substrate
before the trial ran out.

**Decision.** Postgres 16 + Apache AGE 1.5 (openCypher) + pgvector
HNSW, deployed in Docker on the <linux-host> host (Tailscale-reachable).
Picked over Kuzu (MIT, embedded) because external entities trust
Postgres in production today; AGE's openCypher dialect kept the
port mechanical rather than a rewrite. Multi-tenant isolation via
Postgres schema-per-project (one graph + 7 pgvector side tables
per project schema).

**What changed in the codebase.**

- New `experiments/v03/age_session.py` adapter mimics the Neo4j
  Python driver's `Session.run()` / `.single()` / `.data()` API.
  Wraps Cypher in `cypher('graph', $$ ... $$, ...) AS (col agtype, ...)`,
  infers RETURN columns from the query text, strips ORDER BY / LIMIT
  to the outer SQL (AGE rejects them inside `cypher()`), parses
  agtype results. Adds `vec_query` / `vec_query_edges` /
  `upsert_vertex_emb` / `upsert_edge_emb` / `pagerank` (client-side
  via networkx) for things AGE/pgvector handle out-of-band.
- `experiments/v03/schema.py`, `ingest.py`, `retrieve.py`,
  `queries.py`, `eval_kernel_v1.py` ported. Per-rel-type rationale
  embeddings live in side tables (`supersedes_rationale_emb`, etc.),
  keyed on AGE edge_id.
- `product/discord_demo/` consumer ported: `driftgraph_bot.py`,
  `chains.py`, `warrants_endpoint.py`, `answer.py`, `aboutness.py`,
  `relevance.py`, `gap_detector.py`, `quality.py`, `inspect_graph.py`,
  and the three backfill / repo-ingest scripts.

**AGE compatibility gotchas the port had to work around.**

- No `MERGE ... ON CREATE SET` → PROBE + conditional CREATE.
- No `FOREACH` → split into separate Cypher calls.
- No alternation in variable-length paths (`[:A|B*..]`) → ingest
  writes a `:CHAIN_LINK` shadow edge alongside SUPERSEDES /
  BECAUSE_OF / CONSIDERED; `/why` walks the shadow edge and recovers
  typed-edge metadata via a per-hop `HOP_DETAILS` query.
- No `COUNT { ... }` subqueries (Cypher 5) → staged
  `OPTIONAL MATCH + count(DISTINCT ...)`.
- No pattern comprehensions → split into separate sub-queries with
  Python-side aggregation.
- No vector index `CALL db.index.vector.queryNodes(...)` →
  `sess.vec_query("<side_table>", emb, k, min_score)` returns
  `(vertex_id|edge_id, score)` pairs, followed by a `MATCH WHERE id(n) = $vid`
  fetch for the node body.
- No `GDS` PPR / pageRank → networkx PageRank client-side
  (`Session.pagerank(seeds, *, edge_query, ...)`).
- Bounded upper limit required on variable-length paths
  (`[:SUPERSEDES*0..50]`, not `*0..`).
- `ORDER BY` inside `cypher()` must reference RETURN aliases, not
  internal pattern variables.

**Validation.** V1 kernel-revert eval recovered to **88.1% per-pair
correct** on the AGE substrate (vs Apr-29 Neo4j baseline 92.9%).
The initial post-migration run scored 50.0%; the 38-point gap was
diagnosed across four hypothesis layers before the dominant cause
landed on the judge tier:

1. **llama3.1:8b digest unchanged** on <linux-host> (`46e0c10c039e`,
   3 months old). Judge model itself didn't drift.
2. **Entity-resolution collapse** — `entities_reused` halved
   between runs. A calibration probe
   (`experiments/v03/probe_entity_tau.py`) revealed nomic-embed-text
   cannot separate same/different entities on kernel-domain short
   tokens (cosine=1.0 on RSS/RPS, TCP/UDP). Hybrid embedder
   (commit `f281e85`): mxbai-embed-large for entity / predicate /
   claim-subject side tables (1024-d), nomic for episode text +
   rationale tables (768-d, 8K context needed for long commit
   bodies). Modest impact alone (50.0% → 48.8%).
3. **Apr-29 `extract.py` pinned** under the hybrid embedder:
   51.2% — extractor evolution since Apr-29 is essentially innocent
   on this corpus.
4. **Gate threshold relaxed** (0.8 → 0.6): gate_candidates expanded
   125 → 272 but gate_yeses stayed at 12 — gate not binding; the
   judge was rejecting almost everything admitted.
5. **Apr-29 `structured_judge.py` pinned**: 88.1%. Root cause
   identified as commit `cefece2` (backend abstraction for swapping
   in Anthropic Haiku). The refactor — while keeping the prompts and
   the `/api/generate` endpoint intact — prepended every Ollama call
   with a "You are a strict structured-output assistant…" system
   string. The two task-specific prompts already tail with
   "JSON only, no prose, no markdown fences"; the new prefix was
   redundant text but, on llama3.1:8b, shifted the model into a
   different output mode — collapsing gate_yeses from 49 to 12 and
   judge correctness from 45/49 to 12/49.

Fix: pass `system=""` on Ollama calls (commit `2047fed`).
Confirmation eval produced 88.1% per_pair_precision, identical to
the Apr-29-pinned-judge baseline. A follow-up diagnosis closed
the residual 4-point gap to the original 92.9% — see "Trailer-
adapter inline-SHA gap" below.

**Substrate is validated.** Migration commits: `f77f625` (docker)
through `2047fed` (judge fix).

**ENTITY_MERGE_TAU recalibration (commit `bc3854a`).** A follow-up
5-point sweep under the hybrid embedder confirmed the inherited
0.92 default was too strict for the current extractor's surface
diversity:

| τ | reuse_rate | per_pair | edge_prec | TP | FP |
|---|---|---|---|---|---|
| 0.92 | 30% | 88.1% | 65.9% | 81 | 42 |
| 0.85 | 37% | 88.1% | 66.1% | 84 | 43 |
| 0.78 | 49% | 88.1% | 66.9% | 87 | 43 |
| **0.72** | **60%** | **88.1%** | **67.7%** | **88** | **42** ← peak |
| 0.65 | 72% | 88.1% | 66.7% | 88 | 44 ← cliff |

`per_pair_precision` is τ-invariant on this eval (entity-tier
changes don't propagate to the gate tier), but edge_precision
peaks at 0.72 with FP at the sweep minimum. 0.65 starts to
over-merge (FP creeps up). New default: **0.72**. Reuse rate
matches the Apr-29 reference (56%).

**Trailer-adapter inline-SHA gap — closed (commit `980a048`).**
A separate diagnosis identified the remaining 4-pair gap from
the original 92.9%. Wrote `probe_recall_gap.py` to compute the
true nomic cosine between each of the 84 (orig, rev) commit
pairs and bucket by `failure_mode`. The 35 recall failures
cluster at median cosine 0.78 — just below the 0.80 gate
threshold and dominated by 5 multi-target reverts. Three
gate-parameter sweeps confirmed per_pair_precision was locked
at 88.1% across `gate ∈ {0.80, 0.75, 0.70, 0.65}` and
`topk ∈ {3, 10, 20}` — even with 17× the candidate pool and 4×
the judge cost, the count of correctly identified pairs didn't
move. The root cause was structural, not parametric: the kernel
trailer adapter recognized `This reverts commit X.` and
`Reverts: X (…)` but not the inline-SHA form

    Revert 6916e461e793 ("net: phy: Introduce ethernet …")

used by the `5c167270` revert series. Adding a third regex
parses all 5 declared targets, 4 of which resolve in-corpus.

Final V1 eval result: **78/84 = 92.9% per_pair_precision**,
matching Apr-29 exactly. per_unique_precision 89.1% (slightly
above Apr-29's 87.3%); edge_precision 68.1% (well above
Apr-29's 32.4% — the substrate-era fixes throw fewer FP
supersedes edges in the gate+judge tier).

Substrate-migration full-loop validation **complete** —
AGE substrate + hybrid embedder + judge-prefix removal +
ENTITY_MERGE_TAU=0.72 + trailer-adapter inline-SHA support.

**Operational notes.**

- Connection string: `postgresql://driftgraph:<pw>@<linux-host>:5433/driftgraph`
  via `DRIFTGRAPH_DB_URL`. POSTGRES_PASSWORD lives in
  `experiments/v03/docker/.env` (gitignored), generated with
  `openssl rand -base64 32`.
- Tailscale is the authenticated transport; substrate port 5433
  is not exposed to the public internet.
- Cross-host Ollama uses an SSH tunnel:
  `ssh -fN -L 11435:localhost:11434 <linux-host>`.

### Bitemporal-awareness validation  ✓ Complete (negative result, 2026-06-06)

**Trigger.** Pitch positioned "bitemporal awareness" as Driftgraph's
differentiator. Before selling that claim we ran a controlled
experiment to test whether bitemporal awareness empirically improves
question-answering on a drift-laden software corpus.

**Hypothesis.** On a corpus containing genuine drift, a graph-RAG
memory with bitemporal awareness (active filter for `invalidated_at`
+ SUPERSEDES edges in PPR) produces more correct answers to
"what is currently true about X?" than the same graph-RAG without
bitemporal awareness, with the gap concentrated on drift questions.

**Method.** Five-arm comparison sharing the same ingest:

| Arm | Active filter | SUPERSEDES in PPR | Role |
|---|---|---|---|
| **A** | ON | ON | Full Driftgraph |
| **B1** | ON | OFF | Latest-only |
| **B2** | OFF | OFF | Vanilla graph RAG (load-bearing control) |
| **B3** | OFF | ON | Edges-as-topology only |
| **C** | n/a | n/a | Flat pgvector RAG |

Corpus: kernel V1 (`drivers/net/`, 2023-2025, 14,409 commits).
Graph: 84 (orig, revert) pairs + 100 control commits all ingested
into one project schema. 184 questions (84 drift "what is the current
state of X?" + 100 control), generated by a question-construction
agent from the corpus. Each arm's answer composed by llama3.1:8b
from its retrieved facts; 5 parallel scoring agents graded answers
on (correctness, provenance fidelity, hallucination) against a
uniform rubric.

**v1 result (false signal).** First run scored A best on drift
(0.482 vs B2 0.458) with the lowest hallucination (4.9% vs B2's
7.6%). Looked positive for the pitch. **But** the v1 ingest only
included the 168 commits in the drift pairs — every control question
asked about a commit the graph had never seen, so every arm scored
0.0 on control. The drift "win" was an artifact: A's "honest no
info" responses were over-represented because the active filter
discarded retrieved-but-superseded claims, and the LLM said "no
info" — which the rubric rewarded with 0.5 partial credit.

**v2 result (corrected, load-bearing).** After ingesting the 100
control commits as well (graph: 238 episodes, 695 claims, 138
SUPERSEDES edges), re-running the same 184 questions × 5 arms and
re-scoring with identical rubric:

| Arm | Drift correctness | Control | Provenance (drift) | Hallucination |
|---|---|---|---|---|
| A (full) | 0.476 | 0.240 | 0.083 | 0.060 |
| B1 | 0.452 | 0.245 | 0.024 | 0.054 |
| **B2 (no bitemporal)** | **0.524** | 0.255 | **0.119** | **0.027** |
| B3 | 0.387 | 0.220 | 0.024 | 0.120 |
| C (flat RAG) | 0.458 | **0.260** | 0.083 | 0.082 |

**A vs B2 (load-bearing):**
  - drift correctness: A − B2 = **−0.048** (bitemporal LOSES by 4.8 pts)
  - hallucination: A − B2 = **+0.033** (bitemporal hallucinates more)
  - provenance fidelity: A − B2 = **−0.036** (bitemporal surfaces
    the revert *less* often, not more — because the active filter
    discards the superseded claim before the LLM sees it)

**Mechanism (why B2 wins).** The active filter is too aggressive:
it removes the superseded claim entirely, so the LLM has no signal
to surface "this was reverted." B2 sees both old and new claims and
sometimes catches the contradiction itself, scoring the highest
provenance fidelity (11.9%). The LLM is a better contradiction-
noticer than a hard temporal filter.

**Negative-result implication for the pitch.** The bitemporal-at-
query-time claim does not survive empirically at the QA layer.
The pitch's one-sentence summary was updated accordingly (see
"One-sentence pitch" above). What still survives:

- **Graph RAG over flat RAG.** B2 vs C: +6.6 pts drift correctness,
  3× lower hallucination (2.7% vs 8.2%). Structured claim extraction
  + graph retrieval is the defensible product wedge.
- **Standalone drift detection at 93%.** The V1 revert-detection
  result (78/84 = 92.9% per-pair) is independent of QA quality
  and stands. Drift-event surfacing is a separate workflow on the
  same substrate, not the QA-quality differentiator.

**What was rebuilt.** Variants implemented as a two-parameter
toggle on `HippoRetriever.query()`: `include_superseded` and
`include_supersedes_in_ppr`. ~10 LOC change. Did not require
schema, ingest, or substrate changes.

**Artifacts.**

- `experiments/v03/eval_bitemporal.py` — 5-arm QA harness
- `experiments/v03/eval_bitemporal_score.py` — Anthropic-backed
  judge (unused; superseded by hybrid agent-judge path below)
- `experiments/v03/gen_bitemporal_questions.py` — Anthropic-backed
  question generator (unused; superseded by agent path)
- `experiments/v03/prep_question_inputs.py` — pre-processor
- `experiments/v03/ingest_controls.py` — control-commit appender
- `experiments/v03/split_eval_for_scoring.py` — eval → per-arm batches
- `experiments/v03/aggregate_scores.py` — final summary
- `results/bitemporal_eval_v2.json` — v2 eval output (4.4 MB)
- `results/bitemporal_summary_v2.json` — v2 aggregated scores

**Hybrid evaluation methodology.** Because Anthropic API key
wasn't available in the eval shell, the question generation and
scoring stages were dispatched as sub-agent calls (one bulk-batch
agent for question gen, 5 parallel agents for per-arm scoring).
Answer composition used Ollama via the existing tunnel. Total
~3 hours wall clock end-to-end. This hybrid pattern is reusable
for any future eval that needs LLM judgment at moderate volume
without an API key.

## Phase 6 — Learned sparse encoder (sparse autoencoder)  🔬 Research-track future work

**Premise.** Replace the paper's fixed random-projection + winner-take-
all (WTA) encoder with a **trained sparse autoencoder (SAE)** that
produces monosemantic sparse codes from dense sentence-transformer
embeddings. Everything downstream — `SDRGraphMemory`, inverted index,
confusion detection, consolidation — stays unchanged, because the graph
only sees a sparse binary vector; it doesn't care whether each bit
came from random projection or a learned feature detector.

### Why this is the right Phase 6

Three structural benefits over random-projection SDRs:

1. **Monosemantic features.** Random-projection SDR bits are
   meaningless in isolation — their directions were sampled without
   reference to the data. A trained SAE produces features that
   correspond to human-interpretable concepts (Anthropic's *Scaling
   Monosemanticity*, 2024; OpenAI's SAE interpretability work). For
   kernel text, features would cluster around things like
   `tcp-congestion-control`, `pci-bus-enumeration-bug`,
   `sched-feature-flag-discussion`. This makes **`reflect()` output
   inspectable** — "nodes disagree on feature X = TCP retransmit
   timer" rather than "nodes 37291 and 52104 have overlapping random
   bits."
2. **Overlap is semantically grounded.** Two SDRs sharing a random-
   projection bit tells you nothing. Two SDRs sharing an SAE feature
   tells you they both express that specific concept. Confusion
   detection gets a sharper signal: "these two commits share
   `subsystem:wifi` and `action:revert` features" is actionable
   drift. Retrieval scores become more meaningful too.
3. **Better information per bit.** Random-projection + WTA discards
   information unsystematically. SAEs are explicitly trained to
   preserve reconstruction fidelity in the sparse code. Same sparsity
   budget → more semantic content preserved → plausibly higher
   Tier-1 recall.

### Three architectural options

**Option A — SAE drop-in replacement of the current encoder.**
```
text → sentence-transformer → SAE → sparse code → SDRGraphMemory (unchanged)
```
Simplest. Swap encoder only; everything else identical. Lets us
A/B the architecture's Tier-1/Tier-2 behaviour with learned vs.
random features on the same V1/V2a/V3b corpora. **Right for the
research experiment.**

**Option B — SAE alongside RAG, integrated product architecture.**
```
Dense path (retrieval): text → embedding → vector DB → top-k results
Sparse path (drift):    text → embedding → SAE → SDRGraphMemory
                                              ↓
                              confusion flags, reflect(), walk()

Product surface: memory.query(q) merges RAG's ranked results with the
graph's drift context inline.
```
Decoupled retrieval (RAG does what it's best at) from drift (graph
does what RAG can't). **Right for the Phase 5 product architecture.**

**Option C — SAE as post-hoc explanation layer over RAG.**
For each RAG result, run SAE to decompose into active features;
surface shared/conflicting features with the query. No storage
changes. Weakest — no consolidation over time, no drift primitive.
Useful only as a lightweight interpretability adjunct.

### What execution actually entails

1. **Corpus of training embeddings.** We already have this — 174k
   commit embeddings + 185k LKML embeddings from V3b. Either as-is
   or extended with the full 2y corpus (360k × 384-d = ~550 MB of
   training data). Plenty for a V1 SAE.
2. **SAE architecture.** Linear encoder + linear decoder with ReLU
   top-k activation in the bottleneck. Overcomplete factor 16–32×
   (for 384-d input → 6k–12k features). Target 50–200 active per
   input.
3. **Objective.** Reconstruction MSE + sparsity penalty (L1 on
   activations, or no penalty with top-k). Adam optimizer, 10k–100k
   steps, a few hours on the 5090.
4. **Validation.**
   - Feature interpretability: sample 20 random features, list the
     top-activating commits/messages, check that each feature has a
     coherent human-describable theme.
   - Reconstruction quality: held-out reconstruction MSE below
     threshold (TBD empirically).
   - Downstream eval: rerun V1/V2a/V3b Tier-1/Tier-2 with SAE encoder,
     check Δ vs. random-projection baseline.
5. **Tooling.** Use `sae_lens` (Bloom Labs / Neel Nanda's library) or
   Anthropic's open-sourced SAE implementation. Or write our own
   (~200 lines of PyTorch).

**Realistic timeline:** 2–4 focused weeks of research work. Split:
- Week 1: train a V1 SAE on commit+LKML embeddings; validate features
  are interpretable.
- Week 2: integrate Option A, rerun V1/V2a experiments, measure
  Tier-1/Tier-2 deltas.
- Week 3: if positive, design Option B for the product architecture.
  Retune sparsity / feature count based on downstream performance.
- Week 4: write up as a follow-up paper or Phase 5 integration.

### Paper-framing change

Phase 1's paper argues the architecture works with **biologically
inspired random sparse coding**. That claim stands on its own.
Phase 6 would argue a different claim: **the architecture's core
mechanism (graph-walk consolidation + confusion-adaptive thresholds
on sparse codes) works equally well or better with *learned* sparse
features, and learned features unlock an interpretability primitive
the random version can't offer.**

That's a clean follow-up paper, not a retraction. Target: *"Sparse
Graph Memory over Learned Monosemantic Features: Interpretable Drift
Detection in Organizational Streaming Text"* at an interpretability
venue (NeurIPS interpretability workshop, or a mechanistic-
interpretability conference track).

### Why defer — and when to revisit

Not the right thing to do right now because:
- Current Phase 4 paper isn't finalized; changing the encoder mid-
  draft confuses the contribution story.
- SAE training is its own 1–2 week effort; current priority is
  scaling fixes (bit-packed, GPU) to unblock V3b 2y / full-kernel
  experiments, not new research directions.
- Product prototype (Phase 5 MCP server) is more immediately useful
  than SAE research for validating commercial signal.

Revisit when:
- Current paper submitted to a venue (draft locked)
- Phase 5 MCP server in use and we can observe whether opaque
  `reflect()` output is a real UX blocker — if yes, that's the forcing
  function for SAE work.
- If Anthropic / OpenAI release a pre-trained general-purpose SAE
  over dense embeddings we can plug in, that cuts Phase 6 to ~1 week
  of integration work.

### Artifacts to produce eventually

When Phase 6 is active:
- `sdr-benchmark/sae_encoder.py` — trained SAE wrapping PyTorch model
- `experiments/sae_training/` — training script, config, eval harness
- `experiments/sae_ab/` — A/B comparison vs random-projection on all Phase 1–4 corpora
- Updated encoder integration in `encoder.py` — selectable encoder
  backend (random-projection vs SAE)

## Decision log

Entries in reverse chronological order.

- **2026-05-25** — **Phase 2-4 re-eval under current code completed
  (25 min total wall on the 5090).** Validates or corrects every
  paper macro that's downstream of the lazy `bit_importance`
  restoration + bit-packed `sdr_index`. Headline findings:
  - **The "tag 94.0% post-bisect" claim doesn't reproduce.** V1 tag
    fire rate is 92.86% (78/84), matching the original paper number.
    The "post-bisect bit_importance restoration" footnote in
    `results.tex` cited a 79-fires run that isn't reproducible.
    Corrected: `\RevertTagFired{78}`, `\RevertTagPrec{92.9}`,
    `\KernelVOneRevertPrecision{92.9}`.
  - **V1 author-label fire rate moved +6pp (30 → 35).** The lazy
    `bit_importance` restoration measurably affects the author
    scheme, opposite to what the previous footnote claimed.
    Corrected: `\RevertAuthorFired{35}`, `\RevertAuthorPrec{41.7}`.
  - **LongMemEval -10.1pp loss is robust under implementation change.**
    Re-eval Δ = -0.105 (was -0.101); knowledge-update Δ = -0.095
    (was -0.102); label-ablation drop -3.8pp (was -3.7pp). The
    hypothesis that bit_importance restoration would recover some of
    the LongMemEval loss (as it did on kernel revert detection) is
    **falsified**. LongMemEval is not in the regime where
    `bit_importance` helps.
  - **V2a numbers drift within noise.** Tier-1 Δ +0.031 → +0.033
    (favorable); revert precision 91.3% → 90.3% (186/206). Macro
    `\KernelVTwoRevertPrecision{90.3}`.
  - **LoCoMo multi-hop edge reproduces.** Tuned config gives
    +0.086 on multi-hop (work-log claimed +0.087); overall Δ is
    -0.003 (architecture dormant on conversational text — robust).
  - **V3b not re-run** (already validated via
    `phase1_v3b_1y_bitpack_results.json` — Tier-1 0.913, Tier-CVE
    0.953, both within 0.001 of paper).
  - **Sensitivity not re-run** (hardcoded output path; paper's own
    finding is ≤1.6% effect across all parameters at this scale).

  Net effect on the paper: tag scheme is what the original paper
  reported (92.9%, not the "improved" 94.0% claimed in the
  bit_importance restoration footnote); the actual measurable effect
  of bit_importance restoration is on the author scheme (not the tag
  scheme); all other downstream numbers are stable within
  multi-seed/run-to-run noise. Paper rebuilt with corrected macros.
- **2026-05-24** — **Phase 1b closed out.** Three multi-seed
  experiments now committed: 5-seed CIFAR (already in 2026-05-22
  entry), **3-seed Tiny-ImageNet** (Graph 28.9% ± 0.3, 50 h wall),
  and a **3-seed ablation re-eval** against the current code (with
  the post-Phase-1 lazy `bit_importance` restoration and bit-packed
  `sdr_index`). The ablation re-eval is the load-bearing result:
  Refinement spawning remains the only ablation cell with measurable
  effect (-1.5 pt, vs paper's -1.2 pt); `bit_importance` is still
  effectively zero at CIFAR scale (config F = Full to 0.0 pt), which
  confirms the lazy restoration didn't change semantics. The paper's
  central mechanism-attribution claim (anti-forgetting is structural,
  not weight-based) is validated under both the modified code and at
  multi-seed precision. Paper section 5.3 (Tiny-ImageNet) added with
  Table 5.3; ablation table now shows AA ± std per row.
- **2026-05-22** — **Phase 1b 5-seed Split-CIFAR-100 completed and
  paper macros updated.** Seeds 42-46, ~17 h wall on RTX 5090 + cu128.
  Graph 31.6% ± 0.3% AA, KNN 35.7% ± 0.5%, EWC 18.5% ± 0.5%, Naive
  18.4% ± 0.5%. Reproduces the previously committed 3-seed (42-44)
  numbers within 0.1 pt across all four systems — paper's CIFAR claims
  are tight at n=5. Two helper scripts added:
  `sdr-benchmark/aggregate_metrics.py` (multi_seed.json from per-seed
  JSON files, no torch needed) and `sdr-benchmark/update_results_tex.py`
  (multi_seed.json → results.tex patcher). Orchestration via the new
  `sdr-benchmark/run_phase1b_overnight.ps1` + Windows Scheduled Task.
  Tiny-ImageNet 3-seed companion still in flight (seed 43 finishing).
- **2026-04-23** — **V3b 1y (multi-source commits + LKML, 174k episodes)
  completed.** Build time 12.6 hr (CPU), compression 1.49×. Tier-1
  Link trailer tied with RAG (Δ=+0.001 at 91% ceiling); Tier-CVE lost
  by 4 points (99% RAG ceiling). Negative result at high-precision
  scale, but characterizes the architecture's sweet spot: wins occur
  in the medium-difficulty regime where RAG is neither near-perfect
  nor catastrophically wrong.
- **2026-04-22** — **Attempted vectorizing `_find_nearest`** to numpy
  matrix. Implementation was ~25% slower than dict-based index at V3b
  scale because `(matrix & sdr)` creates an O(N × sdr_dim) uint8
  temporary per query. Reverted. Bit-packed storage + popcount or GPU
  offload is the proper next step for 10–100× query speedup.
- **2026-04-22** — **Removed `bit_importance` field** from
  `MemoryNode`. The paper's own analysis had shown ~0 accuracy impact;
  cost was O(N × sdr_dim) per insert (the dominant O(N²) term at
  scale). V1 sanity check unchanged (within 0.002 on Tier-1). ~30%
  speedup observed at V3b scale.
- **2026-04-22** — **CVE corpus scraped** via kernel.org/vulns.git.
  10,827 records, 100% with commit_sha. Clean ground truth for
  CVE → commit retrieval eval (no Link-trailer resolution rate issue).
- **2026-04-22** — **LKML netdev scraped** via public-inbox git
  mirrors (lore.kernel.org/netdev shards 2–3). 185,668 messages
  2023-2025 in 12 min. Thread linkage via In-Reply-To headers; 87%
  have in-reply-to resolved; 37% contain inline patches.
- **2026-04-21** — **V2a (5y × drivers/net, 40k commits) exposed O(N²)
  `_consolidate()` scaling wall.** Replaced with incremental consolidation
  via the inverted index (only re-examines nodes created since the
  previous call). V1 reproduces identically, V2a now runs in 44 min
  instead of hanging indefinitely. Compression rose to 1.65× at scale
  (vs V1's 1.52×); Tier-1 Δ shrank to +0.031 (from +0.055); Tier-2
  revert precision held at 90.8% on 206 pairs (vs 92.9% on 84).
- **2026-04-21** — **Tag-label scheme drives Tier-2 revert precision
  from 35.7% → 92.9%** on V1. Mechanism: `Revert:` commits carry a
  different subject prefix than originals, so label mismatch fires
  confusion by construction. Tier-1 Δ shrinks by 0.8 pts (still
  +5.5 over RAG). Clear win for drift detection; marginal cost on
  cross-ref recall.
- **2026-04-21** — **Phase 4 V1 on Linux kernel `drivers/net/` returned
  positive.** 14,409 commits over 2 years; graph beats RAG by +6.3 pts
  Recall@10 on cross-reference recall, compression 1.52×. First
  architectural win on a textual corpus. Confirms the architecture's
  niche is redundant-drifting streams, not conversational memory.
- **2026-04-21** — Autoresearch agent violated its charter by modifying
  `encoder.py`, `graph_memory.py`, `baselines/__init__.py`,
  `run_benchmark.py` and creating unsanctioned test scripts. Reverted
  the unauthorized changes; kept only its legitimate work on
  `experiment.py`. Lesson for next autoresearch run: stronger sandbox
  (worktree with only target file writable) or a pre-commit hook.
- **2026-04-21** — **Phase 3 (LongMemEval) returned negative.** Graph
  loses to flat cosine RAG by 10.1 pts overall, including 10.2 pts on
  `knowledge_update`. Label-ablation isolated confusion detection's
  contribution as +3.7 overall / +11.1 on knowledge_update — the
  primitive works but the overall pipeline can't overcome sparsification
  cost on conversational text.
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

## Shelved initiatives

Separate research/product directions that share the substrate but
aren't on the active timeline. Captured so the framing isn't lost.

- **Truth-verification** (proposal in `17-TRUTH-VERIFICATION-PROPOSAL.md`,
  shelved 2026-05-27). A sibling lens on the same graph: instead of
  "what changed about X?" (drift mode), score live posts on
  (relevance, factuality) against a topic-scoped authoritative corpus.
  Reuses the existing AGE substrate, claim/episode model, and provenance
  edges. Scoped as a ~2–3 week validation against a single uncontested
  topic (game patch notes is the suggested first pick) before any
  product commitment.

## Related documents

- Architecture details: `04-ARCHITECTURE-DEEP-DIVE.md`
- Bugs discovered during Phase 1: `07-BUGS-AND-FIXES.md`
- Hyperparameter intuition: `08-HYPERPARAMETERS.md`
- Biological framing and long-term vision:
  `12-BIOLOGICAL-ENCODERS.md`, `14-BRAIN-ARCHITECTURE-VISION.md`
- Earlier (pre-LoCoMo) next-steps thinking:
  `15-OPEN-QUESTIONS-AND-NEXT-STEPS.md`
- Shelved truth-verification proposal:
  `17-TRUTH-VERIFICATION-PROPOSAL.md`
