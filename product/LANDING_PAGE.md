# Driftgraph

> *A bitemporal knowledge graph for AI memory. Surfaces drift events
> with two confidence tiers — authoritative citations and inferred
> candidates — so your agent never silently overwrites contested
> facts.*

**Status: research artifact. Open source under MIT. Not a hosted
product — yet. Validated on the Linux kernel V1 revert corpus; see
the numbers below in full and unspun.**

---

## The problem

LLM memory systems (Mem0, Letta, Zep, basic RAG) surface a single best
answer for "what do we know about X?". When a contradicting write
arrives, the LLM-extraction layer typically silently overwrites. Three
failure modes:

- **Silent contradiction**: agent says X on Monday, ¬X on Wednesday,
  can't explain why.
- **Lost decision history**: "we used to use Postgres, then MySQL,
  then back to Postgres" — the audit trail of those flips disappears.
- **Hallucination retention**: a one-off bad answer overwrites a
  verified one.

## What Driftgraph does

A bitemporal knowledge graph (Neo4j 5 + Graph Data Science) where
every observation becomes an immutable `Episode`, claims extracted
from it become `Claim` nodes, and contradictions become explicit
`SUPERSEDES` edges with provenance. The supersession edge is what
your agent sees: "this fact was superseded on date X by episode Y."

Each detected supersession lands in one of two tiers:

- **`decided_by="trailer"`** — authoritative. The source data
  explicitly cited the target (e.g. `This reverts commit abc123` in a
  kernel commit message). Resolved deterministically by SHA prefix
  match. Bypasses any LLM. **100% precision on kernel V1.**

- **`decided_by="llm"`** — inferred. Cosine recall surfaced a
  candidate, a structured target-identity judge said the targets
  match, the system wrote a SUPERSEDES edge with the judge's
  rationale string attached. **~30% precision on labeled pairs**;
  ~37% with credit for unlabeled multi-target reverts. Each tier-2
  edge is a candidate users review.

Together the tiers achieve high recall on real corpora; per-tier
precision is honestly reported, not averaged.

## Validated on Linux kernel reverts

Single corpus, single config, single reproducible command (~7 minutes
on a clean Neo4j install with Ollama running):

```bash
cd sdr-benchmark
python -m experiments.v03.eval_kernel_v1 \
  --structured-judge --no-wta --kernel-adapter \
  --gate-min-score 0.80 --gate-topk 10
```

| Metric | Driftgraph v0.4 | Audit-listener baseline |
|---|---|---|
| Per-pair correct-target (84 labeled pairs) | **92.9%** | 67.9% |
| Per-unique-revert (55 unique reverts) | **92.7%** ★ | 94.5% |
| Edge precision, trailer tier | **100%** (29/29 edges) | not tracked |
| Edge precision, LLM tier | ~30% (one run); ~37% with multi-target credit | not tracked |
| Wall time, full corpus | ~7 min | ~5 min |

★ One earlier run hit 94.5% exactly; LLM stochasticity gives ±2pp
between runs at temperature 0.

Full numbers, sweep table, failure-mode analysis, and reproducibility
in `docs/VALIDATION_v04.md`. v0.3 Phase 0 (which failed the gate) is
preserved at `docs/VALIDATION.md` for posterity.

## What it costs

- **Money**: $0. No third-party API on the hot path. `nomic-embed-text`
  (~300 MB) and `llama3.1:8b` (~5 GB) both run locally on Ollama.
- **VRAM**: ~11 GB with both models pre-loaded; works on a 16 GB GPU.
- **Per-episode latency**: ~5–10 s end-to-end on a 4090 (extract +
  embed + judge). Trailer-resolved edges add <100 ms.

## Honest limitations

- **One validated corpus.** Kernel reverts. We have not validated on
  Loom-style requirements drift, agent-memory dialogue, or general
  conversational state changes. The structured judge is built to
  generalize, but the numbers above are from kernel V1 only. If you
  run it on your own corpus, please send the result JSON; v0.4
  publishes them all.
- **Tier-2 precision is low.** ~30% on labeled pairs means most
  LLM-tier edges need user review before being trusted. We surface
  the rationale string on every edge; the audit-ledger framing is
  "candidates, not conclusions."
- **Kernel adapter is kernel-specific.** It parses `This reverts
  commit XXX` trailers — a Linux convention. Other domains need their
  own adapter. The architecture supports them; we haven't shipped
  more.
- **Single-process, single-tenant.** No HTTP API yet, no Docker
  compose, no multi-tenant story. See `product/MVP_PLAN.md` for the
  17-day path from research artifact to installable MVP.

## How to try it

It's a Python codebase right now, not a packaged product. The 30-min
path:

```bash
git clone <repo>
cd sdr-benchmark
# Install Neo4j 5.26 + GDS 2.13 plugin (see README in v03/)
# Install Ollama + pull nomic-embed-text and llama3.1:8b
python -m experiments.v03.smoke_neo4j
python -m experiments.v03.smoke_ingest
python -m experiments.v03.eval_kernel_v1 \
  --structured-judge --no-wta --kernel-adapter
```

Issues, contributions, alternative-corpus reports welcome. See
`CONTRIBUTING.md`.

## What's next

- **Phase 1 (3 days)**: HTTP API + bearer-token auth, so something
  outside Python can drive ingestion and queries.
- **Phase 2 (2 days)**: Docker compose — Neo4j + Ollama + API + UI in
  one `up`.
- **Phases 3–7**: concurrency safety, pytest suite + CI, minimal web
  UI, scale validation through the deployed stack, onboarding docs.
- **Stretch (v0.5)**: more domain adapters (GitHub PR `Closes:` /
  `Fixes:`, Linear ticket transitions, RFC supersession). Bigger
  judge model (qwen2.5-coder:32b) for higher LLM-tier precision.

Full schedule and decisions in `product/MVP_PLAN.md`.

---

*Open source under MIT. No commercial product yet. The audit-ledger
research that informs this work is in `paper/paper.pdf`.*
