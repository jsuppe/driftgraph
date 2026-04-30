# Driftgraph — Product Specification

> Working name. Alternates considered: Lineage, DriftLayer, MemoryAudit, Recoil. The name should land "this watches what your memory forgot to tell you."

## One-line positioning

**Driftgraph is a drift-aware audit layer that runs alongside any LLM memory system (Mem0, Letta, Zep, RAG) and catches contradictions at write time — preserving both readings and exposing the supersession history that other systems silently overwrite.**

## The problem

LLM memory systems today have a hidden failure mode: when new information contradicts something already stored, the LLM-extraction layer typically **overwrites silently**. The agent forgets that there was ever an earlier reading, the user can't see why a decision changed, and audit trails are absent by construction.

Concretely:
- An agent says "user prefers dark mode" on Monday, "user prefers light mode" on Wednesday. Mem0 emits an `UPDATE` and the dark-mode reading is gone. There's no record that the user ever changed their mind.
- A code-review system stores "we use gRPC for inter-service comms" from an architecture decision. Six months later a PR adds a REST endpoint. The system has no structural primitive that flags the contradiction at PR-open time.
- An agent loop re-asserts the same fact 50 times before finding a corner case where it's wrong. The 50 ADDs cost real money and Mem0 has no way to skip them.

These are different framings of the same gap: **memory as a flat retrieval system loses structural information about how facts evolved over time.**

## The solution

Driftgraph is a sparse-binary graph memory that runs as a complementary layer:

- **At write time**: every new fact is encoded into a 2048-bit sparse representation. The graph checks whether it matches an existing memory by SDR overlap; if it does AND has a different label (reviewer, decision-owner, topic, CVE-ID, anything), it forks rather than overwrites — preserving both readings linked by an explicit `supersedes` edge.
- **At query time**: any retrieval (yours, Mem0's, RAG, whatever) gets enriched with `history_len`, `superseded_by`, `withdrawn_at` annotations. You see "Mem0 returned X" *and* "X has 2 prior versions you might want to know about."
- **At cost**: zero LLM calls on the write path. Microseconds per write at any scale.

It does not replace your retrieval system. It **adds drift-awareness on top**.

## Three concrete use cases (with vivid examples)

### 1. Architectural decision watchdog

A team's architecture document says: *"All inter-service communication uses gRPC."*

Six months later a PR adds:
```
Add REST endpoint /api/orders/place between order-service
and inventory-service.
```

**Without Driftgraph**: The PR gets reviewed on technical merit. Nobody cross-references the architecture document. Six PRs later, REST is everywhere and the consistency was lost.

**With Driftgraph**: The architecture decision was ingested with `label=architect_decision`. The PR ingests with `label=dev_PR`. SDR overlap is high (both about inter-service comms), labels mismatch, **drift event fires at PR-open time**. Reviewer gets a notification: "this PR contradicts an earlier decision by `<arch>` from `<date>`." Reviewer chooses to ratify the change (creating a real new decision) or reject it.

### 2. Agent memory with audit trail

An agent has stored: *"User wants daily standups at 09:00 PT."*

Two months later the user says: *"Move standups to 14:00 ET."*

**Without Driftgraph**: Mem0 silently UPDATEs. The agent now thinks 14:00 ET. If the user later asks "did I always have my standups in the afternoon?" the agent has no idea.

**With Driftgraph**: Both readings stored as separate nodes. Lineage chain has length 2. Agent can answer: "no — until [date], your standups were at 09:00 PT; you changed them on [date]." Compliance/explainability built in.

### 3. Cost reduction on idempotent / repetitive streams

A CI system retries a flaky test, logging the same "test_foo failed: timeout" payload 100 times. A monitoring agent tries to ingest each one.

**Without Driftgraph**: Mem0 runs an LLM extraction on each — 100 LLM calls, 100x token cost. Final memory is the same.

**With Driftgraph cascade mode**: First payload triggers a `spawn`, hits Mem0. Subsequent 99 are detected as `update` actions (pure duplicates), Mem0 is **skipped**. 99% LLM-cost savings on this stream. (See cost calculator: at 1M writes/day with 80% duplicate rate, this saves ~$1.46M/yr.)

## What this is NOT

- **Not a replacement for vector RAG** — it's an audit layer alongside it.
- **Not a smarter retrieval** — Mem0 wins LoCoMo recall by 32 percentage points and we honestly report that.
- **Not magical drift detection** — the system needs *some* label channel (reviewer ID, decision-owner, topic tag, CVE-ID). With no labels, drift detection is 0%, and we say so in the paper.
- **Not for short-conversation Q&A** — that's where Mem0/Letta excel; Driftgraph adds nothing meaningful there.

## How it compares

| Dimension | Mem0 / Letta | Zep | Vector RAG | **Driftgraph** |
|---|---|---|---|---|
| Retrieval recall on dialogue | High | High | Medium | Low (not its job) |
| LLM call per write | Yes | Yes | No | **No** |
| Cost per 1M writes | ~$5,000 | ~$5,000 | $0 | **$0** |
| Drift detection at ingest | Silent overwrite | Time-stamped supersession | None | **Explicit fork + flag** |
| Preserves contradicting readings | No | Yes | No (no notion) | **Yes** |
| Walks supersession history | No | Yes | No | **Yes (`lineage`)** |
| Re-assertion handling | No | No | No | **Yes (Option A withdrawal)** |
| Requires label channel | No | No | No | **Yes (load-bearing)** |
| Validated drift detection rate | 0% (k8s revert pairs) | Untested | N/A | **35–94%** depending on label channel |

## Architecture

### Three deployment patterns

**Pattern A: standalone audit layer** — runs next to your existing memory system. Receives a copy of every write. Exposes `query()` with annotations. Existing system is untouched.

**Pattern B: Mem0 augmentation (the hybrid we built)** — wraps Mem0 + Driftgraph behind a unified `add()` / `query()`. Cascade mode skips Mem0 LLM calls on duplicates. Annotations inline in retrieval.

**Pattern C: MCP server** — exposes `add`, `query`, `lineage`, `current_of`, `stats` as MCP tools. Drop into Claude Desktop / Cursor / any MCP-aware agent.

### Technical specs

| Component | Detail |
|---|---|
| SDR encoding | PCA whiten → random projection → WTA, 2048 bits, ~200 active |
| Embedder | Any (sentence-transformer default) |
| Storage | NetworkX in-memory graph + bit-packed inverted index |
| Persistence | Pickle (current); SQLite/Postgres (planned for production) |
| Per-write cost | ~1 ms at 100k-node scale (CPU) |
| Memory footprint | ~256 KB per 1k nodes |
| Languages | Python (server); MCP / REST clients language-agnostic |

## Pricing model (rough sketch — for messaging evaluation)

| Tier | What's in it | Target customer | Price |
|---|---|---|---|
| **OSS Core** | Python library + MCP server, self-hosted. Apache 2.0. | Hackers, individual researchers, hobbyist agent builders | Free |
| **Driftgraph Cloud — Starter** | Hosted MCP endpoint, 100k writes/mo, 1 user_id, web dashboard for lineage browsing | Solo devs, small product teams | $29/mo |
| **Driftgraph Cloud — Team** | 1M writes/mo, multi-tenant, SAML SSO, per-team dashboards, retention policies | Mid-market eng teams using AI tools | $299/mo |
| **Driftgraph Enterprise** | Self-hosted with support, on-prem, audit-log export, regulated-industry deployment kit | Compliance-driven (fintech, healthcare, defense) | Custom (~$50–250k/yr) |

The OSS layer is the wedge — researchers and agent builders adopt it, enterprises buy support and the dashboard.

## Roadmap

### Now (validated, working code)
- Sparse-binary graph memory with confusion / spawn / refine actions
- Temporal supersession edges with Option A re-assertion withdrawal
- MCP server stub
- Hybrid Mem0+Driftgraph prototype with cascade mode
- Cost calculator

### Next 30 days (the sale-ready phase)
- Persistence layer (SQLite default, Postgres for Cloud)
- Multi-tenant Cloud deployment with one-page sign-up
- Web UI for lineage browsing on a stored memory
- Three pilot integrations: Cursor / Claude Code / a code-review tool
- Real customer interviews — find one design partner

### Next 90 days
- Zep parity for point-in-time queries (`valid_from` / `valid_until`)
- Integrations: Letta backend adapter, RAG re-rankers, Pinecone/Weaviate sidecar
- LangChain / LlamaIndex memory connectors

### Beyond
- Sparse autoencoder encoder (research track) for monosemantic sparse codes
- Domain-specific deployment kits (compliance for fintech / health / legal)
- Cross-organization memory federation with privacy-preserving SDR exchange

## What we'd want to test in messaging

The four positioning angles — pick the one(s) that resonate with your target buyer:

1. **"The audit layer your memory system forgot to ship"** — pitches to compliance-conscious buyers (legal, fintech, healthcare). Talks about explainability, lineage, "why did the agent change its mind?"

2. **"Cut your Mem0 bill by 80% on idempotent streams"** — pitches to cost-sensitive infra buyers. Talks about cascade mode and the cost calculator.

3. **"Catch architectural drift the moment a PR is opened"** — pitches to engineering managers / staff engineers. Talks about specs vs implementation, the 35–94% drift-detection precision on labelled corpora.

4. **"Drift-aware memory for agents that need to be trusted"** — pitches to AI-product builders. Talks about agent loops, contradicting beliefs, the supersession primitive as a safety / trust feature.

## Validation evidence (real numbers from our experiments)

- **94% drift fire rate on labelled kernel reverts** (V1 corpus, 84 pairs, subject-tag label channel)
- **0% drift detection on Mem0** on the same class of data (k8s 28 pairs, gpt-4o-mini extraction)
- **1350× faster build time than Mem0** on LoCoMo (1.1 s/convo vs 1486 s/convo)
- **Reproduces continual-learning baseline** (Split-CIFAR-100, 31.96% AA seed-42, on par with KNN store-all)
- **80% Mem0 call reduction on verbatim-repetition streams** in cascade mode (validated synthetic)

All numbers from the research paper (`paper/paper.pdf`) — same code, fully reproducible.

## Open questions for messaging evaluation

These are the bets we're making — push back on any that feel wrong:

1. **Is "audit layer" the right metaphor?** Alternatives: "drift watchdog," "memory linter," "lineage tracker."
2. **Should cascade mode be the lead message** (saves $$) **or the supporting message** (drift detection is the real value)?
3. **Where on the OSS-vs-commercial spectrum is the wedge?** Pure-OSS with paid hosted? Free dev tier with paid team? Free-forever local + paid Cloud?
4. **Which pilot use case has the most pull**: PR/spec watchdog, agent memory audit, or cost reduction?
5. **What's the right name?** Driftgraph is descriptive but boring; needs vibes-check.
