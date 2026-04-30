# Customer Objectives — Driftgraph as a memory-system complement

> Premise: Driftgraph isn't sold standalone. It wraps an existing
> retrieval/memory layer (Mem0, Letta, RAG, vector store) and adds
> three complementary primitives — content-aware contradiction
> detection (SDR similarity gate + local NLI verifier), permanent
> supersession history with prior text preserved on graph nodes, and
> selective LLM-call gating for cost reduction. The drift detection
> mechanism is the SDR + NLI pipeline; source/user metadata is stored
> on nodes for audit but does not enter the contradiction decision.
> Customer value comes from the *combination*, not from us replacing
> anything.

This document maps customer archetypes to the specific objectives
Driftgraph + their existing memory system can satisfy. Each archetype
has a primary job-to-be-done, success metrics, what we provide that
their current stack can't, and the gaps we don't yet serve.

---

## Archetype 1: AI Engineering Lead at a B2B SaaS

**Profile.** Owns the AI-feature surface in a customer-facing product
(support copilot, writing assistant, code reviewer, etc.). Ships agents
to paying customers, owns the on-call for "the agent did something
weird." Works with Mem0 / Letta / OpenAI Memory / a homegrown RAG.

**Primary objective.** *Ship agents that don't contradict themselves
across sessions.* The pain is the support ticket "the agent told us
X on Monday and Y on Wednesday, what's correct?" — the agent has no
mechanism to know it ever said X.

**Secondary objectives.**
- Reduce manual prompt-tuning hours spent debugging "why did the agent
  forget the previous decision?"
- Keep the agent's behavior auditable for the customer's compliance team
- Avoid lock-in to any single memory vendor

**What winning looks like.**
- "We surface a `superseded_by` flag on agent answers when the underlying
  memory has been contradicted; users see *both* readings and a
  timestamp."
- Customer trust metric (NPS / retention) tied to fewer
  contradictory-agent incidents.
- Agent-reliability dashboard with `drift_events_per_session` as a
  first-class measurement.

**What we provide.**
- Content-aware contradiction detection at write time, no LLM call:
  SDR similarity finds candidates, a local NLI model judges
  contradiction. Catches real preference flips Mem0's own UPDATE
  logic misses (validated 2/2 on a textbook dark-mode flip where Mem0
  emitted 0 UPDATE events).
- `query_with_lineage()` returns retrieval results enriched with
  prior reading text + timestamps + contradiction probabilities,
  ready for direct injection into the LLM context window.
- Cascade mode reduces Mem0/Letta cost on repetitive ingestion (a
  separate primitive; orthogonal to the audit-ledger pattern).

**What we don't yet provide.**
- Pre-built UI components for surfacing supersession in chat.
- Multi-tenant Cloud (you'd self-host today).
- Streaming / push notifications when drift fires.

**Metric we'd target.**
- "Agent contradicts itself" tickets per 1k active users, before vs after.

---

## Archetype 2: Platform / Infra Engineer scaling LLM costs

**Profile.** Runs the infrastructure underneath an AI-heavy product.
Watches the OpenAI/Anthropic bill creep month-over-month. Has been
asked to "cap LLM spend without breaking features."

**Primary objective.** *Make memory-write LLM costs sub-linear in
agent traffic.* The pain is that every `add()` to Mem0 is an
extraction call, and on retry-heavy / idempotent traffic this scales
poorly. At 1M writes/day with 80% duplicate rate, the difference
between $1.83M/yr and $0.36M/yr is real money.

**Secondary objectives.**
- Predictable p95 write latency (currently dominated by LLM tail).
- Bound the blast radius if an OpenAI rate limit fires.
- Self-hosted option for customers with data-residency requirements.

**What winning looks like.**
- A line on the cost dashboard for "Mem0 calls deflected by Driftgraph
  cascade" trending up as agent traffic scales.
- An on-call runbook entry: "if OpenAI is degraded, Driftgraph keeps
  serving reads with stale-but-flagged data."

**What we provide.**
- Cascade mode: graph drift-checks first, only invokes Mem0 when
  novel content arrives. Validated 80% reduction on verbatim streams.
- No-LLM write path means linear scaling on hardware, not on tokens.
- Self-hosted with the same Apache-2.0 license, or hosted Cloud
  later.

**What we don't yet provide.**
- Production-grade persistence (current implementation is in-memory
  + temp Qdrant; needs SQLite/Postgres).
- Multi-tenant rate limiting.
- Distributed deployment (single-node only today).
- Validated cost-reduction numbers on live workloads (only synthetic
  + small-corpus measurements).

**Metric we'd target.**
- Cost per 1M active-user-writes, with cascade on vs off.
- p95 write latency reduction during LLM provider degradation.

---

## Archetype 3: Compliance / Risk Officer in regulated industries

**Profile.** Healthcare, fintech, legal, defense. Their company is
deploying AI agents for advice/decisions, and a regulator (FDA, FINRA,
SEC, DPA, etc.) has asked "how does the model decide?" and "what did
the model know when it gave that advice?"

**Primary objective.** *Convert agent memory into a regulator-proof
audit trail.* The pain is that current LLM-memory systems silently
overwrite — when asked to reconstruct what the agent knew at
decision time, there's no record of prior beliefs.

**Secondary objectives.**
- Pass external audit without consultants reverse-engineering chat
  logs.
- Satisfy "right to explanation" requirements (GDPR Article 22,
  EU AI Act, NYC AEDT law).
- Defensible data-retention policy on memory state.

**What winning looks like.**
- An audit query: *"For decision D made on date T, show every
  memory that was current then, every memory that has since been
  superseded, and the supersession events with timestamps."*
  Driftgraph can answer this from `lineage()`. Mem0/RAG
  fundamentally cannot.
- "Why did the agent change its mind?" → one query returns the
  supersession edge with the contradicting input.

**What we provide.**
- Append-only structural memory: nodes never get destroyed by
  contradiction, they get forked and linked. Original text preserved
  on every superseded node.
- `lineage()` walks the supersession chain end-to-end with
  timestamps, source, and the NLI contradiction probability that
  triggered the supersession event.
- `withdrawn_at` flags when a reading was retracted (Option A).
- Native graph data model auditable without running an LLM in the
  explanation path. The drift signal itself comes from a small local
  NLI model (DeBERTa-v3, ~440 MB) — no third-party API calls in
  production.

**What we don't yet provide.**
- Time-travel queries ("what was the current state at time T?") —
  this is the Zep-parity feature and is roadmap.
- Tamper-evident logs (cryptographic chaining).
- Pre-built compliance reports (SOC 2, HIPAA, etc.).
- Customer-data redaction primitives.

**Metric we'd target.**
- Audit-completion time: hours from "auditor asks" to "answer
  delivered."
- % of agent decisions with full provenance chain available.

---

## Archetype 4: Staff Engineer maintaining a large codebase

**Profile.** Owns architecture at a 50–500-engineer company. Authored
the design document that says "all inter-service comms use gRPC."
Watches PRs land that quietly violate it. Currently relies on review
fatigue and tribal knowledge.

**Primary objective.** *Catch architectural drift at PR-open time,
not three sprints later in production.* The pain is that there's no
mechanical signal that "this PR contradicts a prior decision" — and
by the time someone notices, it's already been merged twice over.

**Secondary objectives.**
- Reduce review burden on architects (they're the bottleneck).
- Make the architecture document itself queryable.
- Onboard new engineers faster — they ask the system, not the
  architect.

**What winning looks like.**
- A GitHub Action: when a PR is opened, the body+diff is ingested
  with `label=dev_PR`; if it triggers drift against a node labeled
  `arch_decision`, post a comment linking to the prior decision.
- Detection rate: 80%+ of architectural-drift PRs flagged at open
  time, with <20% false-positive rate (depends on label cleanliness).

**What we provide.**
- SDR-similarity + NLI contradiction detection on PR text streams.
  No label channel required (NLI does the content-level check
  directly). Catches "this PR contradicts an earlier architectural
  decision" without needing a tag taxonomy.
- For corpora that *do* have labeled provenance (kernel commits with
  subject-prefix tags), the label-amplifier mode still applies — 94%
  fire rate, 51% correct-target precision via Mem0 anchoring.
- Plays as a side-process; doesn't gate the PR pipeline.
- MCP server lets a Claude Code / Cursor agent query lineage during
  review.

**What we don't yet provide.**
- GitHub App / GitLab App / Bitbucket App integrations.
- Spec-document parsers (need to ingest specs as labeled inputs
  manually today).
- Automated label inference (today the user picks the label channel).

**Metric we'd target.**
- Architectural-drift PRs caught at open time / total architectural-
  drift PRs (recall).
- False-positive rate on PR comments (precision).

---

## Archetype 5: Agent-Framework Vendor (a Letta or Mem0 competitor / partner)

**Profile.** Building a commercial agent platform. Competes on agent
quality, trust, and enterprise readiness. Looking for differentiation
that compliance-conscious enterprises will pay for.

**Primary objective.** *Add "drift-aware" as a differentiating
capability without rebuilding the memory layer from scratch.* The
pain is that adding lineage / audit-trail features in-house would
take 6–12 months of focused work and pull engineers off other
roadmap items.

**Secondary objectives.**
- Faster time-to-market on enterprise features.
- Real measurable trust/reliability metrics in marketing materials.
- Open-source / OEM-friendly licensing.

**What winning looks like.**
- Their product page lists "drift-aware memory" alongside
  "personalization" and "self-improvement."
- Joint case studies with regulated customers showing audit-trail
  recovery.

**What we provide.**
- Apache-2.0 licensing means they can embed without negotiation.
- Drop-in MCP server pattern means integration is a config change,
  not a code change.
- Independent design from Mem0/Letta means we're not a competitor's
  fork.

**What we don't yet provide.**
- White-label / OEM support agreements.
- Enterprise SLA backing.
- Pre-validated integrations with the major frameworks (LangChain,
  LlamaIndex, AutoGen).

**Metric we'd target.**
- # of OSS frameworks shipping with Driftgraph as an option.
- # of paid framework vendors offering it as a tier.

---

## Archetype 6: Researcher / power user / hobbyist

**Profile.** Postdoc, PhD student, indie hacker. Reads HN. Wants to
play with sparse-coding memory, episodic-vs-semantic distinctions,
or new benchmark domains.

**Primary objective.** *Have a working, well-documented sparse-binary
memory implementation to experiment with.* The pain is that HTM /
NuPIC are ossified, Kanerva's SDM is largely theoretical, and most
modern "memory for LLMs" systems are either closed-source or built
around dense embeddings.

**Secondary objectives.**
- Reproducible benchmarks they can compare new ideas against.
- Open code with permissive license.
- Citable paper for their own research.

**What winning looks like.**
- A blog post or arXiv paper citing Driftgraph as a substrate for
  their own work.
- GitHub issues asking thoughtful research questions.
- Collaborator inquiries for joint papers.

**What we provide.**
- Apache-2.0 OSS, full reproducibility through `paper/results.tex`
  macros.
- Validated benchmarks on CIFAR-100, LoCoMo, Linux kernel.
- Clean code with a small surface area (graph_memory.py is one file).

**What we don't yet provide.**
- Tutorials beyond the README.
- Community channel (Discord / Slack).
- Issue-triage / PR-review SLAs.

**Metric we'd target.**
- arXiv citations.
- GitHub stars / forks / contributors.
- Successful issue resolution time.

---

---

## Fit criteria (revised)

Driftgraph used to require a labeled source channel for drift to
fire. The current design (SDR + NLI) removes that constraint —
content-aware contradiction detection works on label-poor data. The
remaining "good fit" criteria are:

- **The corpus has discrete writes you can intercept** (vs. a giant
  static document corpus). Driftgraph hooks every `add()`; nothing to
  hook means nothing to detect.
- **Contradictions are the failure mode you care about**, vs.
  fabrications-from-thin-air. We catch contradictions against
  existing memory; we don't validate uniquely-novel claims (that's
  Self-RAG / fact-checking territory).
- **Latency budget tolerates ~50–100 ms per write** (the local NLI
  inference). For high-throughput streaming where every ms matters,
  use SDR-similarity-only mode and accept some false positives.
- **Storage of prior text is acceptable** for the audit/lineage
  feature. If not, deploy with `store_text=False` and lose only the
  LLM-context-injection capability.

Bad fit:
- **Single-source streams with no contradicting prior fact in the
  KB.** Use a fact validator (LLM-as-judge, retrieval + verification)
  instead.
- **Throughput-critical pipelines (>100 writes/sec sustained per
  node).** NLI on CPU caps at ~10–20 writes/sec; use a GPU or a
  smaller distilled NLI model, or fall back to SDR-only.

---

## Cross-archetype: which objectives matter most given a single pilot?

If your pilot is at your own work organization, the most likely match
is some blend of Archetype 1 (AI engineering lead) and 4 (architectural
drift). If it's "we need an audit layer for our AI deployment,"
Archetype 3.

Each archetype has a different test we'd want to run during pilot:
- A1: drift-events / contradictions caught per agent session
- A2: cost reduction with cascade enabled
- A3: audit-query latency and coverage
- A4: PR-comment precision/recall on a real codebase

Pick the archetype that matches your pilot context, and the pilot
metrics fall out cleanly.

---

## Open questions for you to clarify

1. **Which archetype is your pilot?** That determines which feature
   gaps we close first (persistence vs UI vs GitHub App vs
   time-travel).
2. **Is the "no commercial intent" stance soft or hard?** A1, A2, A4
   are good bizdev paths; A6 is a pure OSS path. The roadmap
   diverges at this fork.
3. **Do you have access to a real corpus from your work pilot context
   yet?** If yes, we can stop using k8s/kernel as proxies and start
   getting domain-specific signal.
