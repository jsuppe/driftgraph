# 18 — Driftgraph: Workplace Pitch (one-pager)

**Status:** Active as of 2026-06-06. Reframed after the bitemporal-
awareness QA experiment (see `16-ROADMAP.md` → "Bitemporal-awareness
validation") falsified the original "knows when it's been contradicted"
framing as a QA-quality claim. The defensible headline moved to
**graph-RAG-with-structured-claim-extraction as a hallucination
reduction wedge**, with standalone drift detection retained as a
secondary capability.

The body below is the forwardable artifact. Update in place when
empirical numbers move.

---

# Driftgraph

*A graph-RAG memory layer that grounds your team's LLM in structured
facts, not noisy prose.*

## The problem

Three weeks after a team makes a decision with an LLM, the reasoning
is gone. The Slack thread is buried. The doc was never written. The
engineer who drove it is in a different sprint. The next person hits
the same problem, asks Copilot, and Copilot — having no real memory
of the team's prior decisions — **invents a plausible-sounding answer
that's wrong about 1 time in 12**.

This is invisible cost: re-derivation, confident hallucinations,
forgotten rationale. It compounds as the team grows and as more of
the team's work flows through LLMs.

## What Driftgraph is

A self-hostable memory layer that ingests **every Copilot Chat session
your engineers have in VS Code**, extracts the *decisions and reasoning*
behind their code changes as structured `(subject, predicate, object)`
claims, and stores them in a knowledge graph with explicit provenance
back to the source session.

When tomorrow's engineer asks Copilot *"why do we use SQLite for this
service?"*, Copilot calls Driftgraph and answers from the team's actual
decision record — grounded in retrieved claims with citations, not in
re-summarized prose.

## How it works

1. **Capture.** VS Code's built-in OpenTelemetry export ships every
   Copilot Chat session — full prompts, full responses, tool calls —
   to a Driftgraph collector running in your VPC. No engineer install.
   No IDE plugin. Configured via the managed VS Code settings your org
   already controls.
2. **Extract.** Each session, paired with the code change it produced,
   is run through a small extractor LLM that pulls out *structured
   claims*: goal, chosen approach, considered alternatives, rationale,
   affected services. Each claim carries a provenance edge back to the
   source session.
3. **Store.** Claims become nodes in a graph keyed by entity (service,
   endpoint, library, config flag). Re-claims over the same entity
   are linked by supersession edges with timestamps so the project's
   decision history is queryable.
4. **Serve.** Driftgraph publishes itself as an MCP server. Every
   future Copilot session can call `recall`, `why`, `reflect` directly.
   Engineers don't change how they work; Copilot becomes aware of the
   team's institutional memory.

## What your team gets

- **~3× lower LLM hallucination.** On a controlled benchmark
  (Linux kernel `drivers/net` 2-year corpus, 184 questions, blind
  judged), structured-claim graph RAG cut hallucination from
  **8.2% (flat vector RAG) to 2.7%** — the LLM stops asserting
  features that aren't really there.
- **Real provenance, not summaries.** Every answer cites the
  specific session and code change that produced the underlying
  claim. "Why do we do it this way?" gets answered with the
  original reasoning, not a paragraph of paraphrase.
- **Drift detection as a built-in workflow.** As decisions get
  revised, Driftgraph flags contradictions in the team's history
  at **93% precision** on a real-world drift benchmark. Wire into
  Slack alerts for "this PR contradicts a Q1 architectural
  decision" notifications.

## Why now

The "graph RAG" category — Microsoft GraphRAG, HippoRAG 2, LightRAG
— emerged over the past 18 months as the dominant pattern for
grounding LLMs in organizational knowledge. Driftgraph is built on
the same canonical techniques (HippoRAG retrieval, entity-relation
extraction, PPR over a knowledge graph). Where it differs:

- **Structured-claim extraction.** Most graph-RAG products index
  document chunks; we extract `(subject, predicate, object)` triples
  and index those. The LLM works with explicit facts at query time,
  not paragraphs. This is what produces the hallucination-rate gap.
- **Bitemporal substrate.** Claim history is tracked in the graph
  (every claim has `observed_at` and SUPERSEDES edges). We use this
  for *drift detection* (alerting when claims supersede each other),
  not for hard active-filtering at query time. We tested both;
  query-time temporal filtering empirically hurt QA quality, so we
  let the LLM see all retrieved claims and reason about contradictions
  itself. The data model remains rich; the query semantics are
  conservative.
- **Permissive open-source substrate.** Postgres 16 + Apache AGE 1.5
  + pgvector throughout. Apache 2 / PostgreSQL licensed. Self-host
  with no vendor lock-in.

## Pilot scope (30 days, one project)

- One project, ~10 repositories, one engineering team.
- Driftgraph runs as a Docker container inside your VPC. No session
  data leaves your network.
- Setup: one managed VS Code settings push, one GitHub App install,
  one container deployment. No code-level changes to any repo.
- After 30 days we deliver: number of decisions captured, sample
  `why` traces on real questions the team asked, hallucination rate
  measurement (we'll have engineers grade 50 random answers blind),
  drift events flagged, and an engineer survey on usefulness.

You decide whether to expand to other teams.

## Technical notes

- **Substrate:** Postgres 16 + Apache AGE 1.5 + pgvector. Apache 2 /
  PostgreSQL licensed throughout. No commercial dependency.
- **Capture:** VS Code's standard OpenTelemetry GenAI export. No
  proprietary IDE plugin. Schema follows the OTel GenAI Semantic
  Conventions.
- **Query:** MCP server consumed by Copilot. Standard protocol, no
  proprietary client.
- **Isolation:** Postgres schema-per-project. Your data, your
  namespace, your retention policy.

---

*Contact: [you]. Pilot can start as soon as your security review
clears the VS Code OTel settings push and the in-VPC container
deployment.*
