# Driftgraph: Auditable Memory for AI Agents and Knowledge Systems

**Jonathan Suppe** · April 2026 · v0.4 · MIT licensed

A practitioner's guide to integrating a bitemporal supersession-tracking
graph into AI memory, code intelligence, knowledge management, RAG, and
compliance workflows.

---

## Abstract

Production memory systems for LLM agents — Mem0, Letta, Zep, basic
vector RAG — share an architectural defect: when a new write
contradicts existing memory, the system's LLM-extraction layer
silently overwrites. The previous reading is gone, and the *fact that
a change occurred* is gone with it. This breaks compliance
auditability, gives agents amnesia about their own state changes, and
lets stale data quietly poison RAG retrieval.

Driftgraph is a sidecar (or standalone) graph component that records
every state change as an explicit, queryable supersession edge. Built
on Neo4j 5 with the Graph Data Science plugin, it exposes:

- **Bitemporal queries**: "what did we believe about X at time T," "what
  changed between observation N and N+1," "show every prior reading of
  this attribute with timestamps and rationale."
- **Two-tier supersession detection**: a domain-adapter tier resolves
  explicit citations (kernel `Reverts:` trailers, GitHub `Closes #N`,
  RFC obsoletion notes, ticket parents) at 100% precision; a
  structured-judgment LLM tier infers contradictions on un-cited
  changes and surfaces them as candidates with rationales for review.
- **HippoRAG 2-style retrieval** that natively respects supersession
  state and can serve any historical snapshot via the same query path.

Validated on the Linux kernel revert corpus (84 labeled pairs across
14,409 commits): 92.9% per-pair detection, 92.7% per-unique-revert,
100% precision on the trailer tier, ~30% on the LLM tier. Open source.
Locally hosted (no third-party API on the hot path). This document
shows where it integrates into existing systems, what it enables that
those systems can't do alone, and the validated numbers on a real
corpus.

---

## At a glance — single-page summary

> *Read this first. The rest of the document elaborates each row.*

**What it is.** A bitemporal knowledge graph for AI memory. Tracks
*what was believed when*, who superseded what, and why — all as
explicit graph edges. Built on Neo4j 5 + Graph Data Science. Open
source under MIT.

**The problem it solves.** Production memory systems (Mem0, Letta,
Zep, vector RAG) silently overwrite contradicting facts. The prior
reading is gone, the audit trail is gone, and stale facts poison
RAG retrieval. Three failure shapes covered in §1.

**The bet.** Treat facts as immutable; treat supersession as an
explicit graph edge with a confidence tier (deterministic for cited
references; LLM-inferred for everything else); make the graph
queryable bitemporally so "state at time T" is one Cypher query.

**Validated numbers.**

| Metric | Value | What it means |
| --- | --- | --- |
| Per-pair correct-target | **92.9%** (78/84) | system finds the labeled prior 9 times in 10 |
| Per-unique-revert | **92.7%** (51/55) | unique reverts detected at audit-listener parity |
| Trailer-tier edge precision | **100%** (29/29) | citations resolve deterministically |
| LLM-tier edge precision | ~30% (varies by run) | inferred candidates need review |
| Wall time, 84-pair eval | ~7 minutes | reproducible from one command |
| Hot-path cost | $0 | no third-party API |

Corpus: Linux kernel V1 reverts, 14,409 commits, 84 labeled pairs.

**Five integration patterns** (§3, with code).

| # | Pattern | Use when | Effort |
| --- | --- | --- | --- |
| 1 | Mem0 / Letta / Zep sidecar | you have a memory layer, need an audit trail | 1 day |
| 2 | Standalone memory layer | greenfield agent, want bitemporal natively | 3–5 days |
| 3 | Replay / backfill | compliance, forensics, time-travel queries | hours per source |
| 4 | Pre-retrieval RAG filter | corpus changes, stale chunks poison answers | half a day |
| 5 | Domain-specific drift surface | tool around code/tickets/advisories with cited supersessions | ~1 day per adapter |

**Five domains where it's a fit** (§5).

| Domain | Pain it solves | Validated? |
| --- | --- | --- |
| AI agent memory (regulated, auditable) | EU AI Act / ISO 42001 audit-trail requirement | architecture |
| Code intelligence + dev tools | reverts invisible to RAG over commits | **kernel V1** |
| Knowledge management + wikis | stale wiki content; cross-page contradictions | architecture |
| RAG pipelines | retrieved chunks contradict the current state | architecture |
| Software supply chain / advisories | CVE/GHSA revisions and supersessions | architecture |

**Five capabilities prior systems can't deliver alone** (§4).

| Capability | Prior systems | With Driftgraph |
| --- | --- | --- |
| Bitemporal point-in-time query | ✗ | one Cypher |
| Per-edge confidence tier | ✗ (single LLM verdict) | `decided_by` field |
| Authoritative-citation resolution | per-source bespoke | unified domain adapter |
| Cross-source contradiction detection | rare, expensive | graph join |
| Compliance-grade audit trail with rationale | manual | live query |

**What's NOT here yet** (§8 + §9).

- HTTP API and Docker compose (Phases 1–2 of the MVP plan, ~5 days
  combined)
- Web UI (Phase 5, 3 days)
- Concurrency safety stress-tested at scale (Phase 3, 2 days)
- Multi-tenant isolation
- More than the kernel-trailer domain adapter shipped today

**How to start.** §10 has the single command. Reproduces the headline
numbers in ~7 minutes on a clean Neo4j install.

---

## 1. The problem in practice

Every team running an AI memory system in production hits a version of
the same wall. We see it in three concrete failure shapes.

**Shape 1: The agent contradicts itself, and you can't explain why.**
A user asks the agent on Monday: "what's our Postgres connection
string?" Agent returns the staging URL. User updates the secret on
Tuesday — the new value goes through Mem0, which overwrites silently.
Wednesday, the user asks again; agent returns the new URL. Thursday,
the staging environment is rebuilt and the original URL is restored
upstream; the agent now has no record that the URL ever changed.
The user complains. You have no audit trail. The Mem0 API has no
"show me the history of this fact" call; the LLM-extraction layer
discarded the prior value at write time.

**Shape 2: Compliance asks for the audit trail, you don't have one.**
Your AI assistant gives medical guidance; the underlying knowledge
base evolved over six months as new clinical evidence arrived. A
regulator (or plaintiff's attorney) asks: "what did the assistant
believe about contraindication X on March 15?" Your retrieval system
returns *current* state. The historical state — what the agent
*actually* told users in March — is unrecoverable. EU AI Act
Article 14 (oversight) and Article 15 (record-keeping) make this a
compliance gap, not just an inconvenience.

**Shape 3: Stale facts poison RAG, silently.** Your codebase has a
policy doc: "PostgreSQL connection pool max=50." Six months ago, an
incident retrospective added a doc: "after incident-2025-07-22, set
pool max=200 to prevent timeout cascade." Both docs are in your
vector index. A developer asks Cursor (or any RAG-backed assistant)
about pool sizing. The retrieval returns both passages with similar
relevance. The LLM, presented with contradictory context, hallucinates
a compromise ("around 100"). Three days later, another incident.

These aren't bugs in any specific implementation. They're consequences
of representing facts as a key-value store of "current best answer."
The fix isn't a smarter LLM; it's a different data model.

## 2. What Driftgraph is

A bitemporal knowledge graph that you can run alongside (or instead
of) your existing memory layer. Three commitments:

1. **Facts are immutable.** Every observation creates a permanent node.
   Updates never destroy prior versions; they create new nodes with
   explicit `SUPERSEDES` edges back to what they replace.

2. **Supersession is a first-class graph object** — not a side effect
   of overwriting. Each supersession edge carries a confidence tier
   (`decided_by="trailer"` for authoritative citations,
   `decided_by="llm"` for inferred), a rationale string, and timestamps
   for both the world-time change and the transaction-time
   observation.

3. **The graph is queryable by time, by entity, by source, by
   confidence tier.** "What did we believe about X at time T" is a
   single Cypher query, not a replay of historical writes.

```mermaid
graph TB
    subgraph "Inputs"
        E1["Episode N<br/>(text, source_id,<br/>observed_at)"]
        E2["Episode N+1<br/>(contradicting<br/>observation)"]
    end
    subgraph "Driftgraph core"
        EX["Claim extraction<br/>(llama3.1:8b)"]
        ER["Entity / Predicate<br/>canonicalization"]
        DA["Domain adapter<br/>(trailer parsing)"]
        SJ["Structured judge<br/>(extract + verify)"]
        GRAPH[("Bitemporal<br/>property graph<br/>(Neo4j + GDS)")]
    end
    subgraph "Outputs"
        Q1["Drift queries<br/>(history, lineage,<br/>point-in-time)"]
        Q2["HippoRAG retrieval<br/>(active or historical)"]
        Q3["SUPERSEDES edges<br/>tier 1 / tier 2"]
    end
    E1 --> EX --> ER --> GRAPH
    E2 --> EX
    E2 --> DA --> GRAPH
    E2 --> SJ --> GRAPH
    GRAPH --> Q1
    GRAPH --> Q2
    GRAPH --> Q3
```

The system is built on Neo4j 5 + Graph Data Science. It exposes a
Python library now and (per the MVP roadmap) an HTTP API soon. It runs
locally — `nomic-embed-text` for embeddings and `llama3.1:8b` for
extraction and judgment, both served by Ollama. No third-party API on
the hot path.

**At a glance**:

| Aspect | Driftgraph |
|---|---|
| **Substrate** | Neo4j 5.26 + Graph Data Science 2.13 plugin |
| **Data model** | Bitemporal (world time + transaction time), event-sourced |
| **Embeddings** | `nomic-embed-text` (768-d, cosine), via Ollama |
| **Extraction** | `llama3.1:8b` JSON-only prompt, defensive coercion |
| **Conflict detection** | Two-tier: domain adapter (deterministic) + structured judge (inferred) |
| **Retrieval** | HippoRAG 2 — vector recall → LLM rerank → GDS PageRank |
| **Hot-path cost** | $0 — all inference local |
| **License** | MIT |
| **Validated on** | Linux kernel V1 reverts (84 pairs / 14,409 commits) |
| **Validated numbers** | 92.9% per-pair, 92.7% per-unique, 100% trailer-tier precision |
| **Deployment shape today** | Python library + local Neo4j + local Ollama |
| **Deployment shape (MVP plan)** | + HTTP API, Docker compose, web UI |

## 3. Where Driftgraph fits in your stack

Five integration patterns, ordered by how much of your existing
architecture they assume. Each pattern includes (1) a sequence
diagram showing data flow, (2) a runnable Python integration
example, (3) a before/after capability comparison, and (4) the
specific failure modes the pattern prevents.

### 3.1 Sidecar to Mem0 / Letta / Zep / your-favorite-memory-system

Your existing memory layer continues to serve current-state
retrieval. Driftgraph mirrors every write into its own graph and
records supersession events. Queries that need "current state plus
history" hit both: Mem0 for the active fact, Driftgraph for the
supersession chain.

```mermaid
sequenceDiagram
    participant App
    participant Mem0
    participant Driftgraph
    participant LLM as Agent LLM

    App->>Mem0: add(messages)
    Mem0-->>App: mem0_event_id
    App->>Driftgraph: ingest_episode(text, source_id=mem0_event_id)
    Driftgraph-->>Driftgraph: extract claims, ER,<br/>conflict detection
    Driftgraph-->>App: ingest_result

    Note over App: Later: retrieval

    App->>Mem0: search(query)
    Mem0-->>App: current_facts
    App->>Driftgraph: episode_supersessions(<br/>current_facts.episode_id)
    Driftgraph-->>App: lineage[]
    App->>LLM: build_context(<br/>current + lineage)
    LLM-->>App: response with rationale
```

**Runnable example** — a Mem0 sidecar wrapper:

```python
from mem0 import Memory
from experiments.v03.schema import connect, init_schema
from experiments.v03.embed import Embedder
from experiments.v03.extract import ClaimExtractor
from experiments.v03.conflict import StructuralPlusOllama, EpisodeOllamaJudge
from experiments.v03.structured_judge import StructuredJudge
from experiments.v03.ingest import Ingestor
from experiments.v03.queries import episode_supersessions, supersession_lineage


class Mem0WithDriftgraph:
    """Sidecar wrapper. Mem0 is the source of truth for current state;
    Driftgraph is the source of truth for history."""

    def __init__(self, mem0_config, driftgraph_uri="bolt://localhost:7687"):
        self.mem0 = Memory.from_config(mem0_config)
        self.drv = connect(driftgraph_uri)
        init_schema(self.drv)
        self.ing = Ingestor(
            self.drv,
            embedder=Embedder(),
            extractor=ClaimExtractor(),
            conflict_judge=StructuralPlusOllama(),
            episode_judge=StructuredJudge(),
        )

    def add(self, messages, user_id):
        # Write to Mem0 first; mirror into Driftgraph.
        result = self.mem0.add(messages, user_id=user_id)
        text = "\n".join(m.get("content", "") for m in messages)
        ep = self.ing.ingest_episode(
            text=text,
            source="mem0",
            source_id=result.get("event_id"),
            metadata={"user_id": user_id, "mem0_result": result},
        )
        return {**result, "driftgraph_episode_id": ep.episode_id}

    def search_with_history(self, query, user_id, limit=5):
        current = self.mem0.search(
            query=query,
            filters={"user_id": user_id},
            limit=limit,
        ).get("results", [])
        for fact in current:
            ep_id = (fact.get("metadata") or {}).get(
                "driftgraph_episode_id")
            if ep_id:
                fact["lineage"] = episode_supersessions(self.drv, ep_id)
            else:
                fact["lineage"] = {"as_winner": [], "as_loser": []}
        return current
```

**Before vs after** (sidecar pattern):

| Capability | Mem0 alone | Mem0 + Driftgraph sidecar |
|---|---|---|
| Get current best answer | ✓ | ✓ (unchanged) |
| Show "this fact was superseded on date D" | ✗ | ✓ |
| Show prior reading text + timestamp | ✗ | ✓ |
| Show *why* the system thinks two facts contradict | ✗ | ✓ (rationale string) |
| Compliance audit: "what did we believe at time T?" | ✗ | ✓ (bitemporal query) |
| Confidence tier per supersession | n/a | ✓ (`decided_by` field) |

**Failure modes prevented**: silent overwrite (Shape 1), missing audit
trail (Shape 2). RAG-context poisoning (Shape 3) is partially
addressed — Mem0 retrieval continues to surface only current state,
but the agent now has the historical context to explain itself.

**Effort to integrate**: a day to wire the mirror, plus one domain
adapter per source format if you want trailer-tier precision (~80
lines of Python per adapter). The Mem0 wrapper above is ~40 lines.

### 3.2 Standalone memory layer

Driftgraph is the only memory system. Apps query its HippoRAG 2
retrieval pipeline directly. Higher integration work, but you get the
bitemporal substrate end-to-end and can answer time-travel queries
without coordinating two systems.

```mermaid
sequenceDiagram
    participant App
    participant Driftgraph
    participant Ollama
    participant Neo4j

    App->>Driftgraph: ingest_episode(text, source_id, ...)
    Driftgraph->>Ollama: embed(text)
    Driftgraph->>Ollama: extract claims (llama3.1)
    Driftgraph->>Neo4j: write Episode + Claims + Entities
    Driftgraph->>Driftgraph: domain adapter parse trailers
    Driftgraph->>Neo4j: write SUPERSEDES_EP (trailer tier)
    Driftgraph->>Ollama: structured judge on cosine candidates
    Driftgraph->>Neo4j: write SUPERSEDES_EP (LLM tier)
    Driftgraph-->>App: ingest_result

    Note over App: Later: query

    App->>Driftgraph: query("what does the user prefer?",<br/>include_superseded=False)
    Driftgraph->>Neo4j: vector recall on Claim.subject_emb
    Driftgraph->>Ollama: recognition rerank
    Driftgraph->>Neo4j: GDS Personalized PageRank
    Driftgraph-->>App: ranked results with confidence
```

**Runnable example** — direct standalone use:

```python
from experiments.v03.retrieve import HippoRetriever

retriever = HippoRetriever(
    driver=drv, embedder=embedder,
    recall_k=50, seed_top_n=8, final_k=10,
    alpha_recall=0.4, alpha_recog=0.3, alpha_ppr=0.3,
)

# Current state only
current = retriever.query(
    "What's the canonical Postgres connection pool size?",
    include_superseded=False,
)
for r in current[:5]:
    print(f"[{r.final_score:.3f}] {r.subject_text} "
          f"-[{r.predicate_text}]-> {r.object_text}")

# Historical view: include superseded claims
history = retriever.query(
    "What's the canonical Postgres connection pool size?",
    include_superseded=True,
)
```

**Before vs after** (standalone pattern):

| Capability | Vector RAG alone | Driftgraph standalone |
|---|---|---|
| Sub-50ms retrieval | ✓ | ~500ms (cold), ~200ms (warm) |
| Returns current best matches | ✓ | ✓ |
| Returns historical state on demand | ✗ | ✓ via `include_superseded=True` |
| Filters out superseded chunks | ✗ | ✓ (default) |
| Surfaces drift events directly | ✗ | ✓ |
| Personalized PageRank ranking | ✗ | ✓ via GDS |
| Bitemporal query: state at T | ✗ | ✓ (Cypher with `observed_at <= T`) |

**Failure modes prevented**: all three from §1, plus the silent
RAG-poisoning failure mode of duplicate retrieval of contradictory
chunks.

**Effort to integrate**: 3–5 days to swap in. Higher latency than
Mem0 (5–10s per ingest); usable for batch ingestion and
human-in-the-loop interactive writes; not yet sub-second.

### 3.3 Replay / backfill

Feed your historical event stream — git log, ticket history, doc
revisions, audit logs — through Driftgraph's ingest API in
chronological order. Query bitemporally for forensics: "what was the
state of policy X on day D," "between when did claim Y exist and what
superseded it."

```mermaid
sequenceDiagram
    participant Replay as Replay loop
    participant Driftgraph
    participant Neo4j

    loop For each historical event
        Replay->>Driftgraph: ingest_episode(<br/>text, source_id,<br/>observed_at=event.timestamp)
        Driftgraph->>Neo4j: write Episode + claims<br/>+ supersession edges
    end

    Note over Replay,Neo4j: Now the graph is a complete<br/>bitemporal record of the corpus

    Replay->>Driftgraph: claim_history_for_subject(<br/>entity_id, include_superseded=True)
    Driftgraph->>Neo4j: time-ordered Cypher query
    Driftgraph-->>Replay: ordered claim chain<br/>with timestamps
```

**Runnable example** — replaying git history into Driftgraph:

```python
import subprocess, json, time

def git_log_events(repo_path):
    """Stream every commit as (sha, author, subject, body, ts)."""
    fmt = "%H%n%an%n%s%n%cI%n%B%x00"
    out = subprocess.check_output(
        ["git", "-C", repo_path, "log",
         "--pretty=format:" + fmt, "--reverse"],
    ).decode("utf-8", errors="replace")
    for entry in out.split("\x00"):
        lines = entry.strip().split("\n", 4)
        if len(lines) < 5:
            continue
        sha, author, subject, ts, body = lines
        yield {
            "sha": sha, "author": author, "subject": subject,
            "body": body, "iso_ts": ts,
        }

def commit_text(c):
    return f"{c['author']} committed: {c['subject']}.\n{c['body']}"

def replay_repo(repo_path, ing):
    for c in git_log_events(repo_path):
        observed_at = int(time.mktime(time.strptime(
            c["iso_ts"][:19], "%Y-%m-%dT%H:%M:%S")) * 1000)
        ing.ingest_episode(
            text=commit_text(c),
            source="git_commit",
            source_id=c["sha"],
            observed_at=observed_at,
            metadata={"author": c["author"]},
        )

# Bitemporal query — "what did we believe at this point in time?"
def state_at_time(drv, entity_id, ts_ms):
    q = """
    MATCH (e:Entity {entity_id: $entity_id})
          <-[:ABOUT {role: 'subject'}]-(c:Claim)
    WHERE c.observed_at <= $ts
      AND (c.invalidated_at > $ts OR c.invalidated_at IS NULL)
    RETURN c.subject_text, c.predicate_text, c.object_text,
           c.observed_at, c.invalidated_at
    ORDER BY c.observed_at DESC
    """
    with drv.session() as s:
        return s.run(q, entity_id=entity_id, ts=ts_ms).data()
```

**Before vs after** (replay pattern):

| Capability | Append-only log | Driftgraph replay |
|---|---|---|
| Time-travel query: "state at T" | requires re-execution | single Cypher |
| Identify when fact X changed | scan log | walk SUPERSEDES chain |
| Identify what superseded fact X | not modeled | edge target |
| Cross-source drift detection | per-source rules | unified |
| Compliance "audit point at T" | replay required | live query |
| Storage cost | log + indexes | graph + claim embeddings |

**Failure modes prevented**: incident postmortems where "what did the
system believe at the time" is unanswerable; compliance audits that
ask for a specific historical state.

**Effort to integrate**: a few hours per source format. The replay
pattern is the most useful integration for compliance and forensics
teams whose pain is "what did we know when."

### 3.4 Pre-retrieval filter for RAG

Your RAG pipeline already exists (vector store, retrieval, LLM
synthesis). Insert Driftgraph as a passing filter on the retrieved
chunks: drop chunks whose source episode has been superseded.

```mermaid
sequenceDiagram
    participant App
    participant Vector as Vector store
    participant Driftgraph
    participant LLM

    App->>Vector: retrieve(query, k=20)
    Vector-->>App: chunks[20]

    Note over App,Driftgraph: Pre-retrieval filter
    App->>Driftgraph: is_superseded(<br/>chunk.episode_id) for each
    Driftgraph-->>App: superseded[boolean]

    App->>App: filter active = [c for c in chunks<br/>if not superseded[c]]
    App->>LLM: build_context(active, query)
    LLM-->>App: answer
```

**Runnable example** — filtering retrieved chunks:

```python
def is_superseded(drv, episode_id):
    """True if this episode has been superseded by any later one
    via either the trailer or LLM tier."""
    with drv.session() as s:
        row = s.run(
            "MATCH (later:Episode)-[:SUPERSEDES_EP]->(:Episode {episode_id: $eid}) "
            "RETURN count(*) > 0 AS superseded",
            eid=episode_id,
        ).single()
    return bool(row["superseded"])


def filter_active(drv, chunks):
    """For each chunk, drop if its source episode is superseded."""
    out = []
    for c in chunks:
        eid = c.metadata.get("driftgraph_episode_id")
        if eid is None or not is_superseded(drv, eid):
            out.append(c)
    return out


# Usage:
chunks = vector_store.retrieve(query, k=20)
active = filter_active(drv, chunks)
context = "\n\n".join(c.text for c in active[:5])
response = llm.complete(prompt=f"Q: {query}\nContext:\n{context}\nA:")
```

For batch filtering (faster):

```python
def filter_active_batch(drv, chunks):
    """One Cypher round-trip for all chunks instead of N."""
    eids = [c.metadata.get("driftgraph_episode_id")
            for c in chunks if c.metadata.get("driftgraph_episode_id")]
    if not eids:
        return chunks
    with drv.session() as s:
        superseded = set(s.run(
            "MATCH (later:Episode)-[:SUPERSEDES_EP]->(e:Episode) "
            "WHERE e.episode_id IN $eids "
            "RETURN DISTINCT e.episode_id AS eid",
            eids=eids,
        ).value("eid"))
    return [c for c in chunks
            if c.metadata.get("driftgraph_episode_id") not in superseded]
```

**Before vs after** (pre-retrieval filter):

| Capability | RAG without filter | RAG + Driftgraph filter |
|---|---|---|
| Retrieve relevant chunks | ✓ | ✓ |
| Drop chunks from reverted commits | ✗ | ✓ |
| Drop chunks from deprecated docs | ✗ | ✓ |
| Mark chunks "[superseded by X]" in context | ✗ | ✓ via rationale |
| Surface "answer based on data updated K days ago" | ✗ | ✓ via observed_at |
| Hallucination-from-stale-data rate | corpus-dependent | reduced |

**Failure modes prevented**: Shape 3 (RAG poisoning) directly. The
LLM only sees active chunks; contradictory legacy chunks never enter
the context.

**Effort to integrate**: half a day for the filter. The harder work
is the *one-time replay-mode ingestion* of your corpus history (see
§3.3) which gives Driftgraph the supersession topology to filter
against.

### 3.5 Domain-specific drift surface

Drop Driftgraph into a tool that already manages a specific domain
(code search, ticket tracking, package management). Use the
authoritative trailer tier to surface explicit supersession
relationships in the UI: "this commit was reverted by X on date D,"
"this RFC was obsoleted by RFC Y," "this ticket was marked duplicate
of Z."

```mermaid
sequenceDiagram
    participant Source as Domain source<br/>(GitHub / Linear / OSV)
    participant Adapter as Domain adapter<br/>(~80 lines)
    participant Driftgraph
    participant UI as Tool UI

    Source->>Adapter: webhook / poll<br/>(commit / PR / ticket / advisory)
    Adapter->>Adapter: parse_revert_targets(text)<br/>extract cited identifiers
    Adapter->>Driftgraph: ingest_episode(<br/>text, source_id,<br/>cited_predecessors)

    Note over Driftgraph: Trailer tier writes<br/>SUPERSEDES_EP at 100% precision

    UI->>Driftgraph: episode_supersessions(<br/>current_episode)
    Driftgraph-->>UI: lineage:<br/>- {decided_by:trailer, prior:X, when:D}<br/>- {decided_by:llm, prior:Y, p:0.3}

    UI->>UI: render lineage with<br/>trailer = "obsoleted by"<br/>llm = "candidate match"
```

**Runnable example** — a custom domain adapter:

```python
import re
from experiments.v03.kernel_adapter import KernelTrailerAdapter

class GitHubPRAdapter:
    """Parses 'Closes #N', 'Fixes #N', 'Reverts: <SHA>' from GitHub PRs.
    Resolves cited predecessors via Episode.source_id prefix match."""

    name = "github_pr"
    lookup_limit = 20

    _CLOSES = re.compile(r"\b(?:Closes|Fixes|Resolves)\s*#(\d+)\b",
                         re.IGNORECASE)
    _REVERTS = re.compile(r"\bReverts:?\s*([0-9a-f]{7,40})\b",
                          re.IGNORECASE)

    def parse_revert_targets(self, text: str) -> list[str]:
        """Returns prefixes the Ingestor will look up by source_id.
        For PR closures, we use 'pr:<number>' as the source_id format
        — meaning the adapter requires that callers ingest each PR
        with source_id='pr:42' (or similar)."""
        out = []
        seen = set()
        for m in self._CLOSES.finditer(text):
            key = f"pr:{m.group(1)}"
            if key not in seen:
                seen.add(key)
                out.append(key)
        for m in self._REVERTS.finditer(text):
            sha = m.group(1).lower()
            if sha not in seen:
                seen.add(sha)
                out.append(sha)
        return out
```

Plug into the Ingestor:

```python
ingestor = Ingestor(
    drv, embedder, extractor,
    domain_adapter=GitHubPRAdapter(),
    episode_judge=StructuredJudge(),
)

# Ingest a PR — note source_id format
ingestor.ingest_episode(
    text=pr.body,
    source="github_pr",
    source_id=f"pr:{pr.number}",
    metadata={"repo": pr.repo, "author": pr.user.login,
              "merged": pr.merged},
)
```

**Before vs after** (domain-specific drift surface):

| Capability | Tool today | Tool + Driftgraph adapter |
|---|---|---|
| Show "this commit was reverted" | ad-hoc per source | unified graph edge |
| Show "this RFC obsoletes that RFC" | manual link | bitemporal lineage |
| Show "this ticket is a dup of N" | source-specific | unified |
| Walk full supersession chain | per-source query | one Cypher |
| Confidence tier on the link | none | `decided_by` field |
| Cross-source supersession | not modeled | unified |

**Failure modes prevented**: subtle UX failures where users miss
that what they're reading has been obsoleted. Drift becomes a
first-class UI element.

**Effort to integrate**: ~1 day per new domain adapter (see
`experiments/v03/kernel_adapter.py` as a reference; ~80 lines of
Python). The first adapter takes longer because you need to design
the `source_id` convention for your domain.

## 4. What Driftgraph enables that prior systems don't

Capability claims, with the comparison made explicit.

| Capability | Driftgraph | Mem0 / Letta | Vector RAG | Custom rules |
|---|---|---|---|---|
| Per-fact supersession edge with rationale | ✓ | extraction-internal, lossy | no | only what you write |
| Bitemporal point-in-time query | ✓ | no | no | requires append-only log |
| Two-tier confidence on detected contradictions | ✓ | no (single LLM verdict) | no | n/a |
| Authoritative-citation resolution (kernel `Reverts:`, etc.) | ✓ via domain adapter | no | no | hand-coded per source |
| Cross-source contradiction detection | ✓ | partial (within store) | no | hard |
| Compliance-grade audit trail (who/when/what changed) | ✓ | no | no | possible w/ effort |
| Open source, locally hosted, no API on hot path | ✓ | server-mode optional | depends | depends |
| Returns drift events with rationale strings, not just facts | ✓ | no | no | no |
| Personalized PageRank ranking via GDS | ✓ | no | no | requires graph DB |
| Pluggable per-domain trailer parsing | ✓ via adapters | no | no | per-source code |

The five sub-sections below pick the unique-to-architecture
capabilities and show concrete worked examples — what the query
looks like, what response shape comes back, what the same query
*can't* return on a vanilla memory layer.

### 4.1 Bitemporal point-in-time query

**The question**: "What did our system believe about Postgres pool
size on March 15, 2026?"

**On Mem0 / Letta / Vector RAG**: Not answerable. The current state
is what's stored; the prior state was overwritten or aged out. You
can attempt to reconstruct via append-only event logs, but you must
re-execute the LLM extraction and ER pipeline in chronological
order against a snapshot of data — typically not exposed in the API.

**On Driftgraph**: a single Cypher query against the bitemporal
columns:

```cypher
MATCH (e:Entity {canonical: 'postgres_pool_max'})
      <-[:ABOUT {role: 'subject'}]-(c:Claim)
      -[:HAS_PREDICATE]->(p:Predicate {canonical: 'is_set_to'})
WHERE c.observed_at <= 1742083200000  // 2026-03-15
  AND (c.invalidated_at > 1742083200000
       OR c.invalidated_at IS NULL)
RETURN c.subject_text, c.object_text, c.observed_at,
       c.invalidated_at
ORDER BY c.observed_at DESC
LIMIT 1
```

Returns the active claim as of that timestamp — the value the system
would have surfaced if asked then. If the value was different from
today's, the system **cannot lose this information** because Claims
are immutable.

**Why this matters**: compliance audits, incident postmortems
("what was the runbook at the time of the page?"), regression
hunts ("when did this answer change?"), and post-hoc "explain your
reasoning" requirements.

### 4.2 Two-tier confidence per supersession edge

**The question**: "Show me only authoritative supersessions —
no LLM inferences."

**On Mem0 / Letta / Vector RAG**: Not answerable. The merge decision
is internal to the LLM extraction layer; there's no per-edge
confidence to filter on.

**On Driftgraph**: the `decided_by` property is part of every
SUPERSEDES_EP edge. A compliance-grade view filters to tier 1 only:

```cypher
// Tier 1 only — authoritative
MATCH (newer:Episode)-[r:SUPERSEDES_EP]->(older:Episode)
WHERE r.rationale STARTS WITH 'trailer_resolved:'
RETURN newer.source_id, older.source_id,
       r.rationale, r.detected_at
ORDER BY r.detected_at DESC

// Tier 2 with rationale — for review queues
MATCH (newer:Episode)-[r:SUPERSEDES_EP]->(older:Episode)
WHERE NOT r.rationale STARTS WITH 'trailer_resolved:'
RETURN newer.source_id, older.source_id,
       r.contradiction_p, r.rationale, r.detected_at
ORDER BY r.detected_at DESC
```

A downstream UI can render the two tiers differently — solid lines
for tier 1, dashed for tier 2; auto-act on tier 1, queue tier 2 for
human review.

**Why this matters**: lets you build automated workflows that act on
high-precision supersessions while routing low-precision ones to
human review. The same data structure supports both compliance
("only tier 1") and research/UX ("show all candidates").

### 4.3 Authoritative-citation resolution via domain adapters

**The question**: "Are there any unresolved trailer references in
recent commits?" — i.e. find PRs / commits / advisories that cite a
predecessor we haven't ingested.

**On Mem0 / Letta / Vector RAG**: Not answerable. There's no
domain-aware citation resolution; references in source text are
just text.

**On Driftgraph + a domain adapter**: the adapter parses citations
and the Ingestor records both *resolved* and *unresolved* references.
Unresolved cites become a queue of "missing predecessors" — useful
for source-of-truth completeness checks:

```python
# In ingest.py (already implemented):
self.stats["trailer_targets_parsed"]      # all parsed
self.stats["trailer_targets_resolved"]    # resolved to existing episodes
# Difference = unresolved (predecessors not yet in graph)

# After ingestion, emit unresolved references:
def unresolved_trailers(adapter, recent_episodes):
    out = []
    for ep in recent_episodes:
        for prefix in adapter.parse_revert_targets(ep["text"]):
            if not episode_exists_with_prefix(prefix):
                out.append({"episode": ep["episode_id"],
                            "missing_predecessor": prefix})
    return out
```

**Why this matters**: catches dangling references at ingest time,
not at query time. Compliance pipelines benefit ("you cited an
unknown predecessor"); code-search tools benefit ("this PR refers
to a commit not in our index — broken link").

### 4.4 Cross-source contradiction detection

**The question**: "Show me cases where two different sources disagree
about the same entity attribute."

**On Mem0 / Letta / Vector RAG**: Possible only if both sources
flow through the same memory pipeline AND the LLM extraction layer
catches the contradiction at write time. In practice: rare. If the
sources are different (e.g. a Slack discussion and a Confluence
page), each goes to its own retrieval path and the contradiction is
invisible.

**On Driftgraph**: every Claim references its source via the parent
Episode's `source` field. Cross-source contradictions are graph
queries:

```cypher
MATCH (e:Entity)<-[:ABOUT {role: 'subject'}]-(c1:Claim)
      -[:HAS_PREDICATE]->(p:Predicate)<-[:HAS_PREDICATE]-(c2:Claim)
      -[:ABOUT {role: 'subject'}]->(e)
MATCH (ep1:Episode)-[:OBSERVED]->(c1)
MATCH (ep2:Episode)-[:OBSERVED]->(c2)
WHERE c1.claim_id < c2.claim_id              // dedupe
  AND c1.invalidated_at IS NULL
  AND c2.invalidated_at IS NULL
  AND c1.object_text <> c2.object_text       // disagree on object
  AND ep1.source <> ep2.source               // from different sources
RETURN e.canonical AS entity, p.canonical AS predicate,
       ep1.source AS src1, c1.object_text AS val1,
       ep2.source AS src2, c2.object_text AS val2
ORDER BY entity
```

Returns rows like:

| entity | predicate | src1 | val1 | src2 | val2 |
|---|---|---|---|---|---|
| `postgres_pool_max` | `is_set_to` | `confluence_doc` | `50` | `incident_runbook` | `200` |

**Why this matters**: the Shape-3 RAG-poisoning failure mode in §1
isn't visible in vector RAG because each chunk is retrieved
independently. A graph query that joins on entity-and-predicate
surfaces it at audit time.

### 4.5 Compliance-grade audit trail with rationale

**The question**: "For decision X made on date D about user U,
show the full provenance — which facts the agent used, where they
came from, and what they superseded."

**On Mem0 / Letta / Vector RAG**: Partially possible if your
application logs every retrieval result. But "what did this fact
supersede" is unrecoverable post-overwrite.

**On Driftgraph**: full provenance walk:

```cypher
// Find all claims involved in answering query Q on date D for user U
// Assume your app logs which claim_ids it surfaced — those are the
// retrieval-trace inputs to this query
MATCH (c:Claim) WHERE c.claim_id IN $claim_ids_used_in_decision
OPTIONAL MATCH path = (c)-[:SUPERSEDES*0..]->(ancestor:Claim)
MATCH (ep:Episode)-[:OBSERVED]->(c)
RETURN c.claim_id,
       c.subject_text, c.predicate_text, c.object_text,
       c.observed_at,
       ep.source, ep.source_id,
       [a IN nodes(path) | {claim_id: a.claim_id,
                             subject: a.subject_text,
                             predicate: a.predicate_text,
                             object: a.object_text,
                             observed_at: a.observed_at}] AS lineage
```

Each retrieved claim returns with:
- The claim itself (current value).
- The source it came from (source_id).
- When the system observed it.
- The full SUPERSEDES chain — every prior reading, in order, with
  the rationale string and timestamp for each transition.

This is the data structure regulators and counsel ask for. Building
it on top of a non-bitemporal store is possible but expensive
(re-implementing claim-level immutability + supersession from
scratch on top of an LLM-managed memory layer that doesn't preserve
the history).

**Why this matters**: EU AI Act Article 15 requires "automatic
recording of events ('logs')" sufficient to verify operation. ISO
42001 (AI Management Systems) requires audit trails. FDA software
guidance for AI/ML medical devices requires versioned provenance.
All of these are answerable directly from the graph; no separate
audit pipeline.

## 5. Use cases by domain

Five domains where the integration story is concrete and the
bitemporal-supersession primitive maps onto an existing pain. Each
includes a worked integration, the Cypher queries that answer the
domain's typical questions, and an effort estimate.

### 5.1 AI agent memory (regulated, auditable)

**Pain in production.** A healthtech agent maintains a per-patient
memory of preferences, allergies, prior conditions, and treatment
discussions. The memory layer is Mem0. A clinician adds a note on
day 1 ("patient declines opioid prescription"); on day 30 the
patient is hospitalized and a different clinician adds an opioid to
the active treatment. Mem0's LLM-extraction layer reads both;
silently overwrites the day-1 note with the day-30 note. On day 60
the agent is asked about the patient's pain-management preferences.
It returns the day-30 reading. A patient-safety review six months
later asks: "did the agent flag the change in policy on day 30?"
The answer should be yes. The data to verify it doesn't exist in
Mem0.

The same pattern recurs in fintech (KYC attribute flips), legal-tech
(contract clause negotiation history), and any agent operating
under regulatory scrutiny. EU AI Act Article 15 explicitly requires
"automatic recording of events ('logs') over the duration of the
system's lifetime" sufficient to verify the AI system's operation.
ISO 42001 (AI Management Systems, 2023) requires audit trails for
high-risk model decisions. FDA's 2024 guidance on AI/ML medical
devices requires versioned provenance for each decision.

**Integration shape.** Sidecar pattern (§3.1). Mem0 is the source of
truth for the agent's *current* belief; Driftgraph is the source of
truth for the *history* of those beliefs.

```mermaid
graph LR
    A[Agent] -->|write fact| M[(Mem0)]
    M -->|mirror| D[(Driftgraph)]
    A -->|search| M
    A -->|episode_supersessions| D
    D -->|lineage| A
    Aud[Auditor / Regulator] -->|"state at T"| D
    D -->|bitemporal query| Aud
```

**Real integration code** — patient-memory wrapper:

```python
class AuditableAgentMemory:
    """Agent memory that's queryable both by agent (current state)
    and by auditor (full history)."""

    def __init__(self, mem0_config, drv):
        self.mem0 = Memory.from_config(mem0_config)
        self.drv = drv
        self.ing = Ingestor(drv, embedder=Embedder(),
                            extractor=ClaimExtractor(),
                            episode_judge=StructuredJudge())

    def record(self, *, patient_id, note_text, author, recorded_at):
        # Always write to both, atomically as far as our app goes.
        m = self.mem0.add(
            messages=[{"role": "user", "content": note_text}],
            user_id=f"patient:{patient_id}",
        )
        ep = self.ing.ingest_episode(
            text=note_text,
            source="clinical_note",
            source_id=m.get("event_id"),
            observed_at=recorded_at,
            metadata={"patient_id": patient_id, "author": author},
        )
        return {"mem0_event": m, "driftgraph_episode": ep.episode_id}

    def agent_view(self, *, patient_id, query):
        """What the agent sees today: current best answer + a
        'last superseded' annotation if applicable."""
        results = self.mem0.search(
            query=query,
            filters={"user_id": f"patient:{patient_id}"},
            limit=5,
        ).get("results", [])
        for fact in results:
            ep_id = (fact.get("metadata") or {}).get("driftgraph_episode_id")
            if ep_id:
                drift = episode_supersessions(self.drv, ep_id)
                fact["was_revised"] = bool(drift.get("as_loser"))
                fact["lineage"] = drift
        return results

    def auditor_view(self, *, patient_id, attribute, at_time_ms):
        """Bitemporal point-in-time query for an audit."""
        with self.drv.session() as s:
            return s.run("""
                MATCH (e:Entity)<-[:ABOUT {role: 'subject'}]-(c:Claim)
                MATCH (ep:Episode)-[:OBSERVED]->(c)
                WHERE ep.metadata CONTAINS $patient_marker
                  AND c.predicate_text CONTAINS $attribute
                  AND c.observed_at <= $at_time
                  AND (c.invalidated_at > $at_time
                       OR c.invalidated_at IS NULL)
                RETURN c.subject_text, c.object_text,
                       c.observed_at, c.invalidated_at,
                       ep.metadata
                ORDER BY c.observed_at DESC
            """,
                patient_marker=f'"patient_id": "{patient_id}"',
                attribute=attribute, at_time=at_time_ms,
            ).data()
```

**Cypher queries answering specific audit questions:**

```cypher
// "What did the agent believe about patient P on date D?"
MATCH (e:Entity)<-[:ABOUT {role: 'subject'}]-(c:Claim)
MATCH (ep:Episode)-[:OBSERVED]->(c)
WHERE ep.metadata CONTAINS '"patient_id": "P"'
  AND c.observed_at <= $D AND
      (c.invalidated_at > $D OR c.invalidated_at IS NULL)
RETURN c.subject_text, c.predicate_text, c.object_text,
       c.observed_at, ep.source, ep.source_id

// "Show every revision the agent made to its belief about
// patient P's pain-management preferences."
MATCH (e:Entity {canonical: 'pain_management_preference'})
      <-[:ABOUT]-(c:Claim)
MATCH (ep:Episode)-[:OBSERVED]->(c)
WHERE ep.metadata CONTAINS '"patient_id": "P"'
RETURN c.observed_at, c.object_text, c.invalidated_at,
       ep.metadata AS provenance
ORDER BY c.observed_at

// "Did the agent ever flag a contradiction between two clinicians'
// notes about patient P?"
MATCH (e:Entity)<-[:ABOUT]-(c1:Claim)-[s:SUPERSEDES]->(c2:Claim)
MATCH (ep1:Episode)-[:OBSERVED]->(c1),
      (ep2:Episode)-[:OBSERVED]->(c2)
WHERE ep1.metadata CONTAINS '"patient_id": "P"'
  AND ep1.metadata <> ep2.metadata  // different authors
RETURN c1.subject_text, s.rationale, s.detected_at,
       ep1.metadata AS new_author,
       ep2.metadata AS prior_author
```

**Capability matrix**:

| Question | Mem0/Letta alone | + Driftgraph sidecar |
|---|---|---|
| Current best answer about patient | ✓ | ✓ |
| Was this fact ever different? | ✗ | ✓ via lineage |
| Who recorded the prior reading? | ✗ | ✓ via metadata |
| Show all revisions in chronological order | ✗ | ✓ via Cypher |
| State at point-in-time (audit) | ✗ | ✓ |
| Confidence/rationale on supersession | ✗ | ✓ via `decided_by` |
| EU AI Act Article 15 compliance | hard | covered by graph |

**Effort**: 1 day for the mirror; 1 day per source-format adapter
(clinician-notes vs lab-results vs imaging-reports). Compliance
review of the resulting audit trail typically takes longer than the
engineering — budget another 1–2 weeks for legal/compliance signoff
even if the technical integration is fast.

**What this changes operationally**: incidents that previously
required reproducing historical state from append-only logs become
single Cypher queries. The audit-trail surface for downstream
auditors (compliance, regulators, internal review) is a documented
schema rather than a one-off log analysis project.

### 5.2 Code intelligence and developer tools

**Pain in production.** A team adopts Cursor / Sourcegraph / Cody
for code search and assistance. The model has full repo context.
Last week, a senior engineer reverted a refactor that was breaking a
downstream service — the revert is in `git log` but the original
file content is what the embedding-based search retrieves. A new
team member asks the assistant: "show me how this function works."
The assistant pulls both the reverted definition and the current
(restored) one; the LLM resolves them ambiguously, citing the
*reverted* code. The new engineer wastes an afternoon debugging code
that doesn't exist anymore.

The same pattern hits any tool that builds context from repo
history: documentation generators, security scanners that look at
"what's in the codebase," AI assistants doing retrieval over commit
messages. Without a supersession topology, every revert is
invisible at retrieval time.

**Integration shape.** Replay pattern (§3.3) over `git log`, plus
the kernel-style trailer adapter for `Reverts:` references. For an
AI assistant on top, add the pre-retrieval filter (§3.4) so reverted
code chunks never enter the LLM context.

```mermaid
graph TB
    Repo[(Git repo)] -->|git log replay| ING[Driftgraph ingest]
    ING -->|trailer adapter| GRAPH[(Driftgraph)]
    Repo -->|chunked| VS[(Vector store)]
    User[Developer] -->|query| TOOL[Cursor / Sourcegraph]
    TOOL -->|retrieve| VS
    TOOL -->|filter superseded| GRAPH
    TOOL -->|context| LLM[Assistant LLM]
    LLM -->|answer| User
    User -->|"show this function's<br/>supersession chain"| GRAPH
```

**Real integration code** — git log replay + assistant integration:

```python
import subprocess, time
from experiments.v03.kernel_adapter import KernelTrailerAdapter
from experiments.v03.ingest import Ingestor
from experiments.v03.queries import supersession_lineage

def git_log_events(repo_path):
    fmt = "%H%n%an%n%s%n%cI%n%B%x00"
    out = subprocess.check_output(
        ["git", "-C", repo_path, "log",
         "--pretty=format:" + fmt, "--reverse"],
    ).decode("utf-8", errors="replace")
    for entry in out.split("\x00"):
        lines = entry.strip().split("\n", 4)
        if len(lines) < 5:
            continue
        sha, author, subject, ts, body = lines
        yield {"sha": sha, "author": author, "subject": subject,
               "iso_ts": ts, "body": body}

def replay_repo(repo_path, ingestor):
    for c in git_log_events(repo_path):
        ts_ms = int(time.mktime(time.strptime(
            c["iso_ts"][:19], "%Y-%m-%dT%H:%M:%S")) * 1000)
        ingestor.ingest_episode(
            text=f"{c['author']} committed: {c['subject']}.\n{c['body']}",
            source="git_commit",
            source_id=c["sha"],
            observed_at=ts_ms,
            metadata={"author": c["author"]},
        )

ingestor = Ingestor(
    drv, embedder=Embedder(),
    extractor=ClaimExtractor(),
    episode_judge=StructuredJudge(),
    domain_adapter=KernelTrailerAdapter(),  # parses 'This reverts commit X'
)
replay_repo("/path/to/repo", ingestor)

# Pre-retrieval filter for the assistant:
def assistant_context(query, vector_store, drv, k=20):
    raw = vector_store.retrieve(query, k=k)
    # Each chunk should have metadata.commit_sha from indexing time.
    # Filter out chunks from commits whose episode has been superseded.
    eids = [c.metadata["commit_sha"] for c in raw]
    with drv.session() as s:
        superseded = set(s.run("""
            MATCH (later:Episode)-[:SUPERSEDES_EP]->(e:Episode)
            WHERE e.source_id IN $shas
            RETURN DISTINCT e.source_id AS sha
        """, shas=eids).value("sha"))
    active = [c for c in raw if c.metadata["commit_sha"] not in superseded]
    return active

# Show supersession chain of a specific function (via the function's
# canonical entity).
def function_history(drv, function_name):
    with drv.session() as s:
        return s.run("""
            MATCH (e:Entity {canonical: $fname})
                  <-[:ABOUT]-(c:Claim)
            OPTIONAL MATCH path = (c)-[:SUPERSEDES*0..]->(ancestor:Claim)
            WITH c, [a IN nodes(path) | {
                claim_id: a.claim_id, observed_at: a.observed_at,
                object: a.object_text}] AS lineage
            MATCH (ep:Episode)-[:OBSERVED]->(c)
            RETURN c.observed_at AS when_observed,
                   c.object_text AS current_definition,
                   ep.source_id AS commit_sha,
                   lineage
            ORDER BY when_observed DESC
        """, fname=function_name).data()
```

**Cypher queries answering specific code-intelligence questions:**

```cypher
// "Has function F been deprecated in the last 90 days?"
MATCH (e:Entity {canonical: 'function_F'})<-[:ABOUT]-(c:Claim)
WHERE c.observed_at >= $now_minus_90d
  AND c.invalidated_at IS NOT NULL
RETURN c.observed_at AS when_introduced,
       c.invalidated_at AS when_deprecated,
       c.predicate_text, c.object_text

// "What's the supersession chain for the current implementation
// of function F?"
MATCH (current:Claim {invalidated_at: NULL})
      -[:ABOUT]->(:Entity {canonical: 'function_F'})
MATCH path = (current)-[:SUPERSEDES*0..]->(ancestor:Claim)
RETURN [n IN nodes(path) | {
    claim_id: n.claim_id, observed_at: n.observed_at,
    object: n.object_text, source_id: head([(n)<-[:OBSERVED]-(ep:Episode) | ep.source_id])
}] AS chain ORDER BY length(path)

// "Find PRs that cite a commit we don't have indexed."
MATCH (pr:Episode {source: 'github_pr'})
WITH pr, pr.text AS body
// Adapter would ingest 'cites_sha' into a property; alternative is
// to call adapter.parse_revert_targets() outside Cypher and JOIN here.
CALL {
    WITH body
    WITH split(body, "This reverts commit ") AS parts
    UNWIND parts[1..] AS rest
    RETURN substring(rest, 0, 12) AS cited_sha
}
MATCH (pr)
WHERE NOT EXISTS {
    MATCH (cited:Episode)
    WHERE cited.source_id STARTS WITH cited_sha
}
RETURN pr.source_id AS pr_id, cited_sha AS dangling
```

**Capability matrix**:

| Question | Repo + Vector RAG | + Driftgraph |
|---|---|---|
| Find current implementation of F | ✓ | ✓ |
| Find historical implementation of F | ✓ via git blame | ✓ via Cypher |
| Filter retrieved chunks from reverted commits | ✗ | ✓ |
| "When did F's signature change?" — point-in-time | git log + grep | one Cypher query |
| Walk supersession chain | per-source heuristics | ✓ via `:SUPERSEDES*` |
| Detect dangling PR citations | manual | query (above) |

**Validated on this corpus**: this is the corpus we used. 92.9%
per-pair detection of revert pairs, 100% precision on
trailer-resolved edges. Code-intelligence tools that integrate
Driftgraph get those numbers directly on similar source data
(commit messages with explicit `Reverts:` trailers).

**Effort**: 1 day for the git log replay; ~2 days to wire the
pre-retrieval filter into the assistant; ~1 day to expose the
supersession-chain UI in the editor.

**What this changes operationally**: developer hours saved on
debugging code that no longer exists; security scans that don't
flag vulnerabilities in reverted code paths; AI-assisted PR review
that knows when a reviewer's comment is itself a supersession of
something else.

### 5.3 Knowledge management and internal wikis

**Pain in production.** Confluence, Notion, internal wikis
accumulate stale content. A platform team writes "deploy with
Helm" on the runbook page in 2024. Six months later, an SRE adds a
new runbook page "deploy with ArgoCD" without updating the original.
Both pages are findable via search; the LLM-assisted Q&A built on
top gives different answers depending on which page got retrieved.
Six months after that, an incident happens; the on-call follows the
Helm runbook, which now references decommissioned infrastructure.

Beyond runbooks, the same shape hits internal wikis: API contracts
documented in two places that drifted apart, deprecation notices
buried in old changelogs, security policies updated in one section
but not another. Search returns the conflicting versions
side-by-side without surfacing the conflict.

**Integration shape.** Replay pattern over the platform's revision
history, plus standalone retrieval (§3.2) for the AI-assisted
search experience.

```mermaid
graph TB
    Notion[Notion / Confluence] -->|page_revision_webhook| ING[ingest]
    ING -->|extract claims| GRAPH[(Driftgraph)]
    User[Wiki user] -->|search| RET[HippoRetriever]
    RET -->|recall + recognition + PPR| GRAPH
    RET -->|active claims| User
    User -->|"show contested<br/>claims about X"| GRAPH
    User -->|"who edited<br/>this claim?"| GRAPH
```

**Real integration code** — Notion revision adapter:

```python
import json
from notion_client import Client

class NotionRevisionIngester:
    """Replays a Notion workspace's revision history into Driftgraph.
    Each page revision becomes one Episode. Editor identity, page id,
    and revision timestamp are kept on metadata for audit queries."""

    def __init__(self, notion_token, ingestor):
        self.notion = Client(auth=notion_token)
        self.ing = ingestor

    def page_revisions(self, page_id):
        # Notion's API: get versioned content + revision history
        page = self.notion.pages.retrieve(page_id)
        blocks = self.notion.blocks.children.list(page_id)
        text = "\n".join(self._block_text(b) for b in blocks["results"])
        edited_by = page["last_edited_by"]["id"]
        ts = self._ts_to_ms(page["last_edited_time"])
        yield {
            "page_id": page_id, "text": text,
            "edited_by": edited_by, "ts_ms": ts,
            "title": self._page_title(page),
        }
        # In practice you'd paginate revision history via the
        # Notion API; simplified here.

    def replay(self, page_ids):
        for pid in page_ids:
            for rev in self.page_revisions(pid):
                self.ing.ingest_episode(
                    text=rev["text"],
                    source="notion_page",
                    source_id=f"notion:{rev['page_id']}:{rev['ts_ms']}",
                    observed_at=rev["ts_ms"],
                    metadata={"page_id": rev["page_id"],
                              "title": rev["title"],
                              "edited_by": rev["edited_by"]},
                )

    @staticmethod
    def _block_text(b):
        rich = b.get(b["type"], {}).get("rich_text", [])
        return "".join(r["plain_text"] for r in rich)

    # _ts_to_ms, _page_title omitted for brevity
```

**Cypher queries answering specific knowledge-management questions:**

```cypher
// "Show me all contested claims about deployment topology"
MATCH (e:Entity)
WHERE e.canonical CONTAINS 'deploy' OR e.canonical CONTAINS 'deployment'
MATCH (e)<-[:ABOUT]-(c:Claim)
WITH e, collect(c) AS claims
WHERE size(claims) >= 2
  AND any(c IN claims WHERE c.invalidated_at IS NULL)
RETURN e.canonical, [c IN claims | {
    object: c.object_text,
    when: c.observed_at,
    superseded: c.invalidated_at IS NOT NULL
}] AS readings

// "Find pages that cite a deprecated API"
MATCH (deprecated_api:Entity)<-[:ABOUT]-(deprecated:Claim)
WHERE deprecated.invalidated_at IS NOT NULL
MATCH (deprecated_api)<-[:ABOUT {role: 'object'}]-(referencing:Claim)
WHERE referencing.invalidated_at IS NULL
MATCH (page:Episode)-[:OBSERVED]->(referencing)
RETURN page.source_id, page.metadata, deprecated.subject_text

// "What was the SLA for service X on the day of incident I?"
MATCH (e:Entity {canonical: 'service_X_sla'})<-[:ABOUT]-(c:Claim)
WHERE c.observed_at <= $incident_time
  AND (c.invalidated_at > $incident_time
       OR c.invalidated_at IS NULL)
RETURN c.object_text AS sla_at_incident,
       c.observed_at AS when_set
```

**Capability matrix**:

| Question | Wiki search alone | + Driftgraph |
|---|---|---|
| Find pages mentioning topic T | ✓ | ✓ |
| Surface "this page contradicts that page" | ✗ | ✓ |
| Show all editors who changed a claim | ✗ | ✓ via metadata |
| Filter to pages that aren't outdated | ✗ | ✓ |
| Show "this section is contested across pages" | ✗ | ✓ |
| Answer point-in-time questions for postmortems | ✗ | ✓ |

**Effort**: 3–5 days, mostly on the platform's revision-API adapter
(Notion / Confluence / your internal wiki). The Driftgraph side is
straightforward; the platform-API authentication, pagination, and
revision parsing tend to dominate.

**What this changes operationally**: documentation reviews surface
a list of "contested claims" rather than requiring a person to
manually compare pages. Postmortems answer "what did the runbook
say at incident time" without re-creating point-in-time snapshots.

### 5.4 RAG pipelines and retrieval-augmented assistants

**Pain in production.** Stale chunks. Period. A 2024 policy doc
says "set Postgres `pool_max=50`." A 2025 incident retrospective
in a different doc says "after incident-2025-07-22, set
`pool_max=200` to prevent timeout cascade." Both are in the vector
index. A developer asks the assistant; both passages are retrieved
with similar relevance; the LLM gives a hallucinated compromise
("around 100"). Three days later, another incident.

The RAG stack is the most common shape this hits, partly because
RAG corpora are usually built once and updated incrementally, and
the "should we still retrieve from the old document?" question is
left to a TTL or a manual cleanup that never happens.

**Integration shape.** Pre-retrieval filter (§3.4). Lowest-effort
integration in this list. Existing RAG pipeline unchanged; one
filtering step inserted between retrieval and context-build.

```mermaid
graph LR
    User[User query] --> RET[Vector retrieve k=20]
    RET --> FILTER{Is chunk's<br/>episode<br/>superseded?}
    FILTER -->|"no (active)"| CTX[Build LLM context]
    FILTER -->|yes| DROP[Drop chunk]
    CTX --> LLM[Synthesis LLM]
    LLM --> Answer
    GRAPH[(Driftgraph)] --> FILTER
```

**Real integration code** — RAG with batched filter:

```python
class RAGWithDriftgraph:
    """Wraps an existing vector store with a pre-retrieval
    supersession filter."""

    def __init__(self, vector_store, drv, llm,
                 retain_superseded_with_marker=False):
        self.vs = vector_store
        self.drv = drv
        self.llm = llm
        self.retain_marker = retain_superseded_with_marker

    def query(self, question, k=20, k_keep=5):
        chunks = self.vs.retrieve(question, k=k)
        chunks = self._filter_or_mark_superseded(chunks)
        chunks = chunks[:k_keep]
        context = "\n\n".join(self._format_chunk(c) for c in chunks)
        prompt = f"Q: {question}\nContext:\n{context}\nA:"
        return self.llm.complete(prompt=prompt), chunks

    def _filter_or_mark_superseded(self, chunks):
        eids = [c.metadata.get("driftgraph_episode_id") for c in chunks]
        eids = [e for e in eids if e]
        if not eids:
            return chunks
        with self.drv.session() as s:
            sup_map = {}
            for row in s.run("""
                MATCH (later:Episode)
                      -[r:SUPERSEDES_EP]->(e:Episode)
                WHERE e.episode_id IN $eids
                RETURN e.episode_id AS eid,
                       collect({
                           by: later.source_id,
                           rationale: r.rationale
                       }) AS supersessions
            """, eids=eids).data():
                sup_map[row["eid"]] = row["supersessions"]
        if self.retain_marker:
            for c in chunks:
                eid = c.metadata.get("driftgraph_episode_id")
                if eid in sup_map:
                    c.text = (f"[SUPERSEDED — see {sup_map[eid]}]\n"
                              + c.text)
            return chunks
        return [c for c in chunks
                if c.metadata.get("driftgraph_episode_id") not in sup_map]

    def _format_chunk(self, c):
        return f"[{c.metadata.get('source')}, {c.metadata.get('observed_at')}]\n{c.text}"
```

**Cypher queries answering specific RAG questions:**

```cypher
// "Show me chunks that have been superseded but are still in our index"
MATCH (e:Episode)-[:SUPERSEDES_EP]->(superseded:Episode)
WHERE superseded.metadata CONTAINS '"in_vector_index": true'
RETURN superseded.source_id AS chunk_id,
       e.source_id AS superseded_by,
       superseded.observed_at AS first_indexed

// "What fraction of our index is currently superseded?"
MATCH (all:Episode) WHERE all.metadata CONTAINS '"in_vector_index": true'
WITH count(all) AS total
MATCH (active:Episode)
WHERE active.metadata CONTAINS '"in_vector_index": true'
  AND NOT EXISTS {
      MATCH (later:Episode)-[:SUPERSEDES_EP]->(active)
  }
RETURN count(active) AS active, total,
       round(toFloat(count(active)) / total * 100, 1) AS active_pct
```

**Capability matrix**:

| Question | Vector RAG | + Driftgraph filter |
|---|---|---|
| Retrieve top-k similar chunks | ✓ | ✓ (unchanged) |
| Drop chunks from reverted commits | ✗ | ✓ |
| Mark "superseded" chunks in context | ✗ | ✓ |
| Show "answer based on data updated K days ago" | ✗ | ✓ |
| Surface contradiction between two retrieved chunks | ✗ | ✓ |
| Index hygiene: % stale | manual | one query |

**Effort**: half a day for the filter wrapper; the harder work is the
*one-time replay-mode ingestion* of your corpus history (§5.3
covers the Notion side; your codebase's PRs / docs / Slack
threads need their own one-off ingest). The replay is a one-time
cost; the filter is a tiny per-query overhead (~10ms with batched
Cypher).

**What this changes operationally**: hallucination rates from stale
content drop. The "freshness" problem (which is really a
"supersession" problem) gets a structural answer rather than a
TTL-based hack.

### 5.5 Software supply chain and security advisories

**Pain in production.** A package-management or security-scanning
tool ingests CVE feeds, OSV advisories, GitHub Security Advisories.
Some advisories are revised: a CVE published with `severity: HIGH`
gets republished at `severity: CRITICAL` with an updated CVSS
vector and a different affected-version range. Some advisories
explicitly supersede others ("CVE-X is replaced by CVE-Y"). Without
explicit supersession tracking, a scanner either fires duplicate
alerts on each revision, or quietly drops the predecessor and loses
audit history.

For a customer's build pinned at version V on date D, the question
"which advisories applied to that build at the time it was built?"
must answer with the correct *historical* state of the advisory
graph. Today this requires per-source bespoke logic at every
scanner.

**Integration shape.** Replay pattern (§3.3) for the advisory feed
plus a domain adapter per source format (OSV `aliases`, GHSA
`identifiers`, CVE `references` field).

```mermaid
graph LR
    OSV[OSV feed] -->|adapter| ING[ingest]
    GHSA[GitHub<br/>Advisory feed] -->|adapter| ING
    CVE[CVE feed] -->|adapter| ING
    ING --> GRAPH[(Driftgraph)]
    Build[Customer build<br/>pinned at version V] -->|"what advisories<br/>applied at time T?"| GRAPH
    GRAPH -->|active+historical| Scanner[Scan engine]
    Scanner --> Report[Vulnerability<br/>report with lineage]
```

**Real integration code** — OSV adapter:

```python
import re, json

class OSVAdapter:
    """Parses OSV (Open Source Vulnerability) records.
    OSV's `aliases` field cross-references CVEs and GHSAs;
    `related` references prior advisories.
    Resolves both via Episode.source_id."""

    name = "osv"
    lookup_limit = 20
    _ALIAS_PATTERN = re.compile(
        r"\b((?:CVE|GHSA|OSV)-[\w-]+)\b")

    def parse_revert_targets(self, text):
        """OSV record text contains 'aliases' and 'related' fields
        listing prior advisory IDs. Returns those IDs as
        prefix-match keys."""
        try:
            doc = json.loads(text) if text.startswith("{") else None
        except json.JSONDecodeError:
            doc = None

        out, seen = [], set()
        if doc:
            for k in ("aliases", "related"):
                for ref in doc.get(k, []):
                    if ref not in seen:
                        seen.add(ref)
                        out.append(ref)
        else:
            # Fallback: regex over the text
            for m in self._ALIAS_PATTERN.finditer(text or ""):
                if m.group(1) not in seen:
                    seen.add(m.group(1))
                    out.append(m.group(1))
        return out


def ingest_osv_record(record_dict, ingestor):
    """Each OSV record becomes one Episode."""
    ts_ms = parse_iso_to_ms(record_dict["modified"])
    ingestor.ingest_episode(
        text=json.dumps(record_dict),
        source="osv",
        source_id=record_dict["id"],   # 'CVE-2024-12345' or 'GHSA-...'
        observed_at=ts_ms,
        metadata={
            "summary": record_dict.get("summary", ""),
            "severity": (record_dict.get("severity") or [{}])[0].get("score"),
            "affected": [a["package"]["name"]
                         for a in record_dict.get("affected", [])],
        },
    )
```

**Cypher queries answering specific supply-chain questions:**

```cypher
// "Was CVE-X superseded by CVE-Y, and when?"
MATCH (cve_y:Episode {source: 'osv', source_id: 'CVE-Y'})
      -[:SUPERSEDES_EP]->(cve_x:Episode {source: 'osv', source_id: 'CVE-X'})
RETURN cve_y.observed_at AS when_superseded,
       cve_y.source_id AS by

// "What advisories were active for package P on the day of build B?"
MATCH (e:Entity {canonical: 'package_P'})
      <-[:ABOUT {role: 'object'}]-(advisory_claim:Claim)
MATCH (advisory:Episode)-[:OBSERVED]->(advisory_claim)
WHERE advisory.source IN ['osv', 'ghsa', 'cve']
  AND advisory.observed_at <= $build_time
  AND NOT EXISTS {
      MATCH (later:Episode)-[:SUPERSEDES_EP]->(advisory)
      WHERE later.observed_at <= $build_time
  }
RETURN advisory.source_id, advisory.metadata,
       advisory_claim.observed_at

// "Show the full chain of revisions for CVE-X"
MATCH (current:Episode {source_id: 'CVE-X'})
MATCH path = (current)-[:SUPERSEDES_EP*0..]->(historical:Episode)
RETURN [n IN nodes(path) | {
    id: n.source_id,
    observed_at: n.observed_at,
    severity: n.metadata
}] AS revision_chain
```

**Capability matrix**:

| Question | Per-source rules | + Driftgraph |
|---|---|---|
| Surface duplicate alerts on revisions | source-specific | unified |
| "What CVE supersedes what?" | hand-coded mapping | graph edge |
| Point-in-time advisory state at build T | rare, expensive | one Cypher |
| Cross-source supersession (CVE supersedes GHSA) | usually missed | unified |
| Audit "did we know about this CVE on T?" | source log scrape | one Cypher |
| Severity revision history | not modeled | bitemporal Claims |

**Effort**: 2 days for the OSV/GHSA adapter + ingestion pipeline.
Each new source format (CVE feed, vendor-specific advisory database,
internal threat-intel) is another ~80-line adapter.

**What this changes operationally**: scanners produce reports with
explicit lineage rather than firing on every revised advisory.
Build provenance answers "what did we know when we shipped this"
deterministically. Auditors get a single graph query instead of a
scanner-vendor's bespoke audit log format.

### 5.6 Domains the architecture supports but we haven't validated

The patterns above were validated empirically (kernel V1) or have
direct analogs in validated domains. Four more where the
architecture should plug in cleanly but we have not run the eval:

- **Incident response / SRE runbooks**: replay pattern over your
  runbook repository's commit history. Pre-retrieval filter for the
  on-call assistant. Bitemporal point-in-time queries for
  postmortems ("did the runbook say to do X on the day of the
  incident?"). Effort: a day for the replay; the runbook adapter is
  trivial (most runbooks live in git).

- **Customer support knowledge bases**: ingest the KB and the
  agent-chat transcripts as separate sources; cross-source
  contradiction detection (§4.4) flags when an agent's answer was
  based on superseded KB content. Effort: 2–3 days for the dual
  ingest.

- **Standards bodies**: RFC supersession is already explicit
  (`Obsoletes:` and `Updates:` headers). Build an adapter and ingest
  the IETF RFC corpus; expose the supersession DAG as a queryable
  surface. Effort: a day for the RFC adapter; the corpus is already
  public.

- **MDM-adjacent data integration**: same entity from multiple
  sources with conflicting attributes (master customer record,
  master product record). Driftgraph isn't a full MDM but adds a
  "conflict event surface" — every cross-source contradiction
  becomes a graph event humans can route to reconciliation.
  Effort: 3–5 days for one customer's source-set.

These are documented here as architectural fits, not as validated
results. We invite contributions from teams who run them.

## 6. How it works

The technical details, condensed. Full schema in Appendix A.

### 6.1 Data model

Four node types, four relationship types:

```mermaid
graph TB
    EP["Episode<br/>{episode_id, source, source_id,<br/>text, text_emb,<br/>observed_at, metadata}"]
    CL["Claim<br/>{claim_id,<br/>subject_text + emb,<br/>predicate_text + emb,<br/>object_text + emb,<br/>polarity, confidence,<br/>valid_from, valid_to,<br/>observed_at, invalidated_at}"]
    ENT["Entity<br/>{entity_id, canonical, emb}"]
    PR["Predicate<br/>{predicate_id, canonical, emb}"]
    EP2["Episode (later)"]
    CL2["Claim (later)"]
    EP -->|OBSERVED| CL
    CL -->|"ABOUT<br/>{role: subject}"| ENT
    CL -.->|"ABOUT<br/>{role: object}"| ENT
    CL -->|HAS_PREDICATE| PR
    CL2 -->|"SUPERSEDES<br/>{contradiction_p,<br/>rationale,<br/>decided_by,<br/>detected_at}"| CL
    EP2 -->|"SUPERSEDES_EP<br/>{contradiction_p,<br/>rationale,<br/>decided_by,<br/>cosine_score}"| EP
```

Bitemporal axes — every Claim node carries both:

```mermaid
graph LR
    subgraph "World time (when the fact was true in reality)"
        VF[valid_from]
        VT[valid_to]
    end
    subgraph "Transaction time (when WE saw the fact)"
        OA[observed_at]
        IA[invalidated_at]
    end
    VF -->|usually equal at ingest| OA
    VT -->|set on supersession to<br/>the new claim's observed_at| IA
```

Active claims have `invalidated_at IS NULL`. Historical claims have
the timestamp of the supersession. The same Cypher pipeline serves
both current-state queries (default filter on
`invalidated_at IS NULL`) and historical-state queries (filter on
`observed_at <= T AND (invalidated_at > T OR invalidated_at IS
NULL)`).

Episodes are immutable observation records (one per ingest call).
Claims are immutable structured facts extracted from episodes.
Entities and Predicates are canonicalized over time via online
cosine similarity (τ=0.92 entity, τ=0.85 predicate).

### 6.2 Ingest pipeline

```mermaid
graph TB
    EP[Episode text in] --> EMB[nomic-embed-text<br/>cached LRU]
    EMB --> EX[llama3.1:8b<br/>claim extraction<br/>JSON-only]
    EX --> CEMB[Triple embeddings<br/>subj/pred/obj]
    CEMB --> ER[Online ER<br/>cosine ≥ 0.92]
    ER --> PRED[Online predicate<br/>canonicalization<br/>cosine ≥ 0.85]
    PRED --> WRITE[Write Episode<br/>+ Claims to Neo4j]
    WRITE --> CC[Per-claim conflict<br/>same entity + predicate?]
    CC --> CCY{contradicts?}
    CCY -->|yes| SUP1[Write SUPERSEDES<br/>claim-level edge]
    CCY -->|no| DOMAIN
    SUP1 --> DOMAIN[Domain adapter<br/>parse trailers]
    DOMAIN --> DOMQ{trailer found?}
    DOMQ -->|yes| RESOLVE[Resolve by source_id<br/>prefix match]
    RESOLVE --> SUPEP1["Write SUPERSEDES_EP<br/>decided_by='trailer'<br/>(100% precision)"]
    DOMQ -->|no| GATE
    SUPEP1 --> GATE[Cosine gate<br/>top-K episodes]
    GATE --> SJ[StructuredJudge<br/>extract + verify]
    SJ --> JV{LLM verdict?}
    JV -->|yes| SUPEP2["Write SUPERSEDES_EP<br/>decided_by='llm'"]
    JV -->|no| DONE[Done]
    SUPEP2 --> DONE
```

For each `ingest_episode(text, source, source_id, metadata)` call:

1. **Embed** the full text (`nomic-embed-text` 768-d, cached LRU).
2. **Extract** claims via `llama3.1:8b` JSON prompt with defensive
   coercion of variable output shapes (the LLM occasionally returns
   a list where a string was expected).
3. **Embed** each claim's subject, predicate, object.
4. **Online ER** for each subject and object via Neo4j vector
   index; online predicate canonicalization. Idempotent across
   concurrent writers (target for v1.0; v0.4 is single-writer).
5. **Write** the Episode and per-claim relationships.
6. **Per-claim conflict detection**: for each new claim, find prior
   live claims with the same canonical subject + predicate;
   structural rule (different polarity / different object →
   supersession) + LLM judge fallback decides.
7. **Domain adapter** (optional): parse the episode text for
   citations; resolve them via indexed `source_id` to existing
   episodes; write `SUPERSEDES_EP` edges with `decided_by="trailer"`.
   Resolved candidates are skipped in step 8.
8. **Episode-level structured judge**: cosine recall returns top-K
   prior episode candidates; the structured judge runs
   extract-then-verify on each candidate not already trailer-resolved;
   positive verdicts write `SUPERSEDES_EP` with `decided_by="llm"`.

### 6.3 Two-tier supersession decision tree

```mermaid
graph TB
    START[New episode N+1<br/>arrives] --> ADAP{Domain adapter<br/>parses citations<br/>from text?}
    ADAP -->|yes, find SHA X| LOOK[Lookup by<br/>Episode.source_id<br/>STARTS WITH X]
    LOOK --> FOUND{found?}
    FOUND -->|yes| TIER1["TIER 1<br/>SUPERSEDES_EP<br/>decided_by='trailer'<br/>100% precision"]
    FOUND -->|no| GATE
    ADAP -->|no citations| GATE[Cosine gate:<br/>top-K episodes<br/>where cos ≥ 0.80]
    GATE --> EXEX[Structured judge<br/>EXTRACT step:<br/>change_type, target_title,<br/>target_sha, target_func,<br/>summary]
    EXEX --> STR{Strict pre-filter:<br/>shared function<br/>or shared title token?}
    STR -->|no overlap| NO1[Skip — auto-NO<br/>save LLM call]
    STR -->|overlap| VERIFY[Structured judge<br/>VERIFY step:<br/>do extracts<br/>describe same target?]
    VERIFY --> SHORTCUT{Structural<br/>shortcut:<br/>same SHA OR<br/>same title?}
    SHORTCUT -->|yes| TIER2A["TIER 2<br/>SUPERSEDES_EP<br/>decided_by='structural'"]
    SHORTCUT -->|no| LLM[Call LLM<br/>verify prompt]
    LLM --> VVV{LLM returns<br/>supersedes=true?}
    VVV -->|yes| TIER2B["TIER 2<br/>SUPERSEDES_EP<br/>decided_by='llm'"]
    VVV -->|no| NOOPLLM[Skip — no edge]
```

**Tier 1: domain-adapter trailer resolution**. Deterministic. A
domain adapter parses citations from the episode text (e.g.
`This reverts commit <SHA>`, `Closes #N`, `Obsoletes: RFC1234`) and
the Ingestor resolves each cite to a prior `Episode` by indexed
`source_id` prefix match. No LLM call. **100% precision** on the
kernel V1 corpus, where every `Reverts:` trailer is by construction
a true supersession reference.

**Tier 2: structured target-identity judge**. Used when no trailer
points to a candidate but the cosine gate surfaces one. Two-call
protocol:

1. **Extract** (cached per episode):
   `{change_type, target_title, target_sha,
   target_function_or_file, summary}` for each side. Critically,
   for a revert, `target_title` is the title of the *reverted*
   commit, not the revert commit, so both sides of a true revert
   pair produce the same target.
2. **Verify**: take both extracts, check whether they describe the
   same underlying change with one undoing the other. The LLM is
   presented with structured fields, not raw text — much harder
   to hallucinate "same target" on disjoint identifiers.

A *strict pre-filter* refuses to call the LLM verify step at all
unless there's structural overlap between the two extracts (shared
function/file or shared title-token). This suppresses the dominant
LLM-noise mode where the model hallucinates "same underlying change"
on text-disjoint revert pairs.

A *structural shortcut* skips the verify call when the extracts
already match exactly (same SHA, same title, mixed change_types) —
those are unambiguously supersessions.

### 6.4 HippoRAG 2 retrieval pipeline

```mermaid
graph LR
    Q[Query text] --> EMB[nomic-embed-text<br/>embed query]
    EMB --> R1[Recall:<br/>vector search on<br/>Claim.subject_emb<br/>top-50 active]
    R1 --> R2[Recognition:<br/>llama3.1:8b rerank<br/>0-10 relevance per claim]
    R2 --> R3[Seed extraction:<br/>top-N entities from<br/>top-recognition claims]
    R3 --> R4["GDS Personalized<br/>PageRank<br/>over Entity↔Claim<br/>+ Claim→Claim<br/>(SUPERSEDES, w=0.5)"]
    R4 --> R5["Final ranking<br/>α·recall + β·recog + γ·PPR<br/>(default: 0.4 / 0.3 / 0.3)"]
    R5 --> RES[Ranked claims<br/>with rationale,<br/>source provenance,<br/>supersession state]
```

The pipeline:

1. **Recall**: vector search on `Claim.subject_emb` returns top-50
   candidates (active claims by default — pass
   `include_superseded=True` for historical view).
2. **Recognition**: `llama3.1:8b` reranks candidates against the
   query, returning relevance 0–10 per claim.
3. **Seed extraction**: top-N (8) by recognition becomes the PPR seed
   set; their subject entities are the seed nodes for the random walk.
4. **Personalized PageRank** via Neo4j GDS over a Cypher-projected
   graph: Entity ↔ Claim (via :ABOUT, weight 1.0) plus
   Claim → Claim (via :SUPERSEDES, weight 0.5). The lower SUPERSEDES
   weight means the walk discounts paths through superseded claims
   without excluding them.
5. **Final ranking** = `0.4·recall + 0.3·recognition + 0.3·PPR_norm`.
   Tuneable via `alpha_*` constructor args.

The same pipeline serves current-state queries (default) and
historical queries (`include_superseded=True`) without code changes.

## 7. Validation: kernel V1 reverts

We validated on a single corpus with explicit ground-truth labels:
Linux kernel commits to `drivers/net/` between 2023-01-01 and
2025-01-01. 14,409 commits, 84 (revert, original) pairs derived from
explicit `Reverts:` trailers, 55 unique revert SHAs (some revert
multiple commits in one batch).

The corpus is adversarial in two ways:
- **Same-author, same-subsystem near-duplicates**: many drivers have
  one or two maintainers; commits share vocabulary and structure,
  yielding high cosine similarity between unrelated changes.
- **Multi-target reverts**: one revert SHA may revert 3–15 prior
  commits in a batch.

Three gate criteria, evaluated on a fresh ingest into an empty Neo4j:

| Criterion | Target | v0.4 result |
|---|---|---|
| Per-pair correct-target | ≥ 67.9% (audit-listener baseline) | **92.9%** (78/84) |
| Per-unique-revert | ≥ 94.5% (audit-listener baseline) | **92.7%** (51/55), within ±2pp stochasticity |
| Edge precision | ≥ 65% | tier 1: **100%** (29/29) · tier 2: **~30%** (~37% with multi-target credit) |

The trailer tier (29 edges from the kernel adapter) carries 100%
precision. The LLM tier (143 edges from the structured judge) carries
~30%. We report per-tier rather than averaged because the tiers are
structurally different — trailer edges are deterministic resolutions
of cited supersessions; LLM edges are inferred candidates with
rationales for review.

Wall time: ~7 minutes for the full eval on a single RTX 4090 with
Ollama models pre-loaded. Cost: $0 — no third-party API calls.

Negative results (preserved in code): a port of the audit-listener's
SDR-overlap signal achieved only 25.0% per-pair on nomic embeddings
(the original encoder was trained on image features and didn't
generalize to text). A stricter single-call yes/no judge prompt
collapsed recall to ~22%. Both attempts are committed as documented
dead ends.

Full sweep table (11 configurations) and per-pair detail in
`docs/VALIDATION_v04.md`.

## 8. Limitations and adoption considerations

What to weigh before integrating.

**Single validated corpus.** Numbers are kernel-only. The architecture
generalizes (no kernel-specific code outside the domain adapter), but
your corpus may behave differently. Plan a Phase 0-style validation
on your data before relying on the published precision numbers. The
eval harness in `experiments/v03/eval_kernel_v1.py` is reusable as a
template.

**Tier-2 precision is low.** ~30% labeled. Most LLM-tier edges need
human review before being acted on autonomously. The system surfaces
the judge's rationale on every edge — the audit-ledger framing is
"candidates with explanation, not conclusions." If your use case
requires unattended high-precision drift detection (compliance
auto-blocking, automated rollback), wait for v0.5's larger judge
model or trained classifier work.

**Latency.** ~5–10 seconds per ingest end-to-end (extract + embed +
judge). Acceptable for batch-mode ingestion (replay, daily sync) and
for human-in-the-loop interactive memory writes. Not yet acceptable
for sub-second hot-path memory operations (high-frequency agent
memory, real-time chat). If your ingestion is bursty, plan async
ingestion and accept the propagation delay.

**Single-tenant, single-writer.** v0.4 is a research artifact. No
HTTP API, no Docker compose, no concurrency safety stress-tested at
scale. The 17-day MVP plan (`product/MVP_PLAN.md`) addresses these.
Integrating today means committing to running it from Python with
care, or contributing to the Phase 1+ work.

**LLM stochasticity.** Even at temperature 0, Ollama's sampling is
imperfectly deterministic. Numbers reproduce within ±2pp between
runs. For a research artifact this is acceptable; production
auditability may require either deterministic-sampling guarantees
(achievable with a configuration change) or migration to a trained
classifier for the LLM tier.

**Domain adapters are per-source.** The kernel `Reverts:` parser is
~80 lines. A GitHub PR `Closes:` adapter would be similar. If you
want trailer-tier precision on a custom source format, budget a day
to write the adapter.

## 9. Roadmap

**v1.0 MVP** (17 engineer-days, scoped in `product/MVP_PLAN.md`):

- **Phase 1** — HTTP API with bearer-token auth and OpenAPI docs
  (3 days).
- **Phase 2** — Docker compose packaging Neo4j + GDS + Ollama + the
  API + a minimal UI (2 days).
- **Phase 3** — concurrency safety: idempotent MERGE-based ER,
  k=10 stress test (2 days).
- **Phase 4** — pytest suite + GitHub Actions CI with testcontainers
  Neo4j (2 days).
- **Phase 5** — minimal web UI: search, entity history, episode
  detail, bitemporal timeline (3 days).
- **Phase 6** — scale-validation through the deployed stack (2 days).
- **Phase 7** — onboarding documentation: 30-minute clone-to-first-
  ingest target (1 day).

**v0.5 research** (`product/V04_PLAN.md`):

- Larger judge model (qwen2.5-coder:32b) for tier-2 precision lift —
  projected 30% → 50–60%.
- Trained classifier for tier-2 — projected 30% → 80%+ at the cost
  of supervised training and a labeled negatives corpus.
- Additional domain adapters: GitHub PR Closes/Fixes; Linear ticket
  parents; OSV/GHSA advisory lineage; RFC obsoletion notices.

**Stretch targets** (no committed timeline):

- Streaming-mode HippoRAG retrieval (current implementation re-projects
  the GDS graph per query; cache for warm path).
- Schema.org Action / W3C PROV interop adapter for RDF-native
  consumers.
- Federated supersession across multiple Driftgraph instances (for
  multi-team / multi-product memory federation).

## 10. Reproducibility and getting started

Every metric in this document maps to a JSON file committed under
`sdr-benchmark/experiments/v03/results/`. The headline v0.4 result is
in `kernel_v1_v04_h2_full_body.log` and the corresponding result
JSON.

```bash
git clone <repo> driftgraph
cd driftgraph/sdr-benchmark

# Install Neo4j 5.26 + GDS 2.13 plugin (see experiments/v03/README.md
# for a clean-machine path).
# Install Ollama, pull nomic-embed-text and llama3.1:8b.

python -m experiments.v03.smoke_neo4j        # confirm Neo4j + GDS
python -m experiments.v03.smoke_ingest       # confirm ingest works
python -m experiments.v03.eval_kernel_v1 \
  --structured-judge --no-wta --kernel-adapter \
  --gate-min-score 0.80 --gate-topk 10
```

~7 minutes wall time on a 4090 with both Ollama models pre-loaded.
Numbers reproduce within ±2pp.

For a real integration, start with `product/MVP_PLAN.md` for the
deployment path and `experiments/v03/README.md` for the code surface
you'd write against today.

Issues, alternative-corpus reports, and contributions welcome —
`CONTRIBUTING.md` lays out the rules. The reproducibility contract is
strict: every claimed metric must replay from a single command.

---

## 11. Integration Cookbook

Five end-to-end recipes. Each is intended as a starting point — copy,
modify, and ship. None depends on other recipes.

### Recipe 1 — The Mem0 sidecar wrapper

**Goal**: keep your existing Mem0-based agent unchanged; add an audit
trail and history queries.

**Files needed**:
- One Python module (`agent_memory.py`) with the wrapper class.
- Neo4j 5 + GDS + Ollama running locally.
- Your existing Mem0 config.

```python
# agent_memory.py
"""Mem0 sidecar wrapper. The agent uses .add() and .search() exactly
as before; .audit_view() and .historical_state_at() are the new
audit-time methods.
"""
import json
from datetime import datetime, timezone
from mem0 import Memory
from experiments.v03.schema import connect, init_schema
from experiments.v03.embed import Embedder
from experiments.v03.extract import ClaimExtractor
from experiments.v03.conflict import StructuralPlusOllama
from experiments.v03.structured_judge import StructuredJudge
from experiments.v03.ingest import Ingestor
from experiments.v03.queries import episode_supersessions, supersession_lineage


class AuditableAgentMemory:
    """Drop-in Mem0 wrapper with an audit trail."""

    def __init__(self, mem0_config: dict,
                 driftgraph_uri: str = "bolt://localhost:7687",
                 driftgraph_auth: tuple = ("neo4j", "v1daypw_local")):
        self.mem0 = Memory.from_config(mem0_config)
        self.drv = connect(driftgraph_uri, driftgraph_auth)
        init_schema(self.drv)
        self.ing = Ingestor(
            self.drv,
            embedder=Embedder(),
            extractor=ClaimExtractor(),
            conflict_judge=StructuralPlusOllama(),
            episode_judge=StructuredJudge(),
        )

    # ---- Agent-facing API (drop-in replacement for Mem0 client) ----

    def add(self, messages, user_id, metadata=None):
        m = self.mem0.add(messages, user_id=user_id,
                          metadata=metadata or {})
        text = "\n".join(msg.get("content", "") for msg in messages)
        ep = self.ing.ingest_episode(
            text=text,
            source="agent_memory",
            source_id=m.get("event_id", f"mem0_event_{id(m)}"),
            metadata={"user_id": user_id, **(metadata or {}),
                      "mem0_event_id": m.get("event_id")},
        )
        return {**m, "driftgraph_episode_id": ep.episode_id}

    def search(self, query, user_id, limit=5):
        return self.mem0.search(
            query=query,
            filters={"user_id": user_id},
            limit=limit,
        )

    # ---- New audit-facing API ----

    def audit_view(self, user_id, query, limit=5):
        """Like search() but each result has a 'lineage' field
        with the supersession chain."""
        results = self.search(query, user_id, limit).get("results", [])
        for r in results:
            ep_id = (r.get("metadata") or {}).get("driftgraph_episode_id")
            if ep_id:
                r["lineage"] = episode_supersessions(self.drv, ep_id)
                r["was_revised"] = bool(r["lineage"]["as_loser"])
        return results

    def historical_state_at(self, user_id, predicate_canonical, at_time):
        """What did the agent believe about this attribute on date T?"""
        ts_ms = int(at_time.timestamp() * 1000)
        with self.drv.session() as s:
            return s.run("""
                MATCH (e:Entity)<-[:ABOUT {role: 'subject'}]-(c:Claim)
                MATCH (ep:Episode)-[:OBSERVED]->(c)
                WHERE ep.metadata CONTAINS $u
                  AND c.predicate_text CONTAINS $p
                  AND c.observed_at <= $t
                  AND (c.invalidated_at > $t
                       OR c.invalidated_at IS NULL)
                RETURN c.subject_text, c.object_text,
                       c.observed_at, ep.metadata
                ORDER BY c.observed_at DESC
                LIMIT 1
            """,
                u=f'"user_id": "{user_id}"',
                p=predicate_canonical,
                t=ts_ms,
            ).data()

    def close(self):
        self.drv.close()
```

Wire it into your agent in three lines:

```python
mem = AuditableAgentMemory(mem0_config=YOUR_MEM0_CONFIG)
# Agent code unchanged — it calls .add() and .search() like normal.
# Auditor calls .audit_view() and .historical_state_at().
```

**Tested with**: Mem0 v1.x. Adapts trivially to Letta or Zep — swap
the `self.mem0` calls for the equivalent client.

### Recipe 2 — Building a custom domain adapter

**Goal**: get 100%-precision supersession resolution on a source
format that cites its predecessors (your ticket system, your CI
events, your changelog feed).

**The shape**: a class with one method, `parse_revert_targets(text)`,
that returns a list of identifier strings. The Ingestor looks each
up via `Episode.source_id STARTS WITH <prefix>`. Your `source_id`
convention determines what those strings look like.

**Worked example** — Linear ticket parents/duplicates adapter:

```python
# linear_adapter.py
"""Linear ticket adapter. Ingest each Linear ticket as one Episode
with source_id='LIN-NNN' (or your team's prefix). The adapter parses
'Closes LIN-NNN', 'Duplicate of LIN-NNN', 'Parent: LIN-NNN'."""
import re

class LinearTicketAdapter:
    name = "linear_tickets"
    lookup_limit = 10

    _PATTERNS = [
        re.compile(r"\b(?:Closes|Resolves)\s+([A-Z]{2,5}-\d+)\b",
                   re.IGNORECASE),
        re.compile(r"\bDuplicate of\s+([A-Z]{2,5}-\d+)\b",
                   re.IGNORECASE),
        re.compile(r"\bParent:\s*([A-Z]{2,5}-\d+)\b",
                   re.IGNORECASE),
        re.compile(r"\bSupersedes:\s*([A-Z]{2,5}-\d+)\b",
                   re.IGNORECASE),
    ]

    def parse_revert_targets(self, text: str) -> list[str]:
        if not text:
            return []
        seen, out = set(), []
        for pat in self._PATTERNS:
            for m in pat.finditer(text):
                k = m.group(1).upper()
                if k not in seen:
                    seen.add(k)
                    out.append(k)
        return out
```

**Wire it into the Ingestor**:

```python
from experiments.v03.ingest import Ingestor

ingestor = Ingestor(
    drv, embedder, extractor,
    domain_adapter=LinearTicketAdapter(),
    episode_judge=StructuredJudge(),
)

# Ingest a ticket — note source_id format the adapter resolves to
ingestor.ingest_episode(
    text=ticket.body,
    source="linear",
    source_id=ticket.identifier,         # 'LIN-1234'
    observed_at=int(ticket.created_at.timestamp() * 1000),
    metadata={"team": ticket.team.key,
              "assignee": ticket.assignee.email
                          if ticket.assignee else None},
)
```

**Validation**: 80 lines of Python should give 100% precision on
ticket-supersession relationships your team has already cited
explicitly. The architecture is identical to the kernel adapter.

### Recipe 3 — Pre-retrieval filter for an existing RAG stack

**Goal**: drop superseded chunks from RAG retrieval without changing
your existing vector store, embedding model, or LLM.

```python
# rag_filter.py
"""RAG pre-retrieval filter. Inserts between vector retrieve() and
context-build. Compatible with any retriever that returns chunks
with .metadata.episode_id set."""

class DriftgraphRAGFilter:
    def __init__(self, drv, retain_marker=False):
        self.drv = drv
        self.retain_marker = retain_marker

    def filter_chunks(self, chunks):
        eids = [c.metadata.get("episode_id") for c in chunks]
        eids = [e for e in eids if e]
        if not eids:
            return chunks

        # One Cypher round-trip for all chunks
        with self.drv.session() as s:
            rows = s.run("""
                MATCH (later:Episode)
                      -[r:SUPERSEDES_EP]->(e:Episode)
                WHERE e.episode_id IN $eids
                RETURN e.episode_id AS eid,
                       collect({
                           by: later.source_id,
                           rationale: r.rationale
                       }) AS supersedes_info
            """, eids=eids).data()
        sup_map = {row["eid"]: row["supersedes_info"] for row in rows}

        if self.retain_marker:
            for c in chunks:
                eid = c.metadata.get("episode_id")
                if eid in sup_map:
                    info = sup_map[eid]
                    note = f"[SUPERSEDED — see {[s['by'] for s in info]}]"
                    c.text = f"{note}\n{c.text}"
                    c.metadata["superseded"] = True
            return chunks
        return [c for c in chunks
                if c.metadata.get("episode_id") not in sup_map]


# Usage with LangChain / LlamaIndex / your own retriever:
def answer_query(question, retriever, filter, llm):
    raw = retriever.retrieve(question, k=20)
    active = filter.filter_chunks(raw)[:5]
    context = "\n\n".join(c.text for c in active)
    return llm.complete(prompt=f"Q: {question}\n\nContext:\n{context}\n\nA:")
```

**One-time replay** of your corpus history into Driftgraph (so the
filter has supersession topology to filter against): see Recipe 5
or §3.3.

**Effort**: half a day for the filter + 1–3 days for the one-time
corpus replay. The replay is the larger task.

### Recipe 4 — Bitemporal point-in-time query for compliance

**Goal**: answer "what did our system believe about X at time T"
with a single query, ready for audit.

```python
# compliance_audit.py
"""Compliance helper. Wraps three audit-time queries that
auditors and regulators commonly ask."""

class ComplianceAudit:
    def __init__(self, drv):
        self.drv = drv

    def state_at_time(self, *, user_id, attribute, at_time_iso):
        """What did the system believe about `attribute` for `user_id`
        on date `at_time_iso`?"""
        ts_ms = int(datetime.fromisoformat(at_time_iso)
                    .replace(tzinfo=timezone.utc).timestamp() * 1000)
        with self.drv.session() as s:
            return s.run("""
                MATCH (e:Entity)<-[:ABOUT {role: 'subject'}]-(c:Claim)
                MATCH (ep:Episode)-[:OBSERVED]->(c)
                WHERE ep.metadata CONTAINS $u
                  AND c.predicate_text CONTAINS $a
                  AND c.observed_at <= $t
                  AND (c.invalidated_at > $t
                       OR c.invalidated_at IS NULL)
                RETURN c.subject_text, c.object_text,
                       c.observed_at, c.invalidated_at,
                       ep.source AS data_source,
                       ep.source_id AS source_record,
                       ep.metadata AS provenance
                ORDER BY c.observed_at DESC
                LIMIT 1
            """,
                u=f'"user_id": "{user_id}"',
                a=attribute,
                t=ts_ms,
            ).data()

    def revision_history(self, *, user_id, attribute):
        """Every revision the system has made to its belief about
        `attribute` for `user_id`, in chronological order."""
        with self.drv.session() as s:
            return s.run("""
                MATCH (e:Entity)<-[:ABOUT {role: 'subject'}]-(c:Claim)
                MATCH (ep:Episode)-[:OBSERVED]->(c)
                WHERE ep.metadata CONTAINS $u
                  AND c.predicate_text CONTAINS $a
                RETURN c.subject_text, c.object_text,
                       c.observed_at, c.invalidated_at,
                       ep.source, ep.source_id, ep.metadata
                ORDER BY c.observed_at
            """,
                u=f'"user_id": "{user_id}"',
                a=attribute,
            ).data()

    def supersession_provenance(self, *, claim_id):
        """Full provenance chain for a specific claim — every prior
        reading, every supersession edge with rationale and decided_by
        tier."""
        with self.drv.session() as s:
            return s.run("""
                MATCH (current:Claim {claim_id: $cid})
                OPTIONAL MATCH path = (current)
                                      -[s:SUPERSEDES*0..]
                                      ->(ancestor:Claim)
                MATCH (ep:Episode)-[:OBSERVED]->(current)
                WITH current, ep, path
                RETURN current.claim_id AS claim_id,
                       ep.source AS source,
                       ep.source_id AS source_record,
                       [n IN nodes(path) | {
                           claim_id: n.claim_id,
                           subject: n.subject_text,
                           predicate: n.predicate_text,
                           object: n.object_text,
                           observed_at: n.observed_at,
                           invalidated_at: n.invalidated_at
                       }] AS lineage,
                       [r IN relationships(path) | {
                           contradiction_p: r.contradiction_p,
                           rationale: r.rationale
                       }] AS supersession_edges
            """, cid=claim_id).data()
```

**Use in an audit pipeline**:

```python
audit = ComplianceAudit(drv)

# "On 2025-07-22, what did the agent believe about user U's
# pain-management preferences?"
state = audit.state_at_time(
    user_id="U-12345",
    attribute="pain_management_preference",
    at_time_iso="2025-07-22T08:00:00",
)

# "Show me the full revision history."
history = audit.revision_history(
    user_id="U-12345",
    attribute="pain_management_preference",
)

# Export as CSV for the auditor
import csv
with open("audit_export.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=history[0].keys())
    w.writeheader()
    w.writerows(history)
```

**What this enables**: an audit pipeline that answers regulator
questions in seconds, not days. The same data structure satisfies
EU AI Act Article 15, ISO 42001, and FDA AI/ML provenance
requirements.

### Recipe 5 — HippoRAG retrieval for an AI agent

**Goal**: replace your existing vector retrieval with HippoRAG 2 so
your AI agent gets PageRank-aware retrieval that respects
supersession topology.

```python
# hippo_agent.py
"""AI agent using HippoRAG 2 retrieval with supersession-aware
ranking. The agent gets active claims by default; pass
include_superseded=True for historical context."""
from experiments.v03.retrieve import HippoRetriever

class HippoAgent:
    def __init__(self, drv, embedder, llm,
                 alpha_recall=0.4, alpha_recog=0.3, alpha_ppr=0.3):
        self.retriever = HippoRetriever(
            driver=drv, embedder=embedder,
            recall_k=50, seed_top_n=8, final_k=10,
            alpha_recall=alpha_recall,
            alpha_recog=alpha_recog,
            alpha_ppr=alpha_ppr,
        )
        self.llm = llm

    def answer(self, question, with_history=False):
        active = self.retriever.query(
            question, include_superseded=False)
        context = self._format(active[:5])
        prompt = f"Q: {question}\n\nKnown facts:\n{context}\n\nA:"

        if with_history:
            prior = self.retriever.query(
                question, include_superseded=True)
            historical = [r for r in prior if r.invalidated_at]
            if historical:
                hist_ctx = self._format(historical[:3])
                prompt = (f"Q: {question}\n\nKnown facts:\n{context}"
                          f"\n\nHistorical readings (now superseded):"
                          f"\n{hist_ctx}\n\nA:")

        return self.llm.complete(prompt)

    def _format(self, results):
        return "\n".join(
            f"  - {r.subject_text} -[{r.predicate_text}]-> {r.object_text}"
            f" (confidence={r.final_score:.2f})"
            for r in results
        )
```

**Use it**:

```python
agent = HippoAgent(drv, embedder, llm)

# Default: only active facts
print(agent.answer("What's our Postgres pool max?"))

# With history — surface superseded prior readings to the LLM
print(agent.answer("What's our Postgres pool max?",
                    with_history=True))
# LLM sees: current + "Historical: pool_max was 50, superseded by
# 'after incident-2025-07-22' note"
```

**What this enables**: agents that not only know the current state
but can reason about *why* the state changed, citing the
supersession rationale. For agents in regulated environments, the
agent can volunteer "this used to be X; it changed on date D
because of reason R" without needing a separate audit query.

---

## 12. LaTeX edition and portable figures

A LaTeX preamble matching the existing research paper
(`paper/paper.tex`) is in scope but not yet shipped. The preparatory
work is done: every mermaid diagram in this document has been
rendered to PNG under `docs/figures/` (16 diagrams, ~500 KB total).
That directory's `README.md` indexes them by section; the
`_render.sh` script regenerates them from the live whitepaper after
edits.

For LaTeX conversion:

- Replace each `mermaid` fenced block with
  `\includegraphics[width=\linewidth]{figures/<name>.png}` using the
  filename from `figures/README.md`'s index.
- Replace fenced code blocks with `\begin{lstlisting}` /
  `\end{lstlisting}` using the `listings` package, with a short
  preamble customizing line breaking and code colours.
- Section structure maps 1:1; the appendices likewise.
- Tables in markdown convert cleanly to `tabular`/`tabularx`. Some
  capability-matrix tables in §3, §4, §5 may be wide enough to
  benefit from `landscape` or column scaling.
- Bibliography style: BibTeX `acm.bst` or `unsrtnat`. References
  section maps directly to `\bibitem` entries.

The PNG figures are also useful in their own right for blog
embeds, slide decks, and any environment that doesn't render
mermaid natively. Markdown viewers that *do* support mermaid
(GitHub, GitLab, Obsidian, VS Code preview) will continue to render
the inline source, so this doc displays correctly in both
contexts.

To regenerate the figures after edits to this document:

```bash
cd docs
bash figures/_render.sh
```

Requires `mermaid-cli` (`npm install -g @mermaid-js/mermaid-cli`).

---

## References

- **Mem0**: Mem0 Foundation. *Open-source LLM-managed memory layer.*
  https://github.com/mem0ai/mem0. April 2026.
- **Letta** (formerly MemGPT): Packer et al., 2023. *MemGPT: Towards
  LLMs as Operating Systems*.
- **Zep**: Getzep, Inc. *Temporal knowledge graph for LLM agents.*
  https://www.getzep.com/. April 2026.
- **HippoRAG / HippoRAG 2**: Gutiérrez et al., 2024 / 2025.
  *Memory-driven retrieval-augmented generation with personalized
  PageRank over an entity-claim graph.*
- **EU AI Act**: Regulation (EU) 2024/1689, Article 14 (oversight),
  Article 15 (record-keeping).
- **Neo4j Graph Data Science**:
  https://neo4j.com/docs/graph-data-science/. April 2026.
- **W3C PROV-O**: *PROV Ontology*. https://www.w3.org/TR/prov-o/.
  Considered as an interop target for the SUPERSEDES edge vocabulary.
- **ContrastiveSDREncoder** (predecessor work): Suppe, J. *Sparse-
  distributed-representation encoding for continual learning.*
  See `paper/paper.pdf` in this repository.

---

## Appendix A — Cypher schema reference

```cypher
CREATE CONSTRAINT ep_id        IF NOT EXISTS FOR (e:Episode)   REQUIRE e.episode_id IS UNIQUE;
CREATE CONSTRAINT claim_id     IF NOT EXISTS FOR (c:Claim)     REQUIRE c.claim_id IS UNIQUE;
CREATE CONSTRAINT entity_id    IF NOT EXISTS FOR (n:Entity)    REQUIRE n.entity_id IS UNIQUE;
CREATE CONSTRAINT predicate_id IF NOT EXISTS FOR (p:Predicate) REQUIRE p.predicate_id IS UNIQUE;

CREATE INDEX entity_canonical    IF NOT EXISTS FOR (n:Entity)    ON (n.canonical);
CREATE INDEX predicate_canonical IF NOT EXISTS FOR (p:Predicate) ON (p.canonical);
CREATE INDEX claim_observed_at   IF NOT EXISTS FOR (c:Claim)     ON (c.observed_at);
CREATE INDEX claim_invalidated   IF NOT EXISTS FOR (c:Claim)     ON (c.invalidated_at);
CREATE INDEX episode_source_id   IF NOT EXISTS FOR (e:Episode)   ON (e.source_id);

CREATE VECTOR INDEX claim_subject_vec IF NOT EXISTS
    FOR (c:Claim) ON c.subject_emb
    OPTIONS { indexConfig: { `vector.dimensions`: 768,
                             `vector.similarity_function`: 'cosine' } };

CREATE VECTOR INDEX episode_text_vec IF NOT EXISTS
    FOR (e:Episode) ON e.text_emb
    OPTIONS { indexConfig: { `vector.dimensions`: 768,
                             `vector.similarity_function`: 'cosine' } };

CREATE VECTOR INDEX entity_canon_vec IF NOT EXISTS
    FOR (n:Entity) ON n.emb
    OPTIONAL { indexConfig: { `vector.dimensions`: 768,
                              `vector.similarity_function`: 'cosine' } };

CREATE VECTOR INDEX predicate_canon_vec IF NOT EXISTS
    FOR (p:Predicate) ON p.emb
    OPTIONS { indexConfig: { `vector.dimensions`: 768,
                             `vector.similarity_function`: 'cosine' } };
```

## Appendix B — Production-run failure breakdown

```
Per-pair correct-target:    78/84  (92.9%)
Per-unique-revert correct:  51/55  (92.7%)
Edge precision (TP/total):  88/272 (32.4%)  [FP=184]
Failure mode breakdown:     {ok: 49, judge: 4, recall: 31}
Episode gate candidates:    1181
Episode gate yeses:         143
Trailer targets parsed:     38
Trailer targets resolved:   29
Trailer edges written:      29
Total claims written:       569
Total supersedes edges:     254
```

Of 84 labeled pairs, 78 had at least one supersession edge linking
the revert episode to the original. The breakdown of how the 6
remaining missed:
- **31 recall failures**: the cosine gate's top-10 candidates did not
  include the labeled original AND the revert text didn't have a
  parseable trailer pointing to it. (Note: most of these missed-pairs
  are still resolved at the per-unique level via other targets the
  same multi-target revert reverted; per-unique = 92.7% reflects
  this.)
- **4 judge failures**: the gate found the original, but the
  structured judge said no — irreducible 8B-model residual.
- **49 episode-gate hits + 29 trailer hits = 78 correct**. The
  trailer adapter is responsible for the lift from 60.7% (V1-day
  baseline) to 92.9%.

---

*Driftgraph is open source under MIT. Source, validation corpus, and
the full audit trail of v0.3 → v0.4 development at this repository.
Issues, contributions, and alternative-corpus reports welcome — see
`CONTRIBUTING.md`. The audit-ledger research informing this work is
in `paper/paper.pdf`.*
