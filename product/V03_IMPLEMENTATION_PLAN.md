# v0.3 Implementation Plan

> Target: a working, end-to-end small-scale implementation of the
> Episodic + Entity-Centric Property Graph (v0.3) on a real Loom
> pilot corpus, with the §13 eval harness measuring quality at every
> milestone.
>
> Scope: V1 focuses on the critical path — single-modality (prose),
> single-machine, ≤10k episodes, manual conflict resolution. V1.5 and
> V2 layer on multi-modality, async ER, the external resolver, and
> production scale.

## Reading guide

Each phase has: **deliverable**, **tasks**, **effort**, **success criteria**, **dependencies**, **risks**.

Effort estimates are *focused-engineer-day* units, optimistic. Add ~30% buffer for context switching, debugging, and the unknown. The eval-harness gold-set construction (§Phase 0) is the most likely long-pole; everything downstream depends on it being honest.

Phases marked **[critical path]** must finish before V1 is testable end-to-end. Others can slip without blocking the demo.

---

## Phase 0 — Setup, pilot selection, eval harness  [critical path]

The hardest single decision is what data to validate against. Almost every parameter in v0.3 has to be tuned per corpus, so picking the right pilot is load-bearing.

### Deliverable
- A pilot corpus (~500–2000 prose episodes drawn from real Loom usage)
- A gold-set with hand-labeled ground truth across the four eval dimensions
- A test harness that runs the full pipeline against the gold-set and emits structured metrics
- Repository scaffolding for the v0.3 package

### Tasks
1. **Pick the pilot corpus.** Candidates: `sparkeye` (19 reqs but real product), `agentforge` (1 req, too small), one of the larger `agent-*` projects. Likely answer: combine `sparkeye` + 2–3 of the larger `agent-*` projects + the conversation transcripts that produced them, totaling ~500 episodes.
2. **Define corpus boundaries.** What's a "Source"? An entire Loom session? A single chat conversation? A document? Decide and document.
3. **Build the eval gold-set** (the long-pole task):
   - ~50 hand-labeled entity references — "this mention of `Jane Doe` is the same entity as that mention" and the inverse for hard negatives
   - ~30 hand-labeled claims — "this claim is correctly extracted from this episode" with truth-value
   - ~10 hand-curated drift events — known supersessions in the data (or constructed by adding a contradicting follow-up to existing claims)
   - ~30 retrieval probes — natural-language queries with expected entities/episodes
   - ~5 point-in-time queries — "what was the state at T?" with expected answers
4. **Repo scaffolding.** Package structure (`v03/`), `pyproject.toml`, dev dependencies (sqlite3, networkx, sentence-transformers, ollama-py, openai, pytest), CI hook running tests on push.
5. **Eval-harness skeleton.** Pytest-style: each metric implemented as a function that takes `(pipeline_version, gold_set) → score`. Results dumped to a JSONL log with version stamps.

### Effort
- 5 days, of which **3 days** are gold-set construction
- The gold-set is brittle: if you under-invest, every later metric is theater

### Success criteria
- `pytest v03/tests/eval` runs end-to-end against a no-op pipeline and emits a baseline scoreboard with all-zero metrics
- The gold-set is documented in `v03/eval/gold/` as JSONL with explicit schemas

### Risks
- Gold-set construction takes longer than expected. Mitigation: cap ambition for V1 — 50 entity references is enough; 500 is paper-grade.
- The pilot corpus turns out to be too uniform (no real drift). Mitigation: synthesize 5–10 contradicting follow-ups to seed drift events.

---

## Phase 1 — Data model + storage  [critical path]

### Deliverable
- Python dataclasses for `Source`, `Episode`, `Entity`, `Claim`, `Predicate`
- SQLite-backed storage with bitemporal indexing
- CRUD + bitemporal-query helpers (`active_at(T)`, `observed_by(T)`, `find_claim(s, p, o, valid_overlap)`)
- A schema migration discipline (Alembic or a hand-rolled version table)

### Tasks
1. Dataclass definitions matching v0.3 §3.1.
2. SQLite schema:
   - 5 node tables (one per node type) + 9 edge tables (one per edge type, possibly more for typed sub-edges)
   - Indices on `(subject_id, predicate_canonical_id)`, on `valid_from`, `valid_to`, `observed_at`, `invalidated_at`
   - Foreign keys with cascading rules where the model implies them (Episode → Source, Claim → Entity)
3. Bitemporal query helpers:
   - `claims_active_at(world_time, observed_by_time=None)` — the workhorse
   - `entities_active_at(T)` — derived; an Entity is active iff any of its claims are
   - `find_overlapping_claim(subject_id, predicate_id, world_time_window)` — used in §8 reinforcement
4. Append-only write protocol: an "invalidation" never deletes a row, it sets `invalidated_at` and `status='archived'`. Tests verify this.

### Effort
- 3 days

### Success criteria
- All v0.3 dataclasses round-trip through the storage layer with bitemporal fields preserved
- Test: ingest 100 synthetic claims, query at three different `T`, verify the results match the synthetic ground truth

### Risks
- Bitemporal SQL is verbose and error-prone. Mitigation: factor out a single `bitemporal_filter(T_world, T_obs)` SQL fragment used everywhere.

### Dependencies
- Phase 0 (eval harness wants to read claims)

---

## Phase 2 — Ingest hot path: adapter + extractor + embedder  [critical path]

### Deliverable
- Prose adapter (only — code/PR/ticket adapters are V2 work)
- Semantic chunker (sentence-window-based, configurable size + overlap)
- Embedder wrapper (sentence-transformer all-MiniLM-L6-v2 by default, configurable)
- LLM-driven structured extractor producing the §5 claim schema

### Tasks
1. **`Adapter` interface**: `adapt(source: Source) → list[Episode] + list[StructuredClaim]`. The prose adapter just chunks and emits no pre-extracted claims.
2. **Chunker**: 200–400 token chunks with 50-token overlap. Tunable. Sentence-aware (don't split mid-sentence).
3. **Embedder**: thin wrapper, batched, cached.
4. **Extractor**:
   - Prompt template that asks for the §5 JSON schema
   - Retry-on-malformed-JSON loop (cap at 3 retries)
   - Default LLM: gpt-4o-mini for V1 (better extraction quality than local 8B); switchable to Ollama for self-hosted deployments
   - Per-episode cost cap to prevent runaway extraction on large chunks
5. **Claim embedding text rendering**. Open question (§15 of v0.3); for V1 use templated `"{subject} {predicate_raw} {object}"`. Worth experimenting later.
6. **End-to-end ingest of pilot corpus** with versioning stamps (`extractor_version`, `embedder_version`).

### Effort
- 5 days, dominated by extractor prompt iteration

### Success criteria
- Pilot corpus ingests cleanly, no malformed-JSON crashes
- Extracted claim count is in the right order of magnitude (typical: 0.5–3 claims per chunk)
- Manual spot-check of 30 random extracted claims: ≥80% are factually correct given the source episode

### Risks
- LLM extraction quality varies by source style. Mitigation: prompt-tune on the eval gold-set's claim subset.
- Extraction cost on the full corpus exceeds budget. Mitigation: enforce per-episode cap + sample for tuning.

### Dependencies
- Phase 1 (need to write Episodes and Claims to storage)

---

## Phase 3 — Entity resolution Phase 1 (online)  [critical path]

### Deliverable
- Online entity-resolution pass that runs on every extraction
- Alias tracking + `last_seen` updates

### Tasks
1. **Score function** (v0.3 §6 Phase 1):
   - `embedding_cos`: dense cosine vs entity centroid
   - `string_sim`: normalized Levenshtein on canonical_name and aliases
   - `type_compat`: 1.0 if subject_type matches, ~0.3 if compatible (Person/Org), 0.0 if incompatible
   - `co_occurrence_prior`: small bonus if the candidate entity appears in the same source
2. **Weighted combination** with starting weights `(0.6, 0.2, 0.1, 0.1)`. Make weights config.
3. **Threshold-and-link**: score > 0.95 → link, otherwise create new entity.
4. **Alias maintenance**: every link increments the matched alias's count, sets `last_seen`. New surface forms append to the alias list.
5. **No LLM on hot path** — this is a strict invariant. Tests verify zero LLM calls during ER Phase 1.

### Effort
- 3 days

### Success criteria
- ER precision ≥ 95% and recall ≥ 80% on the gold entity-reference subset (pilot corpus, default thresholds)
- Hot-path latency: ≤ 50 ms per surface form at gold-set scale

### Risks
- The score weights need tuning per corpus. Surface this as a Phase 8 task.
- Threshold 0.95 may be too tight on prose (fragmentation); start there and relax based on eval.

### Dependencies
- Phases 1, 2

---

## Phase 4 — Predicate canonicalization (online lookup)  [critical path]

### Deliverable
- A canonical-predicate registry with online cosine lookup
- A *deferred* offline clustering+promotion job (not in V1 hot path; stub now, build in V1.5)

### Tasks
1. **Embed raw predicate text**. Same embedder as elsewhere.
2. **Cosine lookup against canonical Predicate rows** (`predicates` table, `embedding` column).
3. **Threshold link**: cosine > 0.85 → set `predicate_canonical_id`. Otherwise leave null and store `predicate_raw`.
4. **Bootstrap canonical predicates**: seed the registry with 10–20 hand-picked predicates from a sample of pilot extractions (e.g. `uses`, `depends_on`, `authored_by`, `references`, `supersedes`, `assigns`, `requires`). This sidesteps the cold-start problem until Phase 8 backfill.
5. **Stub for offline canonicalization**: a CLI command that does nothing in V1 except emit a "TODO" with the count of unmapped raw predicates.

### Effort
- 2 days

### Success criteria
- Pilot extraction produces predicate canonical assignment rate ≥ 60% (lower bound; the rest stay raw and are still queryable)
- Predicate registry is queryable via dedicated functions

### Dependencies
- Phases 1, 2

---

## Phase 5 — Claim merge/create + conflict detection  [critical path]

### Deliverable
- The `find_claim` + reinforcement logic from v0.3 §8
- Conflict detection that emits CONTRADICTS edges and ConflictRecords
- A conflict-resolver stub: V1 just enqueues to a SQLite-backed queue; humans/CLI process them manually

### Tasks
1. **`find_claim(s, p, o, world_time_overlap)`**: finds a Claim in storage whose `(subject_id, predicate_canonical_id, object)` match and whose `valid_from–valid_to` overlaps the new claim's. Returns the matching Claim or None.
2. **Reinforcement path**:
   - Append `episode_id` to `supporting_episodes`
   - Increment `evidence_count`
   - Bayesian confidence update via `Beta(1+supporting, 1+contradicting).mean()`
   - Update `valid_from`/`valid_to` envelope, `last_reinforced_at`
3. **Create-new path**: insert a fresh Claim with `evidence_count=1`, `supporting_episodes=[episode_id]`, `confidence=initial_confidence_from_extractor`.
4. **Conflict detection**:
   - `(subject_id, predicate_canonical_id)` collision with different objects, overlapping valid_time, predicate not `multi_valued` → CONTRADICTS edge + ConflictRecord row
   - `multi_valued` flag on canonical predicates is opt-in; default false
5. **Resolver stub**: ConflictRecords go into a queue table. CLI command `v03 conflicts list` shows them; `v03 conflicts resolve <id> <verdict>` applies a resolution. V1 supports `INVALIDATE`, `NARROW_VALID_TIME`, and `KEEP_BOTH_CONTRADICTORY` verdicts manually.

### Effort
- 4 days

### Success criteria
- On the gold-set drift events, ≥ 80% are detected as CONTRADICTS at ingest
- Manual resolution of all auto-detected conflicts in the pilot corpus is feasible (i.e. count is < 50 — sanity check that we're not flooding the operator)
- Reinforcement actually increments evidence_count when the same fact is asserted twice (verify via test)

### Dependencies
- Phases 1, 3, 4

---

## Phase 6 — Retrieval pipeline (HippoRAG-style)  [critical path]

### Deliverable
- The §10 recall → recognition → seed-PPR → rank pipeline
- A materialized retrieval graph (on-demand at query time, with a `T=now` cache)
- Edge-weighting per §10.3
- Personalized PageRank (networkx initially)

### Tasks
1. **Concept extractor**: a thin LLM call that returns `{entities: [...], concepts: [...], time: T?}` from a query.
2. **Recall**: claim-level ANN over the claims index, filtered by `bitemporal_filter(T)`. Top-K = 50 by default.
3. **Recognition**: an LLM filter pass (gpt-4o-mini) that returns the subset of recalled claims relevant to the query. Batch all candidates into a single prompt where possible.
4. **Materialized retrieval graph**:
   - Built on-demand for a given T from active claims
   - Nodes: Entities + Episodes active at T
   - Edges:
     - Entity↔Entity (derived from claims) with §10.3 weight
     - SIMILAR_TO (decayed by staleness)
     - MENTIONS (Episode→Entity, weighted by mention count + recency)
   - Cache the `T=now` graph in memory; rebuild on claim-write events with debouncing
5. **Edge weighting**: implement `log(1 + evidence_count) · exp(-Δt / τ) · confidence` with `τ = 90 days` default; flag for tuning in Phase 8.
6. **PPR**: networkx `pagerank` with a personalization vector seeded from surviving-claim entities. Damping = 0.85 default.
7. **Rank + assemble**: top Episodes + supporting Claims + traversed Entities. Surface CONTRADICTS-edge pairs in the response.
8. **Fallback**: if recognition returns 0, run direct ANN over Episode embeddings (vanilla vector RAG).

### Effort
- 6 days

### Success criteria
- Retrieval relevance @5 on the gold-set probe queries ≥ 70%
- Point-in-time relevance on the 5 historical-T queries: ≥ 60% (lower bar; bitemporal queries are harder)
- p95 query latency < 5 s with the materialized-graph cache warm; < 15 s cold (pilot corpus scale)

### Risks
- networkx PPR is slow. Acceptable for pilot scale; switch to igraph or graph-tool when corpus exceeds ~10k nodes.
- The "concept extraction → recognition → PPR" cascade is brittle to LLM prompt drift. Mitigation: log every step's input/output for debugging.
- Materialized-graph cache invalidation is the gnarliest piece (acknowledged in v0.3 §15). For V1, just rebuild on every claim-write but debounced to 5 s.

### Dependencies
- Phases 1–5

---

## Phase 7 — Drift queries  [critical path]

### Deliverable
- Implementations of v0.3 §11's four drift query patterns

### Tasks
1. **Entity drift**: SQL query with grouping by `valid_from` window, returning the dominant claim per (predicate, window) with confidence and supporting episode count. Build as a dedicated function, not a one-off SQL.
2. **Project drift**: takes (entity_id, T1, T2). Finds entities co-mentioned in episodes from [T1, T2], computes a profile diff (entities added, removed, claim-count delta).
3. **Belief drift**: parameterized retrieval (Phase 6) with `T_observed` constraint instead of `T_world`. Reuse the Phase 6 pipeline.
4. **Active contradictions stream**: a query returning unresolved CONTRADICTS pairs, with metadata for an alerting/dashboard layer to consume.

### Effort
- 2 days

### Success criteria
- All 4 query patterns return the expected results on the 10 hand-curated drift events in the gold-set

### Dependencies
- Phase 6 (uses retrieval primitive for belief drift)

---

## Phase 8 — End-to-end testing, tuning, iteration  [critical path]

### Deliverable
- Eval scores at the V1 baseline
- Tuned thresholds per the v0.3 §13 experiments (entitization threshold, ER thresholds, edge-weight params)
- A documented set of failure modes worth fixing in V1.5

### Tasks
1. **Run the full eval harness** at default parameters. Capture all metrics.
2. **§13.1 entitization threshold sweep**: conservative / moderate / aggressive. Pick the level that maximizes retrieval relevance subject to false-merge ≤ 1%.
3. **§13.2 ER linking threshold sweep**: grid over (auto-link, similar_to, merge). Pick highest recall under bad-merge cap.
4. **§13.7 temporal-PPR semantics**: compare hard pre-filter vs soft weighting vs post-filter on the 5 point-in-time queries. Pick the variant that wins relevance under cost ceiling.
5. **§13.8 edge-weighting tuning**: τ ∈ {30d, 90d, 365d}. Watch out for the "5-year-stable-fact decays to zero" failure mode I flagged on the v0.3 review.
6. **Failure-mode catalog**: every gold-set miss is logged with a hypothesis (extraction error / ER fragmentation / predicate non-canonicalization / retrieval miss / drift query miss). Failure modes ranked by frequency become V1.5 work.

### Effort
- 5 days, but parallel-runnable across hyperparameters once the harness exists

### Success criteria
- A scoreboard exists with the chosen thresholds and the gold-set metrics
- Top 3 failure modes are documented with example episodes and proposed fixes

### Dependencies
- All previous critical-path phases

---

## V1 effort summary

| Phase | Effort |
|---|---|
| 0. Setup + eval harness | 5 d |
| 1. Data model + storage | 3 d |
| 2. Ingest hot path | 5 d |
| 3. ER Phase 1 | 3 d |
| 4. Predicate canonicalization | 2 d |
| 5. Claim merge + conflict detection | 4 d |
| 6. Retrieval pipeline | 6 d |
| 7. Drift queries | 2 d |
| 8. End-to-end testing + tuning | 5 d |
| **V1 total** | **35 d** |
| Buffer (~30%) | 10 d |
| **V1 realistic** | **~45 d / 9 weeks** |

That's one focused engineer-quarter. Two engineers in parallel could compress it to ~5 weeks if they pipeline (one builds storage + ingest, the other builds retrieval + eval).

---

## V1.5 — Background workers, ER Phases 2–3, predicate canonicalization offline

These come *after* V1 has metrics in hand. Each is independent and can be added once V1 is stable.

### V1.5.1 — ER Phase 2 (per-entity SIMILAR_TO linking)
- Worker: on entity create/update, compute SIMILAR_TO edges to top-k same-type candidates above the floor
- Effort: 2 d

### V1.5.2 — ER Phase 2 (periodic full-graph refresh with centroid-drift trigger)
- Daily job that refreshes only entities whose centroid has moved beyond a threshold since last refresh
- Effort: 3 d (the centroid-drift logic + sampling logic is non-trivial)

### V1.5.3 — ER Phase 3 (LLM merge proposer, auto-merge, queued ambiguous)
- Walk SIMILAR_TO clusters, package context, query LLM merge proposer, apply MERGED_INTO ops
- Decay unreinforced SIMILAR_TO edges
- Effort: 4 d

### V1.5.4 — Predicate canonicalization offline
- HDBSCAN clustering of unmapped raw predicates
- LLM-generated canonical predicates from substantive clusters
- Backfill claim assignments
- Tests for rewrite-cascade safety (don't thrash on borderline clusters)
- Effort: 3 d

### V1.5.5 — External resolver scaffolding
- A pluggable resolver interface (LLM agent, heuristic, manual review)
- An LLM resolver implementation with tools to fetch episodes and traverse the graph
- Effort: 4 d

### V1.5.6 — Materialized graph cache invalidation
- Move from "rebuild on every claim-write debounced" to incremental updates
- Effort: 3 d (worth a dedicated design doc first)

| V1.5 phase | Effort |
|---|---|
| 1.5.1–1.5.6 | 19 d |
| Buffer (~30%) | 6 d |
| **V1.5 total** | **~25 d / 5 weeks** |

---

## V2 — Multi-modal adapters, scale, hardening

### V2.1 — Multi-modal source adapters
- Code (AST → symbol/import/call claims), commit/PR (metadata claims), ticket (field claims), chat (speaker-turn-aware), log (embed-only)
- Effort: 8 d (each adapter is small; the work is the matrix)

### V2.2 — Production storage backend
- Migrate from SQLite to Neo4j or Memgraph
- pgvector or Qdrant for vector indices
- Object storage for full source bodies
- Effort: 6 d

### V2.3 — Background-worker orchestration
- Queue infrastructure (Redis-based or DB-backed)
- Worker scaling, observability, retries
- Effort: 4 d

### V2.4 — Performance and scale testing
- 1M-episode synthetic load
- Latency profiling
- Cost dashboard ($/1k episodes ingested, $/query)
- Effort: 5 d

### V2.5 — Domain-specific tunings (the post-research work)
- Per-source-type extractor budgeting and adaptive strategies
- Embedding-model selection (modality-specific)
- Concurrency model for hot-entity contention
- Effort: open-ended

| V2 phase | Effort |
|---|---|
| 2.1–2.4 | 23 d |
| Buffer (~30%) | 7 d |
| **V2 total (excl 2.5)** | **~30 d / 6 weeks** |

---

## Cumulative effort & rough release timeline

| Milestone | Cumulative effort | Calendar (1 engineer) |
|---|---:|---|
| V1 (working pilot) | 45 d | ~9 weeks |
| V1.5 (async ER + offline canon + resolver) | 70 d | ~14 weeks |
| V2 (production scale + multi-modal) | 100 d | ~20 weeks |
| V2.5 (research tunings) | open | open |

With two engineers in pipeline, divide by ~1.5 (not 2 — coordination overhead is real).

---

## Cross-cutting concerns

### Testing discipline
- Unit tests at every phase boundary
- The eval harness *is* the integration test — it runs end-to-end on the pilot corpus
- Pre-commit hook: must pass eval harness without regression in any metric (with a tolerance window)

### Observability
- Every ingest emits structured events: `episode.embedded`, `claim.extracted`, `entity.linked`, `claim.reinforced`, `conflict.detected`
- Every retrieval emits: `query.received`, `recall.candidates`, `recognition.surviving`, `ppr.seeds`, `response.assembled`
- Logs go to JSONL; can be tailed in dev, shipped to a structured-log backend in prod

### Documentation
- `v03/README.md` updated at each phase boundary
- `v03/docs/architecture.md` is the living version of v0.3.md; updates as design choices are made
- Every API has a docstring with example
- The eval harness output is its own docs page — explains every metric

### Dependencies (external)
- Python 3.11+
- SQLite 3.40+ (V1)
- sentence-transformers, ollama-py, openai, networkx, pytest
- Optional: chromadb (for Loom integration), neo4j-python-driver (V2)

---

## Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Eval gold-set is too small to differentiate hyperparameters | Med | High | Cap V1 ambition to "directionally correct" tuning; build paper-grade gold-set in V1.5 |
| LLM extractor cost > budget on pilot | Med | Med | Per-episode token cap; sample for tuning; switch to local Ollama if needed |
| ER fragmentation harms drift queries | High | High | Phase 8 explicitly tunes ER thresholds; V1.5 adds Phase 2/3 ER which fixes most |
| Materialized graph cache becomes stale | High | Med | V1 rebuilds on every write (slow but correct); V1.5 moves to incremental |
| Predicate canonicalization rewrite-cascade thrashes | Low | Med | V1 doesn't run offline canonicalization; V1.5 adds with cluster-stability checks |
| τ in edge-weighting decays stable facts to zero | Med | High | Phase 8 §13.8 explicitly tests τ ∈ {30d, 90d, 365d}; consider two-term decay if sweep fails |
| External resolver workload exceeds manual review capacity | Low (V1) | Low (V1) | V1 enforces a max-conflict cap; resolver stub fails loud if exceeded |
| Pilot corpus too small to show drift | Med | Low | Synthesize 5–10 contradicting follow-ups in Phase 0 to seed drift events |

---

## Open questions before V1 start

1. **Pilot corpus**: which exact Loom projects do we fold in? Probably `sparkeye` + 3–5 of the larger `agent-*` projects. Need to confirm and pick the conversation transcript boundary.
2. **LLM choice for extraction**: gpt-4o-mini for V1 (best quality / cost ratio) vs Ollama qwen3.5:27b for self-hosted. V1 default is gpt-4o-mini; flag in config.
3. **Storage**: SQLite for V1 is right. Confirm we don't need Neo4j/Memgraph until V2 (the bitemporal SQL is verbose but feasible at <10k episodes).
4. **Eval gold-set construction**: who builds it? Three days of focused hand-labeling. The owner of the gold-set effectively defines what V1 means by "works."
5. **Concurrency**: V1 is single-writer. When does this break? At V2 if multiple ingest streams run in parallel.

---

## What this plan deliberately omits

- **Multi-modal adapters** (V2.1)
- **Async worker orchestration** beyond a basic in-process queue
- **Production observability** beyond JSONL logs
- **Scaling to >10k episodes**
- **Distributed graph DB**
- **Fine-tuned classifier** for the conflict-detection step (revisit after V1; if Ollama judge is good enough, defer)

These are real but premature. Get V1 working first, measure, then prioritize.

---

## Recommended sequencing if 1 engineer-quarter is the budget

**Weeks 1–2**: Phase 0 (eval harness + gold-set). Don't rush. The gold-set is the foundation.

**Week 3**: Phase 1 (data model). Straightforward.

**Weeks 4–5**: Phases 2 + 3 (ingest hot path + ER Phase 1). The work is the LLM extractor prompt iteration.

**Week 6**: Phase 4 (predicate canon online) + Phase 5 (claim merge + conflict). These are mechanical given Phases 1–3.

**Weeks 7–8**: Phase 6 (retrieval pipeline). The biggest single piece.

**Week 9**: Phases 7 + 8 (drift queries + tuning). End-to-end measurement happens here.

**Output of Week 9**: a working v0.3 system on the pilot corpus, with a scoreboard, a documented architecture, and a ranked failure-mode catalog.

That's the V1 deliverable.

---

## Appendix A — V1-day actuals (2026-04-27)

Built and evaluated in a single day, deliberately scoped down to the
critical path:

### Stack delivered

- **Storage**: Neo4j 5.26 Community + GDS 2.13.4 plugin running locally
  (no Docker — extracted zip, Java 21 from Adoptium). Vector indexes on
  `Claim.subject_emb`, `Predicate.emb`, `Entity.emb`,
  `Episode.text_emb` (all 768-d, cosine similarity).
- **Embeddings**: `nomic-embed-text` via Ollama (768-d, in-process LRU
  cache).
- **Extraction**: `llama3.1:8b` via Ollama (~5–15 s/episode, returns
  clean JSON).  Note: `qwen3.5:27b` was the user-stated preference but
  consumed entire `num_predict` budget on internal reasoning — switching
  to a model with an explicit `think:false` toggle is a V1.5 follow-up.
- **Ingest hot path**: episode → text embedding → claim extraction →
  per-triple embedding → online cosine ER (τ=0.92) → online predicate
  canonicalization (τ=0.85) → Neo4j writes.
- **Conflict detection** (two-tier):
  - *Triple level*: structural rule (same canonical predicate, different
    object or polarity → supersession) + Ollama judge fallback.
  - *Episode level*: cosine on episode text embedding (≥0.85), then
    Ollama judge on the (premise, hypothesis) episode text pair. On a
    yes verdict we always write `(:Episode)-[:SUPERSEDES_EP]->(:Episode)`
    and lift to `(:Claim)-[:SUPERSEDES]->(:Claim)` where subject
    entities overlap.  This survives extraction failures on either side.
- **Retrieval (HippoRAG 2)**: vector recall (50) → LLM recognition
  rerank (relevance 0–10 per claim) → top-N seed entities → GDS
  Personalized PageRank over an entity-claim Cypher projection → final
  score = 0.4·recall + 0.3·recognition + 0.3·PPR. Active filter on by
  default (`invalidated_at IS NULL`); `include_superseded=True` returns
  the historical view.
- **Drift queries**: `claim_history_for_subject`,
  `supersession_lineage`, `active_claims_for_entity`,
  `episode_supersessions`, `graph_stats`.

### Pilot corpus

Switched from Loom (no large corpora available — Loom isn't yet used in
production volume) to the kernel V1 corpus (`drivers/net` 2023–2025)
already validated under the audit-listener pattern: 84 labeled revert
pairs across 14,409 commits.

### Numbers

End-to-end on the kernel V1 corpus (84 labeled revert pairs, drivers/net
2023–2025), three sweeps. Per-pair correct-target precision = "did
ingesting the revert produce a SUPERSEDES (claim-level) or
SUPERSEDES_EP (episode-level) edge pointing back at the labelled
original episode?":

| Config (gate, topk, fix)                    | per-pair | per-unique | edge precision | wall  |
| ------------------------------------------- | -------- | ---------- | -------------- | ----- |
| 0.85, 3 — early-return-on-empty-claims bug  | 14/84  (16.7%)| 14/83 (16.9%) | 23/61   (37.7%) | 298 s |
| 0.92, 3 — gate always runs                  | 42/84  (50.0%)| 42/83 (50.6%) | 52/156  (33.3%) | 301 s |
| **0.85, 3 — gate always runs**              | **51/84 (60.7%)** | **51/83 (61.4%)** | 68/239  (28.5%) | 405 s |

Audit-listener baseline on this same corpus (existing
`validate_audit_kernel_v1.py`, llama3.1:8b judge): **57/84 = 67.9%
per-pair, 52/55 = 94.5% per-unique-revert**. V1-day delivers ~6
percentage points below the per-pair baseline; per-unique trails further
because the audit listener collapses noise across pairs differently.

#### Diagnosis

- **Dominant bug**: `ingest_episode()` early-returned when claim
  extraction was empty, skipping the episode-level conflict gate.
  Revert messages frequently triggered empty extraction (the LLM
  declines to extract claims from negation-framed text). Fix:
  always run the gate. Lifted the score from 16.7% → 60.7%.
- **Remaining gap (60.7% → 67.9% baseline)**: at gate 0.85 the
  judge says yes to 312/314 candidates (99.4%). Most yeses are
  noise (171/239 = 71.5% of edges are FPs). The right candidate
  *is* in the top-3 retrieval set for most reverts, but the judge
  doesn't discriminate between true-revert and same-subsystem
  look-alikes. V1-full work: stricter judge prompt, per-claim
  subject overlap as a hard filter on episode-level supersession,
  or use SDR overlap (sparser than dense cosine) at the gate stage.

### End-to-end retrieval

Verified `smoke_retrieve.py` against the populated graph (168 episodes,
406 claims, 311 entities, 163 predicates, 179 claim-supersedes edges,
312 episode-supersedes edges):
- Vector recall over `claim_subject_vec` returns top-K active claims.
- LLM recognition (`llama3.1:8b`) reranks K candidates per query.
- GDS Personalized PageRank streams over an entity-claim Cypher
  projection seeded by recognition top-N entities.
- Final ranking blends recall + recognition + PPR.
- Drift queries (`claim_history_for_subject`, `supersession_lineage`,
  `episode_supersessions`) return correctly ordered bitemporal results.

Latency: ~4.7 s for the first query (cold GDS projection), ~0.5–0.7 s
subsequent (warm). Cold-start dominated by graph projection; V1-full
should reuse a cached projection.

### Deferred to V1-full (next 30–40 days)

- **Async ER Phase 2 + offline merge Phase 3** (V1-day uses online ER
  only).
- **Offline HDBSCAN predicate clustering** (V1-day uses online cosine
  merging).
- **Concurrency stress test** with k≥10 writers ingesting overlapping
  claims.
- **Multi-modal source adapters** beyond plain prose (PR/ticket/chat).
- **External resolver integration** (LLM-in-the-loop for ambiguous ER
  cases).
- **Production storage tier** (V1-day uses local Neo4j; production
  needs replication, backups, transaction-log archival).
- **Gold-set + labelling tool** for non-revert supersessions.
- **qwen3.5 thinking-budget knob** so we can use the user's preferred
  extractor without timing out.

### Files added

- `sdr-benchmark/experiments/v03/schema.py` — Cypher constraints,
  range/text indexes, vector indexes, connection helper.
- `sdr-benchmark/experiments/v03/embed.py` — Ollama
  `nomic-embed-text` client with LRU cache.
- `sdr-benchmark/experiments/v03/extract.py` — `llama3.1:8b` claim
  extractor (s, p, o, confidence, polarity).
- `sdr-benchmark/experiments/v03/ingest.py` — Ingestor + bitemporal
  Cypher.
- `sdr-benchmark/experiments/v03/conflict.py` — `StructuralPlusOllama`
  judge + `EpisodeOllamaJudge`.
- `sdr-benchmark/experiments/v03/retrieve.py` — `HippoRetriever`
  pipeline.
- `sdr-benchmark/experiments/v03/queries.py` — drift-query helpers.
- `sdr-benchmark/experiments/v03/eval_kernel_v1.py` — eval driver.
- `sdr-benchmark/experiments/v03/smoke_*.py` — smoke tests for ingest
  and retrieval.
- `v03_local/neo4j-community-5.26.0/` — local Neo4j install (gitignored).

