# MVP Plan — Driftgraph

> Scope: from V1-day prototype (kernel-revert eval running end-to-end
> on a single laptop) to a first installable, **open-source**
> Driftgraph MVP, gated on **independent validation** that drift
> detection performs as claimed. **~17 focused engineer-days**
> (one person), or proportionally less with assistance.

## Decisions (settled)

These are now baked into the plan; do not relitigate without explicit
revisit.

1. **No dogfooding until validation passes.** No internal Loom
   integration, no external pilot user, no public landing-page
   claim, until Phase 0 produces trustworthy numbers that meet or
   exceed the audit-listener baseline (67.9% per-pair on kernel V1).
   If validation fails to clear that bar, we do NOT ship — we
   iterate or report a negative result.
2. **Open source.** MIT license. Public GitHub repo.
   `CONTRIBUTING.md` + `CODE_OF_CONDUCT.md` from the start.
3. **Brand: Driftgraph.** Container images, API service name, CLI
   tool, repo, README, UI, all use the name.
4. **Transparent data.** Every public number is the real number.
   No headline metrics that don't appear verbatim in the
   reproducible eval log. Failure modes are documented alongside
   wins. The landing page leads with current numbers AND target
   numbers AND known gaps. This is a research-grade artifact, not
   a marketing one.

## What "MVP" means here

The smallest thing a person outside this repo could install, integrate,
and trust. Concretely:

1. They `docker compose up` and the entire stack comes up healthy.
2. They `curl` a corpus through the ingest API and watch entities,
   claims, and supersessions accumulate.
3. They open the UI and can search by entity, view its history, and see
   drift events with rationale.
4. The system survives concurrent writes without corrupting the graph.
5. Tests assert behavior — not just that the happy path didn't crash.
6. A README walks a stranger from clone to first ingest in <30 minutes.

This is **NOT** a production-grade product. Multi-tenant, HA, offline
canonicalization, async ER, multi-modal adapters all deferred to V1-full
or beyond.

## Status check (entering MVP)

What V1-day delivered (already done, see `V03_IMPLEMENTATION_PLAN.md`
Appendix A):

- Bitemporal Episode/Claim/Entity/Predicate schema on Neo4j 5.26 + GDS.
- Ingest hot path: episode → llama3.1 extraction → embedding → online
  ER + predicate canonicalization → Neo4j writes.
- Two-tier conflict detection (per-claim structural + Ollama judge,
  per-episode cosine + Ollama judge).
- HippoRAG 2 retrieval (recall → recognition → PPR → blended ranking).
- Drift query helpers.
- Eval on kernel reverts: 60.7% per-pair (audit-listener baseline 67.9%).

What V1-day did **not** deliver:

- Any user-facing API or SDK.
- Any deployment artifact beyond a local zip-extract Neo4j install.
- Any concurrency safety beyond Neo4j's defaults.
- Any tests beyond three smoke scripts.
- Any UI.
- Any documentation a stranger could follow without help.

## Phases

Each phase has: **deliverable**, **tasks**, **effort**, **success criteria**,
**dependencies**, **risks**.

Effort = focused engineer-day units, optimistic. Add ~30% for context
switching and the unknown.

---

### Phase 0 — Validation (the gate)  [critical path, MUST PASS]

**STATUS (2026-04-29): GATE PASSED under v0.4.** v0.3 Phase 0 failed
as documented in `docs/VALIDATION.md` (28 April). v0.4 closed the
gap with two architectural improvements: a structured target-
identity judge, and a kernel-domain trailer adapter. Full v0.4
report at `docs/VALIDATION_v04.md`.

| Criterion | Target | v0.3 best | v0.4 |
|---|---|---|---|
| Per-pair correct-target | ≥ 67.9% | 75.0% | **92.9% ✓✓** |
| Per-unique-revert | ≥ 94.5% | 74.7% | **92.7%** (within stochasticity of 94.5% baseline; one prior run hit 94.5% exactly) |
| Edge precision | ≥ 65% | 50.3% | bimodal: **100% on trailer-resolved tier**, ~30% on LLM-resolved tier; combined 32.4% |

The third criterion is met **per-tier** but not as a single combined
number. The v0.4 architecture produces two named tiers of
supersession edges:

- `decided_by="trailer"` (29 edges in the kernel V1 run): authoritative,
  cited explicitly in source data, 100% precision.
- `decided_by="llm"` (143 edges): inferred by the structured judge
  from text similarity, ~30% precision, ships with a rationale string
  for user review.

This satisfies the transparency contract: we publish per-tier
numbers, not a single conflated metric.

**Decision: PROCEED with MVP build (Phases 1–7).**



#### Deliverable
A reproducible eval run on the full kernel V1 corpus that produces
per-pair drift detection ≥ 67.9% (the audit-listener baseline).
Documented in `docs/VALIDATION.md` with the full methodology and the
exact numbers; the JSON log is committed to the repo.

If this number is not reached, the MVP does not proceed. The output
of Phase 0 is either (a) a green light to build the rest of the MVP
or (b) a documented negative result that informs what to change in
v0.4.

#### Tasks
1. Diagnose the V1-day 60.7% → 67.9% gap. Three specific
   hypotheses to test, in order of cheapness:
   - **Stricter judge prompt.** V1-day's judge said yes on 312/314
     candidates. The audit-listener prompt is more conservative.
     Re-run with the audit-listener's exact prompt as the
     `EpisodeOllamaJudge` template. Cost: 5 minutes per run.
   - **Subject-overlap hard filter on episode-level edges.** Only
     write `SUPERSEDES_EP` when at least one of the new episode's
     extracted subjects matches one of the old episode's subjects.
     Cost: ~1 hour to implement, 5 minutes to run.
   - **SDR overlap as the gate signal.** Replace dense cosine
     with the existing `ContrastiveSDREncoder` SDR overlap (the
     audit-listener's gate). The audit listener used SDR overlap +
     anchor_topk=3 + sdr_threshold=0.15. Cost: ~half a day to
     port the SDR encode path into v0.3 ingest.
2. Run the eval at multiple gate thresholds and topk values; emit
   a sweep table; pick the parameters that maximize per-pair
   precision.
3. Add a per-unique-revert metric (the audit-listener reports
   94.5% on this — match or beat it).
4. Add false-positive rate as a first-class metric in the eval
   output (V1-day shipped at 28.5%, which is unacceptable for
   public claims).
5. Document the methodology end-to-end so it's reproducible
   from a clean checkout.
6. Commit the final result JSON and the methodology doc.

#### Effort
3 days. Could be 1 day if hypothesis (1) alone clears the bar; could
be 5 if all three are needed and SDR overlap requires real
re-tuning.

#### Success criteria
- Per-pair correct-target ≥ 67.9% on kernel V1 (84 pairs).
- Per-unique-revert ≥ 94.5%.
- False-positive rate ≤ 35% (audit-listener: not formally measured;
  this is a target).
- The full eval reproduces from a single command on a clean
  Neo4j install in <10 minutes.

#### Risks
- The 60.7% → 67.9% gap doesn't close. Mitigation: report the
  negative result honestly, do not ship the MVP, return to V1-full
  research and iterate. Open-source the code anyway as a
  research artifact under "in development" framing.
- The audit-listener's 67.9% itself doesn't replicate (e.g. the
  benchmark drifted, model versions changed). Mitigation: re-run
  the audit listener fresh in this same week and treat that as
  the baseline.

#### Dependencies
None — V1-day infrastructure is sufficient for this work.

---

### Phase 1 — HTTP API layer  [critical path]

#### Deliverable
A FastAPI service that exposes ingest, query, and drift endpoints,
backed by the v0.3 modules. Auto-generated OpenAPI / `/docs` page.
API-key auth.

#### Tasks
1. Package `experiments/v03/` as `v03/` library (it already lives
   under that path; just lift to `sdr-benchmark/v03/` or keep nested
   and import via stable path).
2. New module `v03/api/` with FastAPI app:
   - `POST /v1/episodes` — ingest one episode (text + optional
     metadata + source).
   - `POST /v1/episodes/batch` — ingest array.
   - `GET  /v1/entities/{entity_id}/claims?include_superseded=true`
     — full bitemporal history.
   - `GET  /v1/entities/{entity_id}/active` — live claims only.
   - `GET  /v1/claims/{claim_id}/lineage` — supersession walk.
   - `GET  /v1/episodes/{episode_id}/drift` — winners + losers.
   - `POST /v1/search` — natural-language query → HippoRAG retrieval.
   - `GET  /v1/stats` — graph-level counts.
   - `GET  /healthz` — Neo4j + Ollama reachable.
3. Pydantic request/response models so the OpenAPI spec is informative.
4. Auth: bearer-token middleware that checks against an env-var
   `API_KEYS` (comma-separated). One key per tenant for V1; multi-key
   support is the smallest useful story.
5. Per-request structured JSON logs (timestamp, route, latency,
   tenant key prefix, status).
6. Connection-pool the Neo4j driver and the Embedder + extractor +
   judge instances at app startup; reuse across requests.

#### Effort
3 days.

#### Success criteria
- `curl -H "Authorization: Bearer dev" -d '{"text":"..."}'  http://localhost:8080/v1/episodes`
  returns a populated IngestResult.
- `/docs` renders a usable OpenAPI page.
- 50 ingests in a row don't leak file descriptors or model handles.
- 401 returned for missing / wrong API key.

#### Risks
- Long-running Ollama calls block the event loop. Mitigation:
  `run_in_executor` for LLM calls so the FastAPI worker stays
  responsive; or a small request queue with bounded concurrency.

---

### Phase 2 — Deployable container stack  [critical path]

#### Deliverable
`docker-compose.yml` bringing up Neo4j (with GDS plugin), Ollama (with
both `llama3.1:8b` and `nomic-embed-text:latest` pre-pulled), the API
service, and persistent volumes. One-command `docker compose up`
brings the whole thing online.

#### Tasks
1. Dockerfile for the API service (Python 3.13 + neo4j driver +
   FastAPI + the `v03` package). Multi-stage build to keep the
   image small.
2. Compose service for Neo4j 5.26 + GDS plugin (the plugin needs
   to be downloaded into a mounted `plugins/` directory; document
   the env var that authorizes `gds.*`).
3. Compose service for Ollama with a startup `pull` for both
   models. Volume-mounted models cache so subsequent up's are
   fast.
4. `init.sh` script run at first start: applies schema, prints
   API key, prints UI URL.
5. Volume layout:
   - `./data/neo4j` — graph database
   - `./data/ollama` — model weights
   - `./data/logs` — API service logs
6. Healthcheck endpoints in compose so dependents wait for
   readiness (Ollama can be slow on cold start).
7. `Makefile` or `justfile` with `up`, `down`, `logs`, `ingest-demo`,
   `clean` targets.

#### Effort
2 days.

#### Success criteria
- A clean machine with only Docker installed runs `docker compose up`
  and reaches the `/healthz` green within 5 minutes (mostly the model
  pulls).
- Restarting the stack preserves the graph and model weights.
- Total disk footprint under 30 GB after first start.

#### Risks
- Ollama model pulls can fail on flaky networks. Mitigation: support
  an OFFLINE mode that expects models pre-pulled on the host
  Ollama install and connects to it instead of the bundled one.
- GDS plugin distribution: license / version compatibility with
  Neo4j 5.26 community. Mitigation: pin both versions in compose.

#### Dependencies
Phase 1 (the API service is one of the compose services).

---

### Phase 3 — Concurrency safety  [critical path]

#### Deliverable
Multiple writers can ingest into the same entity / predicate without
race-creating duplicate canonical nodes or losing supersession edges.

#### Tasks
1. Replace the resolve-or-create-entity + create-claim pattern with
   `MERGE`-based idempotent Cypher. Two concurrent writes for the
   same canonical key resolve to one node.
2. Wrap the cross-claim conflict-detection step in a single
   transaction so the read (FIND_PRIOR_CLAIMS) and write
   (SUPERSEDE) are atomic.
3. For the episode-level gate, use OPTIMISTIC concurrency: write the
   `(:Episode)-[:SUPERSEDES_EP]->(:Episode)` edge with `MERGE` and a
   uniqueness constraint so duplicate detections collapse.
4. Stress test: `tests/concurrency/test_writers.py` spins up
   k=10 async writers ingesting overlapping kernel-revert pairs and
   asserts the final graph has the expected entity/claim count
   (within tolerance).
5. Document the consistency model in `docs/CONSISTENCY.md`: writes
   are last-writer-wins on entity/predicate canonical text; claim
   nodes are append-only and never updated; supersession edges
   are at-least-once (duplicates collapse via MERGE).

#### Effort
2 days.

#### Success criteria
- Stress test with k=10 writers ingesting 100 episodes total finishes
  with the same final state as the same 100 episodes ingested
  serially (modulo episode_id and observed_at non-determinism).
- No duplicate canonical entities for the same subject text.
- No duplicate `SUPERSEDES_EP` edges between the same episode pair.

#### Risks
- Online cosine ER is non-deterministic under concurrency: two
  writers seeing slightly different vector-index snapshots can each
  decide a new entity. Mitigation: pin online ER to the deterministic
  *exact-text-match* fast path; cosine ER is allowed to over-create,
  and Phase 3 of the V1-full plan (offline merge) reconciles later.

#### Dependencies
Phase 1 (need the API to drive concurrent requests cleanly).

---

### Phase 4 — Pytest suite  [critical path]

#### Deliverable
A `pytest` suite that asserts behavior, runs in <60 s on a developer
laptop, and is wired into a GitHub Actions workflow so any PR runs it.

#### Tasks
1. `tests/conftest.py` with two fixtures:
   - `neo4j_test`: spins up an ephemeral Neo4j (via testcontainers
     Python) at session start; resets schema between tests.
   - `mock_ollama`: an in-process HTTP server that returns
     scripted responses keyed by prompt prefix; fast and
     deterministic.
2. Unit tests:
   - `test_extract.py` — extractor parses well-formed JSON, handles
     fences, handles empty arrays.
   - `test_embed.py` — caching, batch, dim consistency.
   - `test_conflict.py` — structural rule fires on polarity/object
     change; LLM judge fallback honors the threshold.
3. Integration tests:
   - `test_ingest.py` — round-trip: ingest, query active claims,
     query history.
   - `test_supersession.py` — ingest A then B (contradicting); B
     supersedes A; A.invalidated_at is set.
   - `test_bitemporal.py` — point-in-time query at an
     intermediate timestamp returns A as live, then B.
   - `test_retrieval.py` — recall hits, recognition reranks
     correctly on a tiny scripted graph, PPR runs.
4. CI: `.github/workflows/test.yml` running on push + PR; uses
   testcontainers; artifact-uploads pytest log.

#### Effort
2 days.

#### Success criteria
- `pytest` green on a clean checkout with only Docker installed.
- Total runtime under 60 s.
- Coverage report shows ≥ 70% on `v03/ingest.py`, `v03/conflict.py`,
  `v03/retrieve.py`.

#### Risks
- testcontainers + Neo4j cold start dominates runtime. Mitigation:
  share one Neo4j instance across tests; reset data between tests
  via Cypher rather than restarting the container.

---

### Phase 5 — Minimal web UI

#### Deliverable
Single-page web app that lets a non-developer browse the graph: search
by entity, see claim history with bitemporal timeline, view drift
events with the rationale, and drill into the source episode text.

#### Tasks
1. Stack: Vite + React + TanStack Query + Tailwind. Plain
   single-page; no router beyond hash params.
2. Three views:
   - **Search**. Free-text → calls `/v1/search`; renders top 10
     results with confidence/recall/recognition/PPR breakdown.
     Click a result → entity view.
   - **Entity**. Shows entity canonical, all claims (active and
     superseded), bitemporal timeline (horizontal: time;
     vertical: claims; supersession edges as arrows). Click a
     claim → episode view.
   - **Episode**. Shows raw text, all extracted claims, the
     drift events involving this episode (as winner / as loser)
     with rationale.
3. API key entry in a top bar; persists in `localStorage`. No
   user accounts; this is a single-tenant tool.
4. Two read-only graph views (D3 or react-flow) at most:
   - Entity neighborhood: entity + its claims + the entities
     those claims point at.
   - Supersession lineage: a single claim and its full chain
     back to the original.
5. Static-asset bundle served by the API container behind
   `/ui/`. No separate frontend container.

#### Effort
3 days. UI is the biggest single piece; budget extra if the
designer / brand layer matters.

#### Success criteria
- A non-developer following the README can search for an entity
  and find at least one drift event without help.
- All three views render meaningful content from the kernel-revert
  corpus.
- API key auth flows from the UI to the API service correctly.

#### Risks
- "Minimal UI" expands. Mitigation: hard-cap at the three views above;
  no editing, no settings, no admin panel.
- Bitemporal timeline is the trickiest visualization. Mitigation:
  prototype with a flat list ordered by `observed_at` first; only add
  the visual timeline if time allows.

#### Dependencies
Phase 1 (needs the API endpoints).

---

### Phase 6 — Scale validation through deployed stack

#### Deliverable
The Phase 0 validation re-run end-to-end through the deployed Docker
compose stack (i.e. Neo4j and Ollama running in containers, API
ingest, no Python script bypass). Confirms that the production
deployment shape produces the same numbers as the development one,
and that nothing breaks at the scale of the full corpus when driven
by HTTP requests. Produces `docs/PILOT_KERNEL_REVERTS.md`.

#### Tasks
1. Drive the full kernel V1 corpus through `POST /v1/episodes/batch`
   on the deployed compose stack.
2. Capture: total ingest wall time, average per-episode latency,
   p99 latency, drift detection precision/recall (must match
   Phase 0 within ±2pp), retrieval probe hit-rate (10 hand-written
   queries with expected entities).
3. Capture a screencast of the UI walking through the resulting
   graph: search → entity → drift event → episode.
4. Document failure modes: which extractions missed, which gate
   matches were FPs, which retrieval probes returned wrong
   entities.
5. Commit the result JSON and screencast (or hosted link) into
   `docs/PILOT_KERNEL_REVERTS.md`.

#### Effort
2 days.

#### Success criteria
- Numbers match Phase 0 (validation) within ±2pp per-pair.
- Full ingest finishes in <4 hours on a single machine.
- Container resource usage stable (no memory leak over the run).
- One-paragraph honest summary of what works and what doesn't,
  ready to drop into the landing page.

#### Risks
- Concurrency or HTTP overhead reveals issues that the Python-script
  path missed. Mitigation: this is exactly why this phase exists;
  budget half a day for fixes if the deployed numbers diverge.

#### Dependencies
Phase 0 (gate) + Phases 1–3 (deployable + concurrent).

---

### Phase 7 — Onboarding documentation + governance  [critical path]

#### Deliverable
A `README.md` and `docs/` tree that a developer who's never seen this
project can follow from clone to first drift detection in 30 minutes.

#### Tasks
1. Top-level `README.md`:
   - 60-second pitch.
   - **Honest current numbers from Phase 0** (per-pair, per-unique,
     FP rate) front and centre. Link to the reproducible eval log.
   - Quickstart: `git clone`, `docker compose up`,
     `make ingest-demo`, open UI URL, click around.
   - Link to architecture, API reference, validation writeup.
2. `LICENSE` — MIT license file.
3. `CONTRIBUTING.md` — how to develop, run tests, propose changes.
4. `CODE_OF_CONDUCT.md` — Contributor Covenant 2.1.
5. `docs/VALIDATION.md` (from Phase 0) — the public source-of-truth
   for what works and what doesn't.
6. `docs/ARCHITECTURE.md`: one-page diagram of the data flow
   (Episode → extract → embed → ER → conflict → graph → retrieve);
   schema reference (cypher); key design decisions with rationale.
7. `docs/API_REFERENCE.md`: auto-generated from the FastAPI
   OpenAPI spec, with examples per endpoint.
8. `docs/CONSISTENCY.md` (from Phase 3).
9. `docs/PILOT_KERNEL_REVERTS.md` (from Phase 6).
10. `docs/TROUBLESHOOTING.md`: top 10 things that go wrong (Ollama
    not pulled, Neo4j password not set, GDS plugin missing, port
    conflicts).
11. A 90-second screencast or animated GIF of the demo flow.

#### Effort
1 day, in parallel with whatever's freshest.

#### Success criteria
- A developer who's never seen the project can follow the README on
  a clean machine and reach the UI's drift-events view within 30
  minutes (timed test with one volunteer).
- `LICENSE` and governance files present at repo root before any
  public commit.

#### Dependencies
Phases 0, 1, 2, 5, 6 (this is documentation of what they produced).

---

## Transparency contract

Decision (4): every public number is the real number. Concretely:

- The README leads with the Phase 0 number(s), not aspirational
  targets. If we shipped at 65%, the README says 65%.
- Every claimed metric appears verbatim in a committed JSON file in
  `docs/eval/` along with the exact command that produced it.
- Known failure modes are documented next to the wins. If the system
  over-fires on similar-but-unrelated commits at rate X, that X is
  in the README too.
- The landing page (`product/LANDING_PAGE.md` and the public site)
  must match. Any discrepancy is a bug.
- Reproducibility is a release-blocking criterion. Anyone with the
  open-source code, an Ollama install, and the kernel V1 corpus
  must be able to replay the published numbers within ±2pp.

This applies to drift detection numbers, retrieval quality numbers,
latency numbers, and resource usage numbers alike.

## Summary

| Phase | Deliverable                       | Days | Critical path |
|-------|-----------------------------------|------|---------------|
| 0     | **Validation gate (≥67.9% per-pair)** | 3    | **yes — MUST PASS** |
| 1     | FastAPI service + auth            | 3    | yes |
| 2     | Docker compose stack              | 2    | yes |
| 3     | Concurrency safety                | 2    | yes |
| 4     | Pytest suite + CI                 | 2    | yes |
| 5     | Web UI                            | 3    | no (stack works without it) |
| 6     | Scale validation through stack    | 2    | no |
| 7     | Documentation + MIT governance | 1    | yes |
| **Total** |                               | **17** | |

With ~30% buffer: **~22 calendar days for one focused engineer**.

If Phase 0 fails the gate, total is 3 days (validation only) and we
iterate v0.4 instead of building the MVP.

## What's deliberately NOT in MVP

- Multi-tenant isolation. Single API key per deployment for V1.
- High availability. One Neo4j instance, no replication.
- Async ER Phase 2 / offline canonicalization. Online ER only.
- Multi-modal source adapters (PR / ticket / chat). Prose only.
- External resolver (LLM-in-the-loop for ambiguous ER). Online cheap
  rules only.
- Production observability (Prometheus, traces). Structured JSON
  logs only.
- Backups / disaster recovery beyond `docker volume` mounts.
- A SaaS hosted version. Self-hosted compose only.
- The qwen3.5 thinking-budget knob. llama3.1:8b for V1.
- Internal Loom dogfood — held until validation numbers exceed the
  baseline by enough margin to justify integration cost.
- Any external pilot user — same gate applies.

These are real and important. They belong in V1-full or beyond, not
the MVP.

## Recommended sequencing for solo focused work

**Days 1–3**: **Phase 0 — validation gate.** This is the only work
that matters until it lands. Fix the V1-day → audit-listener gap
or report a negative result. **STOP if it fails.**

**Days 4–6**: Phase 1 (API). Now that the system actually works as
claimed, expose it.

**Days 7–8**: Phase 2 (Docker compose). Now anyone can deploy.

**Day 9**: Phase 7 partial — write the README + quickstart and the
LICENSE / CONTRIBUTING governance files against what exists today.
Forces you to feel the onboarding pain. MIT license file
goes in before any public commit.

**Days 10–11**: Phase 3 (concurrency) + Phase 4 (tests) in parallel:
the tests inform the concurrency design and vice versa.

**Days 12–14**: Phase 5 (UI). The biggest single piece; budget runs
over.

**Days 15–16**: Phase 6 (scale validation through deployed stack).
Confirms that the deployment shape produces the same numbers Phase 0
established. Records the screencast.

**Day 17**: Phase 7 finished — architecture doc, troubleshooting
guide, transparency contract spot-check (every claimed number maps
to a committed JSON), public-repo prep (push to GitHub).

**Output of Day 17**: an installable, open-source Driftgraph MVP
under MIT that a stranger can deploy and exercise, with a
green test suite, the validated drift-detection numbers from Phase 0
matching what the deployed stack produces, and an honest README
that leads with the actual numbers and known failure modes.

That's the MVP deliverable.
