# Driftgraph Discord-overlay prototype roadmap

This is the single source of truth for the chat-overlay prototype's
milestones. Updated as work lands; phase numbering is stable so the
bot's logs and other docs can reference "Phase 4" forever.

For the detailed milestone breakdown of each phase — every shippable
checkpoint, every pre-work decision — see `milestones.md` next to
this file. The roadmap captures *what* and *why*; the milestones
doc captures *how*.

The prototype's purpose: prove that a real-time conversation in
Discord, ingested through Driftgraph, can act as a project's
working-memory layer alongside a structured GitHub repo source of
truth — surfacing both contradictions and relevance proactively.

## Status legend

- ✅ **Shipped** — code merged, running in the live demo
- 🚧 **In progress** — active development
- 📋 **Planned** — agreed scope, not started
- 💭 **Discussed** — on the radar, not committed
- ⏰ **Calendar item** — time-bound work that has to happen by a date

---

## Phase 0 — Multi-project routing ✅ (2026-05-02)

- Neo4j Enterprise 5.26.25 installed at `v03_local/neo4j-enterprise-5.26.25/`, 30-day evaluation license accepted
- One `:Database` per project (`driftgraph`, `sparkeye`) — full isolation, one Bolt connection
- `projects.yaml` is the routing table: `(guild_id, channel_id) → project → neo4j_database`
- `projects.py` loader validates no two projects can claim the same `(guild, channel)` pair (fail-loud)
- `Ingestor.__init__` now takes a `database=` kwarg; new `Ingestor.session()` helper wraps `driver.session(database=...)`
- `init_schema` / `drop_all` / `reset_schema` accept `database=` for the same reason
- Bot is one process / one Caspar token / many isolated graphs

**Rationale:** The chat overlay needs to support multiple parallel
projects (sparkeye, future ones) without their claims polluting each
other. Neo4j Enterprise multi-database is the cleanest mechanism —
real isolation, one server, one driver. Doing this BEFORE adding more
projects means we never have to migrate data out of a shared graph
later.

---

## Phase 1 — @mention answering ✅ (2026-05-02)

- New module `answer.py` with `AnswerEngine` (one per project)
- When the bot is `@-mentioned`, embeds the question, vector-searches `claim_subject_vec` and `episode_text_vec` in the project's database, pulls last few conversation turns, feeds it all to llama3.1:8b
- Plain-text reply (alerts stay as embeds — keeps two notification styles visually distinct)
- If recall finds nothing, the reply appends an honest "_nothing matched_" footer instead of letting the LLM hallucinate
- The mention message itself still ingests through the normal pipeline so its claims get checked for drift

**Rationale:** Without an answer path, the bot was silent on
non-contradictions. Users would type `@caspar what's the roadmap`
and get nothing — the wrong default for a chat assistant. The graph
+ a small LLM is enough for direct Q&A; we don't need a bigger model.
Reusing the same llama3.1:8b avoids loading a second model into RAM.

---

## Phase 2 — Source-of-truth ingest (manual) ✅ (2026-05-02)

- Script `ingest_sparkeye_repo.py` pulls `README.md`, `PLAN.md`, `REQUIREMENTS.md`, `TEST_SPEC.md`, `docs/{architecture,features-and-integrations,roadmap}.md` via `gh api`
- Chunks each by H2 heading, sub-chunks by paragraph if a section exceeds 900 chars (mxbai-embed-large 512-token cap)
- Each chunk → one `:Episode` with `kind="authoritative"`, `source="sparkeye_repo_<file>"`, deterministic `episode_id` from `sha1(repo, file, slug, blob_sha)` for idempotent re-runs
- 220 sections ingested cleanly into the `sparkeye` database

**Rationale:** Drift detection is meaningless without a source of
truth to drift *against*. The repo is that source. Manual ingest is
the simplest way to load it — automating it (Phase 6) requires more
infra and is a separate concern.

---

## Phase 3 — `/sync` slash command ✅ (2026-05-02)

- `/sync` slash command in the bot, available in every routed channel
- Re-uses `prepare_sections()` + `run_ingest()` from the manual script (refactored into a reusable function)
- Posts deferred response, edits with progress every ~4s while ingesting, posts final summary as a fresh channel message (avoids the 15-min interaction-token expiry)
- Per-project `asyncio.Lock` prevents concurrent syncs of the same repo
- Idempotent — already-current sections skip in milliseconds via `episode_id` check

**Rationale:** Manual `python ingest_sparkeye_repo.py` from a terminal
breaks the demo flow. `/sync` from inside Discord lets the demo
operator re-pull the repo without leaving chat. Because ingest is
idempotent, you can run it as often as you like with no harm.

---

## Phase 4 — Layer 1: proactive relevance FYI ✅ (2026-05-02)

- New module `relevance.py` with `RelevanceFinder` (one per project)
- After ingest, vector-search `episode_text_vec` filtered to repo episodes (`source STARTS WITH 'sparkeye_repo_'`)
- If top match score ≥ `RELEVANCE_TAU` (default 0.65) AND that episode hasn't been cited in this channel in the last 30 minutes → post a 📚 FYI message linking the GitHub anchor + a short excerpt
- Suppress FYI when an alert ALREADY fired for this message (alert is louder, redundant FYI is noise)
- Suppress FYI when the bot was @-mentioned (the answer covers it)
- Per-channel cooldown deque keyed on `episode_id` so we don't re-cite the same section repeatedly
- New env knobs in `.env.example`: `RELEVANCE_TAU`, `RELEVANCE_COOLDOWN_MIN`, `RELEVANCE_ENABLED`

**Rationale:** The current bot is silent unless contradicting prior
chat. That's too sparse — most conversations talk *around* documented
decisions without ever directly contradicting them, so users get no
benefit from the source-of-truth ingest. Per-message vector recall is
free (we already compute the embedding for the topic-window gate),
so the cost of adding this is a single Cypher query per message.

The risk is noise. If the FYI fires every message, users tune it
out. The cooldown + score threshold + suppress-on-alert/mention is
all about throttling — better to be a quieter signal than a noisy
one. We can lower `RELEVANCE_TAU` later if signal is too weak.

**Acceptance criteria:**
- Send "the project plan covers the watchdog in PLAN.md §4" → bot posts a 📚 reply with the GitHub anchor link
- Send the same message twice in 30 min → second one does NOT re-fire
- @-mention with same content → answer is the only response (no duplicate FYI)
- Trigger a contradiction → only the ⚠️ alert fires (no concurrent FYI)

---

## Phase 5 — Layer 2: conversation aboutness summary ✅ (2026-05-03)

- New module `aboutness.py` with `extract_topics()`, `find_repo_matches()`, `build_aboutness_embed()`
- Hybrid trigger: fire when **either** condition is first met — `LAYER2_TRIGGER_MSGS=8` admitted messages OR `LAYER2_TRIGGER_IDLE_S=180s` idle with ≥3 messages in the conversation
- Background `_aboutness_loop` task started in `setup_hook`; scans every `LAYER2_LOOP_INTERVAL_S=30s`
- Per-conversation state (`_conv_summary_state`) keyed on `conv_id` — the existing 30-min sliding-window rollover means each conversation gets at most one 🧭
- Topic extraction: llama3.1:8b prompt asks for ≤3 noun-phrase topics, one per line, or `NONE` for chitchat → no fire
- Per-topic vector recall against `episode_text_vec` filtered to the project's repo episodes (`source STARTS WITH '<project>_repo_'`)
- Violet (`0x7B61FF`) 🧭 embed with one field per matched topic, GitHub anchor links, footer naming the trigger reason (`8-msg-counter` / `190s-idle`)
- Skip silently when no topics extracted, when extractor returns NONE, or when no topic matches the repo above τ — silence is the correct outcome
- Env knobs: `LAYER2_ENABLED`, `LAYER2_TRIGGER_MSGS`, `LAYER2_TRIGGER_IDLE_S`, `LAYER2_TAU` (default 0.55), `LAYER2_LOOP_INTERVAL_S`

**Rationale:** Layer 1 is reactive (per-message). Layer 2 catches
themes Layer 1 misses because no single message scored high enough
alone. The hybrid trigger covers both fast-paced chat (counter
fires before idle) and slow async chat (idle fires before counter).
Pivot-detection (sudden centroid-cosine drop on topic-window) is
parked — likely a refinement once we have a few weeks of fire-rate
data on the hybrid.

---

## Phase 6 — GitHub Action for auto-sync 🚧 (in progress, 2026-05-03)

- Workflow YAML at `product/discord_demo/artifacts/sparkeye-driftgraph-ingest.yml`, ready to install in the **sparkeye** repo at `.github/workflows/driftgraph-ingest.yml`
- Triggers on push to `main` for any `**.md` change
- Runs on a **self-hosted Windows runner** registered to `jsuppe/sparkeye` — runner does outbound HTTPS only, no public reachability needed
- Runner invokes the prototype's `ingest_sparkeye_repo.py --quiet --commit <sha> --summary-webhook <URL>` directly. The script is idempotent — already-current sections skip in milliseconds
- 🔄 summary posts to a project-specific Discord webhook configured in repo Secrets as `DRIFTGRAPH_DISCORD_WEBHOOK`
- Setup doc at `docs/auto-sync.md` covers runner registration, webhook creation, secret config, PR merge, and verification
- Ingest script extended with three new flags: `--quiet`, `--commit <sha>` (recorded in episode metadata as `triggering_commit`), `--summary-webhook <URL>`

**Status:** Workflow YAML + ingest-script extensions shipped. PR-creation
is blocked because the local `gh` token doesn't have the `workflow`
scope (GitHub requires it to write under `.github/workflows/`).
Resolution: either run `gh auth refresh -s workflow` and re-run the PR
creation, or paste the YAML manually via the GitHub web UI. See
`docs/auto-sync.md` step 4 and milestones M6.6.

**Rationale:** Eliminates the manual `/sync` step and keeps the graph
within seconds of HEAD. Self-hosted runner avoids needing a
public-reachable webhook on the bot's machine, which would require
cloudflared / port-forward / dynamic DNS infrastructure. Tradeoff:
one Windows-service runner to keep up.

---

## Phase 7 — Multi-project `/sync` 📋

- Move per-project `(repo, files)` config from hardcoded constants in `ingest_sparkeye_repo.py` into `projects.yaml`
- New fields: `github_repo: jsuppe/sparkeye`, `github_files: [...]`
- `/sync` works for any project that has these fields populated
- Drop the project-name hardcode in `_handle_sync`

**Rationale:** Right now `/sync` only works in `#sparkeye-demo`
because the file list is sparkeye-specific. As soon as a second
project lands, this needs generalizing. Cheap to do — postponed only
because we have one project today. Note: `github_repo` already lives
in `projects.yaml` as of Phase 8 (consumed by `/decide`); Phase 7 is
just adding `github_files` and removing the `_handle_sync` hardcode.

---

## Phase 8 — Chat-to-spec promotion (`/decide`) ✅ (2026-05-02)

- New slash command `/decide title: <text> rationale: <text>`
- Permissions: per-project `decide_authors` allowlist of Discord usernames in `projects.yaml`. Empty list = nobody can decide. Sparkeye seeded with `klathzazt`.
- Required fields validated server-side (empty title or rationale → ephemeral rejection with reason)
- Pulls last ~6 turns from this conversation's in-memory context (`_conv_recent[conv_id]`), summarizes via llama3.1:8b into 3 bullets — that becomes the ADR's "Discussion log" section
- Opens a PR against the project's `github_repo` (sparkeye → `jsuppe/sparkeye`) creating `docs/decisions/NNNN-<slug>.md` with the standard ADR shape (status / date / proposer / decision / rationale / discussion log / status history)
- Uses `gh api` end-to-end — no local clone of the target repo. Path: get base SHA → create branch → PUT file (auto-commits on the branch) → POST pull request
- ADR numbering is "first unused 4-digit slot starting at 1" — survives gaps
- Branch name includes a timestamp so retries with the same title don't collide
- New module `decide.py` (PR-creation logic), changes to `projects.py` (new fields), `projects.yaml` (sparkeye `decide_authors` + `github_repo`), and `driftgraph_bot.py` (`/decide` command, per-project decide lock)
- Bot replies in-channel with `📌 ADR #NNNN → PR #M` linking to the open PR. Status `proposed` until merged; humans flip to `accepted` on merge.

**Rationale:** Closes the loop. Until Phase 8, chat could only
*observe* the source of truth via `/sync` or be checked against it
via drift detection. `/decide` is the inverse — chat can now
*update* the source of truth, but with structured rationale and a
human-reviewed PR as the gate. The ADR pattern matches Driftgraph's
SUPERSEDES semantics naturally: a new ADR with `status: accepted`
that supersedes an old one is exactly the kind of episode our
contradiction path knows how to detect later.

The "summarize discussion" step uses one extra llama call per
`/decide` (cheap — runs once per decision, not per message), and
gives the ADR provenance without forcing humans to copy-paste the
chat log.

**Acceptance criteria:**
- A user in the allowlist runs `/decide` with title + rationale → PR opens against `jsuppe/sparkeye`, ADR file appears in `docs/decisions/`, bot posts the PR link in the channel
- A user NOT in the allowlist runs `/decide` → ephemeral rejection naming the allowlist
- Empty title or rationale → ephemeral rejection
- Two `/decide` calls in flight simultaneously → second waits on the project's decide lock instead of racing on ADR numbering
- After PR is merged, next `/sync` ingests the ADR as a `sparkeye_repo_*` episode, and future chat that contradicts it fires a normal ⚠️ alert

### 8.1 — Conflict gating + `supersede` parameter ✅ (2026-05-02)

- New `Ingestor.preview_conflicts(text, kind="authoritative")` method in `experiments/v03/ingest.py` — read-only conflict scan. Extracts claims, resolves them against existing canonical entities/predicates (creating none), runs `FIND_PRIOR_CLAIMS` + the conflict judge. Returns conflict dicts; writes nothing.
- New optional `supersede: int = 0` parameter on `/decide` (the ADR number being superseded; 0 = none)
- Flow: bot runs `preview_conflicts` against `f"{title}. {rationale}"` BEFORE opening the PR
  - **Conflicts found AND `supersede=0`:** PR is **blocked**. Ephemeral block message lists up to 3 conflicts, each with the prior claim's content + GitHub source citation, and suggests re-running with `supersede:N` (auto-detected from the lowest-numbered conflicting ADR when applicable)
  - **Conflicts found AND `supersede>0`:** PR proceeds. ADR frontmatter gains `supersedes: NNNN`. ADR body gets `## Supersedes` and `## Conflicts overridden` sections listing the overridden claims. PR title prefix becomes `(supersedes ADR NNNN)`. Public bot reply notes `_status: proposed · supersedes ADR NNNN_`.
  - **No conflicts:** proceeds as before
- The actual graph SUPERSEDES edges still write at `/sync` time when the merged ADR ingests — the existing claim-conflict path handles it. The `/decide` flow is purely user-intent capture + frontmatter recording. This avoids orphan SUPERSEDES edges if a PR never merges.

**Rationale:** Without conflict gating, `/decide` could silently
write ADRs that contradict existing source-of-truth — defeating the
entire point of having a graph that detects drift. Gating with an
explicit override mirrors how the chat-side flow already works
(⚠️ alerts can be acknowledged but not bypassed silently). Making
`supersede` a parameter rather than a "force" boolean is intentional:
the user has to name what they're replacing, which forces clarity.

**Acceptance criteria:**
- `/decide` with a non-conflicting decision → PR opens normally
- `/decide` with a decision that conflicts with an existing repo claim AND `supersede=0` → ephemeral block, no PR, lists conflicts with citations
- `/decide` with `supersede:N` → PR proceeds; ADR frontmatter says `supersedes: NNNN`; both ADR body and PR body include `Conflicts overridden` and `Supersedes` sections
- The original PLAN.md / non-ADR conflicts can still be overridden by passing any non-zero `supersede` (loose mode); the override is recorded in ADR + PR for human review
- `preview_conflicts` writes nothing to the graph (verifiable via `inspect_graph.py --project sparkeye` showing no spurious entities/predicates from rejected `/decide` attempts)

---

## Phase 9 — Explicit justification edges (chain-of-thought as graph) ✅ (2026-05-03)

- New relationship type **`BECAUSE_OF`** from a `:Claim` to one or more prior `:Claim` nodes — encodes "this fact is grounded in those facts."
  - Properties: `rationale` (one-line LLM gloss of why), `extracted_from_episode_id` (provenance), `confidence`.
- New relationship type **`CONSIDERED`** from a `:Claim` (or future `:Decision`) to alternatives that were weighed and rejected. Captures the "what else did we look at" dimension currently lost to prose.
- Extension to the claim extractor (`experiments/v03/extract.py`) to detect grounding patterns in source text — "because", "given", "relies on", "assumes", "follows from", "in light of" — and emit BECAUSE_OF + CONSIDERED triples alongside the existing (S, P, O) extraction.
- New `Ingestor.write_justifications(claims, justifications)` method that resolves each justification's target Claim by `(subject_entity_id, predicate_id, object_text)` lookup and writes the BECAUSE_OF edge.
- Three new bot affordances on top of the new edges:
  - **`/why <topic>`** — walks `SUPERSEDES* + BECAUSE_OF*` backwards from the current live claim, renders a numbered chain with sources. Replaces "ask the LLM why" with a deterministic graph traversal.
  - **`/depends-on <adr>`** — walks `BECAUSE_OF` forward to find every claim/decision built on the named ADR. Lets you see what breaks before you revisit a decision.
  - **Justification-aware drift detection** — when a new chat utterance contradicts a `:Claim` that's the *target* of a BECAUSE_OF edge from an ADR, also flag the dependent ADR. Today drift fires only on direct conclusion contradictions; this catches "the foundation moved even though the conclusion still looks fine."

**Rationale:** The graph today encodes belief evolution
(`SUPERSEDES.rationale`) but not justification structure. Walking
the graph IS a chain-of-thought trace — every Claim has a one-hop
provenance back to its source Episode, every supersession has a
rationale on the edge — but only the *contradiction* direction is
queryable. Justification ("X because Y") lives in the prose of the
rationale field and can't be traversed.

Making it queryable means three things:
1. The CoT becomes deterministic (Cypher walk, not LLM synthesis)
2. Every reasoning step has provenance back to a real Episode (no hallucinated steps)
3. We can detect drift on *foundations*, not just on conclusions —
   the most important class of subtle drift, which today's pipeline
   misses entirely.

This is the natural extension of Phase 8 (`/decide`): we got
chat-to-spec promotion working, now we make the resulting decisions
auditable by graph traversal.

**Open questions before scoping:**

- **(a) Extractor patterns.** Which surface patterns trigger BECAUSE_OF extraction? Conservative starter set: `because`, `given`, `since`, `assumes`, `relies on`, `follows from`, `in light of`, `as a consequence of`, plus implicit grounding when an ADR's `## Rationale` section is structured as numbered points (each point becomes a separate justification). Risk: false positives where "because" is causal but not foundational ("we waited because we were tired" isn't a justification edge).
- **(b) Back-fill scope.** Run the new extractor over the existing 220 sparkeye repo Episodes to back-fill BECAUSE_OF edges, OR only on new ingests going forward? Back-fill cost is roughly 220 × 5–10s = 20–35 min of llama time. Back-fill benefit is /why and /depends-on work immediately on the existing graph instead of being empty until the team makes more decisions.
- **(c) `:Decision` super-nodes.** Worth modeling decisions as a separate node type that aggregates the claims an ADR asserts? Or are ADR Episodes (with their existing `metadata.section_slug` linking to the ADR file) sufficient? Pro for `:Decision`: cleaner queries, status field can flip independent of the underlying claims. Con: another node type, more migration work, possibly redundant with the existing Episode/Claim split.

**Acceptance criteria (when shipped):**
- A `/decide` PR's rationale that says "given that X is deferred to v2 and Y is our primary architecture" produces, on the next `/sync`, two BECAUSE_OF edges from the new Claim to the X-deferral and Y-architecture claims
- `/why safety watchdog` returns the supersession chain plus, for each step, the justifications that grounded that step
- `/depends-on 0005` returns every Claim and ADR that BECAUSE_OF's the ADR-5 claims, walked forward up to N hops
- A new chat utterance that contradicts a BECAUSE_OF target fires an alert AT BOTH the directly-contradicted claim AND any ADRs that depended on it (with the dependent ADR alert tagged "foundation drift")

---

## Phase 10 — Quality scoring (`/quality`) ✅ (2026-05-03)

- New module `quality.py` with `score_claim()` + `compute_project_quality()` + `build_quality_embed()`
- 5 graph-derivable boolean dimensions, equally weighted, mean = score (0–1):
  - **completeness** — has S, P, O all set
  - **provenance** — Episode has `metadata.url` OR `speaker_display` OR `repo_path`
  - **confidence** — extractor confidence ≥ 0.7
  - **groundedness** — outbound `BECAUSE_OF` count > 0 (Phase 9)
  - **linkability** — incoming `BECAUSE_OF` count > 0 (something downstream depends on it)
- Per-claim atomic score → mean across all live claims = project score
- New `/quality` slash command. Public embed (no ephemeral) — the team should see graph health over time
- Color-coded: green ≥ 75%, amber 50–75%, red < 50%
- Embed sections: overall score with rationale, per-dimension % with ASCII bars, top 5 high-quality claims (graph anchors), top 5 cleanup candidates with the missing dimensions named
- One Cypher query per `/quality` invocation using Neo4j 5's `COUNT { … }` subquery

**First read on the live sparkeye graph (2026-05-03):**
- 1,436 live claims, overall **54.9%**
- completeness 73.1%  ·  provenance 100%  ·  confidence 98.9%  ·  groundedness 1.3%  ·  linkability 1.5%
- The two surprises: ~388 claims missing the object field (older extractor outputs) and only 19/1436 claims have outbound BECAUSE_OF (the Phase 9 back-fill seeded fewer than I'd hoped because PLAN.md is mostly descriptive, not grounded). Both are concrete cleanup targets — the latter will grow as `/decide` rationales accumulate.

**Rationale:** Without a quality measure, "is the graph good enough
to trust for inference" is a vibes question. With `/quality`, it's a
score with a baseline that we can move over time. Phase 11 (gap
detection + 🛠 alerts) will use these same dimensions to surface
specific weaknesses; Phase 12 (guided `/spec` wizard) will prompt
the user to fill the gaps.

---

## Phase 11 — Gap detection (`/gaps` + 🛠 alerts) ✅ (2026-05-03)

- New module `gap_detector.py`. Four detectors as separate Cypher queries, all run together in `scan_all(ingestor)`:
  - **`un_grounded_adrs`** — ADR Episodes whose Claims have zero outbound `BECAUSE_OF`
  - **`no_alternatives_decisions`** — ADR Episodes whose Claims have zero outbound `CONSIDERED`
  - **`orphan_entities`** — `:Entity` with exactly 1 incoming claim (likely typos / canonicalization misses)
  - **`chat_only_hot_entities`** — `:Entity` with ≥3 chat-source claims and 0 authoritative-source claims (promote-to-spec candidates)
- Two entry points sharing the same scan logic:
  - **`/gaps`** — on-demand slash command. Shows ALL findings, ignores dedup cache.
  - **Background `_gap_detector_loop`** — runs every `GAP_SCAN_INTERVAL_MIN` (default 60). Per-project surfaced-cache with `GAP_SUPPRESS_HOURS=24` cooldown so the same ADR isn't re-nagged every hour. Posts to the project's first routed channel.
- 🛠 brown embed (`0x8B6F47`), distinct from existing 7 styles. Sections per detector with inline hints ("Edit the ADR's rationale to cite the prior facts it depends on, then merge + `/sync`.")
- Env knobs: `GAP_DETECTOR_ENABLED`, `GAP_SCAN_INTERVAL_MIN`, `GAP_SUPPRESS_HOURS`, `GAP_PER_DETECTOR_LIMIT`

**First read on the live sparkeye graph:** 0 ADR-related findings (no ADRs merged yet from `/decide` PRs), 10 orphan entities like `"EXPIRED"/"SOON"`, `"Slim pickings"`, `"take a photo"` (chat-source one-offs). 0 chat-only hot entities (chat ingest is sparse so far).

**Rationale:** Phase 10's quality scoring told us *what's wrong in
aggregate*. Phase 11 surfaces *which specific items are wrong*, so
the team can fix them. The dedup cache keeps the bot from being
naggy. The on-demand `/gaps` is for "I want to see everything right
now"; the periodic loop is for "tell me when something new shows up."
Phase 12's `/spec` wizard will use these findings as its prompt
logic — instead of inventing question flow, the wizard asks "this
finding from Phase 11 — want to fix it?"

---

## Phase 12 — Guided `/spec` wizard ✅ (2026-05-03)

- New module `wizard.py` with `WizardState` dataclass + a 6-state step machine
- New `/spec start <title>` slash command: opens a Discord thread under the invocation message, posts the first prompt, registers per-thread state in `bot._wizards`
- `on_message` now routes thread messages to `_route_wizard_message` BEFORE normal ingest when the thread has wizard state — so the wizard's intermediate Q&A doesn't pollute the project graph
- Step sequence (fixed for v1):
  1. Rationale (required, ≥10 chars)
  2. Dependencies — what prior facts this rests on (`none` for foundational)
  3. Alternatives considered (`none` for the only viable option)
  4. Falsifier — what would prove this wrong (`skip` to omit)
  5. Confirm: bot summarizes everything; user types `yes` / `no`
  6. Done: PR opens via `decide.open_decide_pr` with the wizard-collected fields composed into the rationale
- Wizard composes the structured ADR text such that the Phase 9 grounding-aware extractor will detect "Depends on:" and "Alternatives considered:" sections on next `/sync` and write `BECAUSE_OF` + `CONSIDERED` edges automatically. The wizard does NOT write graph edges directly — the graph derives them from the ADR text after merge.
- 30-minute idle timeout per wizard; expired state evicted lazily on next message in the thread
- Only the wizard's starter can advance the flow; other thread participants get an informational message but their replies are otherwise ignored
- `cancel` at any step aborts cleanly; `cancel` at confirm step aborts without opening PR
- Conflict gate at confirm step: `Ingestor.preview_conflicts` runs against `f"{title}. {rationale}"`. If conflicts found → wizard aborts with "use `/decide supersede:N`" — the wizard is for green-field decisions only; supersession is a different mental model and goes through the lower-level command
- Same `decide_authors` allowlist gates `/spec` as gates `/decide`

**Rationale:** `/decide` is one-shot — type title + rationale, get
a PR. Works for confident decisions. The wizard is for decisions
where the proposer wants help structuring the rationale: it asks
specifically for grounding (dependencies), alternatives, and a
falsifier — the Phase 9 BECAUSE_OF / CONSIDERED structure
extractable from text. This raises the *logical completeness* of
the resulting ADR (Loom's Phase 13 concept) without bolting in a
philosophical validator: by the time the user finishes, the ADR
has explicit grounding text that the existing extractor will turn
into graph structure on the next `/sync`.

**Acceptance criteria:**
- `/spec start <title>` opens a thread and posts step 1
- Each user reply advances the wizard with the right next prompt
- `cancel` aborts at any step
- 30-min idle → wizard evicted with timeout message
- Final confirm `yes` opens a PR with rationale + Depends on + Alternatives + Falsifier sections
- A wizard whose proposed claims conflict with prior live claims aborts at confirm time with a pointer to `/decide supersede:N`
- Wizard Q&A messages do not get ingested as project claims (they live in the thread, but the on_message handler short-circuits)

---

## Phase 13 — Loom integration adapter (Driftgraph as warranted-reason substrate) ✅ (2026-05-03)

- **Context:** the `jsuppe/loom` research doc on philosophical scaffolds proposes a "ratchet" architecture — CoT exploration → philosophical validators (Toulmin, falsifiability, …) → validated warrants land in a persistent store → next reasoning turn retrieves and injects them. Loom owns the validators; Driftgraph owns the substrate. See `experiments/philosophical-scaffolds/README.md` on `jsuppe/loom` (PR #13 fills in the handoff section against Driftgraph).
- **Goal:** make Driftgraph cleanly consumable by Loom as the warranted-reason substrate, without bolting Loom-specific assumptions into the chat-overlay codebase.

**Three substrate additions:**

- New `kind = "warrant"` value on `:Episode`, alongside the existing `"chat"` and `"authoritative"`. Reuses tier isolation in `FIND_PRIOR_CLAIMS` (warrants only check for contradictions against other warrants in the same scope).
- Validator metadata on `:Claim`: `validator_id` (e.g. `"toulmin@v1"`), `validator_score` (float 0-1), `validation_metadata` (free-form JSON). `/why` and `/quality` learn to render this when present.
- An HTTP boundary on the bot process: `POST /warrants` accepting Loom's validator payload with HMAC signature verification. Reuses the auth pattern from Phase 6's GH-Actions auto-sync webhook.

**One scoring extension:**

- Phase 10's `/quality` gains a 6th dimension `logically_complete`, populated only when the claim has Loom validator metadata. The existing 5 dimensions stay structural; the 6th is logical. A claim that scores high on both is the strongest "anchor" for inference retrieval.

**Rationale:** The Loom doc identifies warrant-dependency drift as
the part of the ratchet that needs graph-shaped storage. Driftgraph
already has it (Phase 9). The adapter is small — three field
additions, one HTTP endpoint, one scoring dimension — and turns
Driftgraph from "the chat-overlay drift detector" into "the
warranted-reason substrate any LLM-validation system can plug into."

---

## Phase 14 — Rationale embedding (Level A: edge rationale becomes findable) ✅

- Add `rationale_emb` vector property to `:SUPERSEDES`, `:BECAUSE_OF`, `:CONSIDERED` edges (1024-d, same `mxbai-embed-large` model the rest of the graph uses)
- Add Neo4j vector indexes: `supersedes_rationale_vec`, `because_of_rationale_vec`, `considered_rationale_vec`
- All call sites that write these edges (`Ingestor.ingest_episode`'s SUPERSEDE write, `Ingestor.write_justifications`, the `target_claim_id` direct-MERGE in `warrants_endpoint._ingest_warrant`) embed the rationale text and write the property
- Back-fill script (`backfill_edge_rationale_emb.py`) sweeps existing edges and populates `rationale_emb` for any with non-empty rationale text but missing embedding
- New `/rationale-search <query>` slash command + matching `GET /rationales/search?q=&project=` HTTP endpoint surface the new recall path: vector search across edge rationales, return matching edges + their endpoint claims + source episode metadata
- Optional integration with `/why`: when walking SUPERSEDES + BECAUSE_OF backwards, supplement the direct-walk results with rationale-similarity matches so the chain shows "related" steps that don't appear in the direct path

**Rationale (no pun intended):** Today edge rationale lives in
`SUPERSEDES.rationale`, `BECAUSE_OF.rationale`, `CONSIDERED.rationale` —
findable by walking the graph from a known node, but invisible to
vector retrieval. A query like "false-positive risk" never bubbles
up the SUPERSEDES rationale "deferred because false-positive risk
would erode trust." Phase 14 closes that gap by giving the rationale
text its own embedding-indexed retrieval surface.

This is Level A from the May 6 design conversation about rationale
encoding. Does NOT decompose rationale into sub-claims (Level B) or
promote rationale to first-class nodes (Level C) — those are bigger
moves left for later phases if Level A's observed value warrants
them. Level A is the cheap diagnostic infrastructure that tells us
whether B or C are worth the migration cost.

**Estimated cost:** ~150 lines + back-fill script (~5–10 min llama
time on the existing ~30 BECAUSE_OF + N SUPERSEDES edges in sparkeye).
Schema is additive — old code keeps working.

---

## Phase 15.0 — Alert enrichment (use Phase 14 to make alerts actionable) ✅

The user-experience companion to Phase 14. Two changes to the
embeds users actually see:

- ⚠️ contradiction alerts (`_build_alert` in `driftgraph_bot.py`)
  now render the SUPERSEDES rationale ("Why this drifts"), an
  explicit resolution-path footer (`/decide`, `/why`, jump-to or
  reply-to-prior-speaker), and — best-effort — top 1–2
  rationale-similarity matches keyed off the topic + new value
  ("Related reasoning elsewhere")
- 🪨 foundation-drift alerts (`build_foundation_drift_embed` in
  `chains.py`) gain the same "Related reasoning" pre-fetch (keyed
  off the first affected dependent's subject + object) and a
  resolution-path footer suggesting ADR update / `/why` walk /
  thread reply

**Rationale:** Phase 14 made rationale text findable; Phase 15.0
spends that capability where users actually live (the alert
embed). Previously the SUPERSEDES rationale was written to the
edge but never shown — users saw the verdict ("conflicts with a
prior statement") with none of the system's reasoning. Without
explicit resolution paths, the user knew something was wrong but
not which lever to pull. Enrichment is best-effort: if rationale
text is empty or the embedder is offline, the basic alert still
renders.

**Estimated cost:** ~80 lines across `driftgraph_bot.py` and
`chains.py`. No new schema. Adds 1 Ollama embed + 1 Cypher round
trip per alert (acceptable — alerts are rare events).

---

## ⏰ Calendar item — Neo4j Enterprise license decision (~2026-06-01)

- The 30-day evaluation trial accepted on 2026-05-02 expires around 2026-06-01
- Three options:
  - **(a)** Apply for Neo4j Developer Edition license (free, non-commercial) — best path for the prototype
  - **(b)** Buy a commercial Enterprise license — only if the demo becomes a paid product
  - **(c)** Fall back to per-project Community Edition containers on different ports (path B from the original design)
- Recommend setting a `/schedule` agent ~3 weeks out (around 2026-05-22) to decide and execute

**Rationale:** Critical path for the demo. If the trial lapses,
Neo4j refuses to start. Decide ~10 days before expiry to leave
buffer for the swap.

---

## Discussed but not on the roadmap yet 💭

- **Trust tiers / hard-block:** today the bot is alert-only. We may want to weight repo claims higher than chat claims, or even refuse chat-vs-repo supersessions. Holding until we have alert-rate data.
- **Decision audit log / `/decisions` slash command:** auto-generate a feed of recent SUPERSEDES events with their rationales. Useful for catching up after a busy week. Likely Phase 10 once Phase 9's BECAUSE_OF edges are in (the audit then includes both "what changed" and "what justified the change").
- **Retention / forgetting policy:** when a section's `blob_sha` changes, we currently keep BOTH the old episode and the new (intentionally — preserves history). Long-term we may want to mark superseded repo episodes as invalidated. Out of scope for the prototype.
- **Mention-based commands beyond `/sync`:** `@caspar sync`, `@caspar what's been discussed today` — natural-language commands. Possible if slash-command UX feels too rigid.
- **Citation-shape gap detector (Phase 11.x candidate):** observed by the Loom dev during Phase L2 — captured rationales of shape `"Source: <path>, N=<count>"` pass Toulmin@v1 at ~12.5% vs ~55.6% for inline-argument rationales. The Phase 11 `un_grounded_adrs` detector should already catch these (citation rationales produce no `BECAUSE_OF` outgoing edges since the grounding-aware extractor reads inline text only). A future detector could be more specific: regex-detect `Source:`, file paths, `N=` patterns and tag matches as `:citation-without-argument`. Would surface "12 claims that cite sources but don't argue inline" as a distinct cleanup category in `/gaps`. Loom-side intake fix is the primary lever (encourage inline argument capture); Driftgraph-side detector is a bonus that catches what Loom missed at intake.

---

## Changelog

- 2026-05-02 — Roadmap created. Phase 0–3 marked shipped. Phase 4 in progress.
- 2026-05-02 — Phase 4 shipped (proactive relevance FYI). Neo4j license-decision reminder agent scheduled for 2026-05-22 (`trig_01SUJ1Y1EVDBjA9TRcF1YW6w`).
- 2026-05-02 — Phase 8 shipped (chat-to-spec promotion via `/decide`). New `decide.py` module, `decide_authors` allowlist in `projects.yaml`. ADRs land at `docs/decisions/NNNN-slug.md` in the project's GitHub repo.
- 2026-05-02 — Phase 8.1 shipped (conflict gating + `supersede:` parameter on `/decide`). `Ingestor.preview_conflicts()` added to `experiments/v03/ingest.py` for read-only conflict scans before the PR opens.
- 2026-05-02 — Phase 8.2 shipped (public conflict-block embeds). `/decide` blocks now post a red embed in the channel (not ephemeral) so the team sees what Driftgraph caught. Override count is also now in the success reply (`📌 ... · 1 conflict overridden`). Permission and validation rejections stay ephemeral.
- 2026-05-03 — Phase 9 added to roadmap (explicit justification edges; `/why`, `/depends-on`, foundation-drift alerts). Three open questions to scope before starting.
- 2026-05-03 — Phase 5 shipped (Layer 2 conversation aboutness summary 🧭). New `aboutness.py` module; hybrid trigger (8-msg counter OR 3-min idle); one 🧭 per `conversation_id`. M5.10 (A/B observation) deferred until real chat data accumulates.
- 2026-05-03 — Phase 6 in progress. Self-hosted runner design committed; workflow YAML written at `product/discord_demo/artifacts/sparkeye-driftgraph-ingest.yml`; ingest script extended with `--quiet` / `--commit` / `--summary-webhook`; `docs/auto-sync.md` written. PR creation against jsuppe/sparkeye blocked on gh `workflow` scope; user-action items documented.
- 2026-05-03 — Phase 11 shipped (gap detection + 🛠 alerts via `/gaps` + background scan). Four detectors; first scan on sparkeye found 10 orphan entities, 0 ADR-related (no merged ADRs yet).
- 2026-05-03 — Phase 13 added to roadmap (Loom integration adapter — Driftgraph as warranted-reason substrate). Triggered by review of `jsuppe/loom`'s `experiments/philosophical-scaffolds/README.md`. Loom PR #13 fills in the handoff section.
- 2026-05-06 — Phase 14 added to roadmap (rationale embedding — Level A from the May 6 design conversation about rationale encoding). Edge rationale text becomes findable via vector search; doesn't decompose or promote rationale to nodes (Level B / Level C are deferred decisions pending data Phase 14 generates).
- 2026-05-07 — Phase 14 + Phase 15.0 shipped as one connected delivery. Phase 14: 3 vector indexes (`supersedes_rationale_vec`, `because_of_rationale_vec`, `considered_rationale_vec`) on edge `rationale_emb` properties; `Ingestor._embed_rationale` helper + FOREACH-guarded writes at all SUPERSEDE / BECAUSE_OF / CONSIDERED call sites; back-fill script `backfill_edge_rationale_emb.py`; `chains.search_by_rationale` + `RECALL_RATIONALES` Cypher; `/rationale-search <query>` slash command; `GET /rationales/search` HTTP endpoint with bearer auth. Phase 15.0: ⚠️ alerts and 🪨 foundation-drift embeds now surface SUPERSEDES rationale, explicit resolution paths, and best-effort rationale-similarity matches (keyed off topic+new_object or dep subject+object so we don't tautologically self-match the just-written edge).
- 2026-05-05 — Phase 13.5 + 13.5b shipped (read API + push webhook). Three GET/POST routes on the existing warrants endpoint surface claim status, foundation-drift, and bulk lookup. Per-project `loom_drift_webhook` URL fires `foundation_drift_detected` / `claim_superseded` / `claim_invalidated` events. Both directions HMAC-signed with the same `LOOM_WEBHOOK_SECRET`. Smoke-tested end-to-end with a local catcher.
- 2026-05-04 — Phase 13 patched: `target_claim_id` direct-MERGE path added to `/warrants` justifications array (was previously dropped). Smoke-tested.
- 2026-05-03 — Phase 13 shipped (Loom integration adapter — Driftgraph as warranted-reason substrate). New module `warrants_endpoint.py` exposing `POST /warrants` and `GET /health` on `WARRANTS_PORT` (default 8080, bind 127.0.0.1) with HMAC-SHA256 auth via `LOOM_WEBHOOK_SECRET`. Per-project opt-in via `loom_enabled: true` in `projects.yaml`. New `kind="warrant"` Episode kind; new `validator_id`/`validator_score`/`validation_metadata` properties on `:Claim`. New 6th dimension `logically_complete` in `/quality` scoring; new `/warrants` slash command with per-validator breakdown; `/why` chain steps now render `validated by <id> (score X.XX)` when present. Side-fix: `_handle_why` had been accidentally renamed to `_handle_quality` in an earlier edit, shadowing the real Phase 10 handler — repaired. Smoke-tested end-to-end: curl POST with valid HMAC → 201 Created with episode_id + claim_id; the warrant lands as `kind="warrant"` and shows up in `/warrants`. Docs at `docs/loom-integration.md`. Sparkeye opted in.
- 2026-05-03 — Phase 12 shipped (guided `/spec` wizard). Multi-turn flow in a Discord thread; 6-state step machine; wizard-collected text composes into the ADR rationale and the Phase 9 extractor turns "Depends on:" / "Alternatives considered:" sections into BECAUSE_OF / CONSIDERED edges on the next /sync. Conflict gate at confirm step; aborts to /decide supersede if conflicts detected.
- 2026-05-03 — Phase 10 shipped (quality scoring via `/quality`). 5 dimensions, mean score, project-level report. First baseline on sparkeye: 54.9% (1,436 live claims). Concrete weaknesses visible: 27% of claims missing `object_text`, 1.3% groundedness.
- 2026-05-03 — Phase 9 shipped (justification edges + chain-of-thought commands). Three pre-work decisions resolved (LLM-driven extraction, back-fill yes, skip `:Decision`). New module `chains.py` (walk_why / walk_depends_on / find_foundation_drift + embed builders); `extract.py` extended with `extract_with_grounding()` returning `(claims, justifications)`; `Ingestor.write_justifications()` MERGES BECAUSE_OF / CONSIDERED edges. New slash commands `/why <topic>` and `/depends-on <adr>`. Foundation-drift alerts (amber 🪨) fire when a chat utterance supersedes a Claim that's a BECAUSE_OF target. Back-fill script `backfill_justifications.py` re-extracts the 220 sparkeye episodes for grounding edges (idempotent via MERGE).
