# Driftgraph Discord-overlay prototype: milestone breakdown

Companion to `roadmap.md`. The roadmap captures the *what* and *why*
of each phase; this doc captures the *how*, decomposed into
trackable milestones with clear done-criteria.

Each milestone is a checkpoint, not a task list. Shipped milestones
(✓) record what actually happened; planned milestones describe the
work not yet done. Phases match `roadmap.md` exactly — when a phase
is referenced by number anywhere in the codebase, this doc and the
roadmap should agree.

A milestone is "done" when something concrete is observable —
either a code artifact (file exists, function compiles, slash
command appears in Discord), a runtime artifact (bot logs the right
line on startup, a query returns the right shape), or an
out-of-band artifact (PR opened, license accepted, agent fired).

---

## Phase 0 — Multi-project routing ✅ (2026-05-02)

**Goal:** One bot process supports multiple isolated project
graphs, routed by Discord channel.

**Milestones:**

- ✓ M0.1 — Inventory existing Neo4j Community 5.26 at `v03_local/neo4j-community-5.26.0/`; confirm not running, no data, no plugins → safe to deprecate
- ✓ M0.2 — Download + extract Neo4j Enterprise 5.26.25 to `v03_local/neo4j-enterprise-5.26.25/`
- ✓ M0.3 — `neo4j-admin dbms set-initial-password v1daypw_local`
- ✓ M0.4 — `neo4j-admin server license --accept-evaluation` (30-day trial)
- ✓ M0.5 — Start `bin/neo4j console`; verify Bolt :7687 + HTTP :7474 listeners
- ✓ M0.6 — `CREATE DATABASE driftgraph`; `CREATE DATABASE sparkeye`; `SHOW DATABASES` confirms 4 online (system, neo4j, driftgraph, sparkeye)
- ✓ M0.7 — Add `database: str | None = None` kwarg to `init_schema` / `drop_all` / `reset_schema` in `experiments/v03/schema.py`
- ✓ M0.8 — Add `database` kwarg to `Ingestor.__init__`; new `Ingestor.session()` helper; replace all 3 internal `self.driver.session()` calls
- ✓ M0.9 — New `product/discord_demo/projects.py`: `ProjectConfig` dataclass + `ProjectRegistry` loader with `(guild, channel)` overlap validation
- ✓ M0.10 — New `product/discord_demo/projects.yaml` with `driftgraph` (catch-all) + `sparkeye` (Magi guild + #sparkeye-demo) entries
- ✓ M0.11 — Refactor `driftgraph_bot.py` `__init__` + `on_message` to route via `ProjectRegistry.lookup()`; drop legacy `GUILD_IDS` / `CHANNEL_IDS` env vars
- ✓ M0.12 — Refactor `inspect_graph.py` to require `--project <name>` flag; route session by name → database
- ✓ M0.13 — Update `.env.example`; mark legacy `DISCORD_GUILD_IDS` / `DISCORD_CHANNEL_IDS` deprecated
- ✓ M0.14 — Author `docs/neo4j-setup.md` (install record, troubleshooting) and `docs/projects.md` (routing semantics)

**Acceptance:** Bot starts, logs `project=sparkeye db=sparkeye:
ready`; `inspect_graph.py --project sparkeye` shows 19 indexes /
5 constraints; default `neo4j` DB shows zero project indexes
(verifies isolation).

---

## Phase 1 — @mention answering ✅ (2026-05-02)

**Goal:** Bot answers direct questions when @-mentioned, using
the project's graph as context.

**Milestones:**

- ✓ M1.1 — Decide on plain-text reply (vs embed) to differentiate from ⚠️ alerts
- ✓ M1.2 — Create `answer.py` with `AnswerEngine` skeleton + per-project Ollama config
- ✓ M1.3 — Implement `RECALL_CLAIMS` Cypher (vector search on `claim_subject_vec`, joins parent Episode for citation)
- ✓ M1.4 — Implement `RECALL_EPISODES` Cypher (vector search on `episode_text_vec`, optional exclude-self)
- ✓ M1.5 — Implement `CONVERSATION_TURNS` Cypher (last K turns within idle-window cutoff)
- ✓ M1.6 — Implement `ANSWER_PROMPT` template with FACTS / DOC EXCERPTS / CONVERSATION CONTEXT sections
- ✓ M1.7 — Implement `requests.post` Ollama call with `temperature=0.2`, `num_predict=400`, 120s timeout
- ✓ M1.8 — Implement `strip_mention()` helper to remove the bot's `<@id>` token
- ✓ M1.9 — Add `_is_mentioned()` helper to bot using `self.user in msg.mentions`
- ✓ M1.10 — Wire mention path into `_process_message` AFTER ingest (so the mention text itself contributes to context)
- ✓ M1.11 — Implement "_nothing matched_" footer for empty-recall case (anti-hallucination)
- ✓ M1.12 — Build per-project `AnswerEngine` map in `main()`; instantiate one per Ingestor

**Acceptance:** `@caspar what's the POC scope?` returns a multi-
sentence reply citing PLAN.md sections, posted as plain text in
the channel; `@caspar what's the meaning of life?` returns the
"_nothing matched_" honest reply.

---

## Phase 2 — Source-of-truth ingest (manual) ✅ (2026-05-02)

**Goal:** Sparkeye repo content lives in the `sparkeye` Neo4j
database as `kind="authoritative"` Episodes.

**Milestones:**

- ✓ M2.1 — Inventory sparkeye repo files via `gh api repos/jsuppe/sparkeye/contents/...` — 7 markdown files (README, PLAN, REQUIREMENTS, TEST_SPEC, docs/architecture, docs/features, docs/roadmap)
- ✓ M2.2 — Implement `chunk_by_h2()` markdown chunker; preamble before first H2 gets a "preamble" or H1-derived slug
- ✓ M2.3 — Implement `slugify()` matching GitHub anchor convention (lowercase, dash-separated, punctuation-stripped)
- ✓ M2.4 — Implement `episode_id_for(repo, path, slug, sha)` deterministic SHA-1 hash for idempotency
- ✓ M2.5 — Implement `fetch_file()` via `gh api repos/.../contents/<path>` + base64 decode
- ✓ M2.6 — Build first ingest script `ingest_sparkeye_repo.py`; one `:Episode` per H2 section
- ✓ M2.7 — Hit `mxbai-embed-large` 400 errors on long sections (~2000+ chars); diagnose 512-token cap
- ✓ M2.8 — Implement `pack_subchunks()` paragraph-packing with hard-split fallback
- ✓ M2.9 — Tune `MAX_CHUNK_CHARS`: 1500 fails on tables → 1200 fails at exactly 1200 → settle on 900
- ✓ M2.10 — Run end-to-end ingest: 220 sub-sections, 0 failures, ~6 min
- ✓ M2.11 — Verify schema isolation via `SHOW INDEXES` on each database — sparkeye populated, default neo4j untouched

**Acceptance:** `inspect_graph.py --project sparkeye` shows
220+ episodes with `source LIKE 'sparkeye_repo_%'`; metadata
includes `repo_path`, `section_slug`, `parent_section_slug`,
`blob_sha`, `url`. `@caspar what's our hardware?` returns content
from PLAN.md§9.

---

## Phase 3 — `/sync` slash command ✅ (2026-05-02)

**Goal:** Re-pull repo content from inside Discord without
leaving chat.

**Milestones:**

- ✓ M3.1 — Refactor `ingest_sparkeye_repo.py`: extract `prepare_sections(repo, files)` and `run_ingest(ingestor, name, sections, progress_cb=None)` as reusable functions; main() becomes thin wrapper
- ✓ M3.2 — Add `progress_cb(stage, payload)` callback to `run_ingest` — fires `("start", {n})`, `("section", {i, n, slug, status})`, `("done", result)`
- ✓ M3.3 — Register `/sync` slash command in bot's `_register_commands`
- ✓ M3.4 — Implement `_handle_sync` with permission check (project routed + sparkeye-only hardcode for now)
- ✓ M3.5 — `interaction.response.defer(thinking=True)` → `prepare_sections` in thread → `run_ingest` in thread
- ✓ M3.6 — Implement `edit_throttled` helper using `asyncio.run_coroutine_threadsafe` to bridge worker-thread callbacks to the event loop's `interaction.edit_original_response`
- ✓ M3.7 — Add 4-second throttle + duplicate-text suppression on edits
- ✓ M3.8 — Post final summary as a fresh `interaction.channel.send` (not edit) so it survives the 15-min interaction-token expiry
- ✓ M3.9 — Add per-project `_sync_locks: dict[str, asyncio.Lock]` to prevent concurrent syncs
- ✓ M3.10 — Test in-channel: idempotent re-runs skip in milliseconds; new sections ingest at ~2s/section

**Acceptance:** `/sync` in #sparkeye-demo posts "📡 Pulled
jsuppe/sparkeye: N sections to check. Ingesting…" → live progress
edits → final "✅ sparkeye sync done in Xs · M new · K current ·
0 failed" channel message.

---

## Phase 4 — Layer 1: proactive relevance FYI ✅ (2026-05-02)

**Goal:** Bot proactively surfaces relevant repo sections when
chat semantically matches them, without requiring a contradiction.

**Milestones:**

- ✓ M4.1 — Create `relevance.py` with `RelevanceFinder` class skeleton (one per project)
- ✓ M4.2 — Implement `RECALL_REPO` Cypher: vector search on `episode_text_vec`, filter `source STARTS WITH $source_prefix`
- ✓ M4.3 — Implement per-channel cooldown: `dict[channel_id, deque[(episode_id, ts)]]` with lazy time-based eviction
- ✓ M4.4 — Implement `_short_preview` (collapse whitespace, strip H2 line, truncate to 220 chars)
- ✓ M4.5 — Implement `build_fyi_embed()` — blue color (`0x4F8EC2`), title `📚 Related — <path> #<slug>`, GitHub anchor link, `match=NN%` footer
- ✓ M4.6 — Add env knobs: `RELEVANCE_ENABLED`, `RELEVANCE_TAU` (default 0.65), `RELEVANCE_COOLDOWN_MIN` (default 30)
- ✓ M4.7 — Build per-project `relevance_finders` map in `main()`; gracefully degrades if `RELEVANCE_ENABLED=0`
- ✓ M4.8 — Wire into `_process_message` AFTER alerts loop, BEFORE mention path
- ✓ M4.9 — Implement suppression rules: skip if `alerts` non-empty (alert wins) OR `is_mentioned` (answer covers it)
- ✓ M4.10 — Reuse the embedding the topic-window gate already computed (cost = 1 Cypher query per message)
- ✓ M4.11 — Suppress `neo4j.notifications` log spam (set logger to ERROR)
- ✓ M4.12 — Test in-channel: "let's add a chest mount with quick-release" → 📚 hits PLAN.md§9; same message twice → second one suppressed by cooldown

**Acceptance criteria:**
- Send a message touching a repo topic → 📚 embed appears with link, score visible in footer
- Send same content twice in 30 min → no second 📚
- @-mention with same content → 💬 answer only
- Trigger a contradiction → ⚠️ alert only

---

## Phase 5 — Layer 2: conversation aboutness summary ✅ (2026-05-03)

**Goal:** Periodic conversation-summary surfacing to catch arc-level themes that no single message scored high enough to surface.

**Milestones (pre-work):**

- ✓ M5.0a — **Decision:** hybrid trigger — fire on `LAYER2_TRIGGER_MSGS=8` admitted messages OR `LAYER2_TRIGGER_IDLE_S=180s` idle with ≥3 messages, whichever comes first. Pivot detection parked for later if hybrid is too coarse.

**Milestones (implementation):**

- ✓ M5.1 — Per-conversation state at `_conv_summary_state: dict[conv_id, {counter, last_admitted_ts, summarized, channel_id, project_name, fire_lock}]`. Keyed on conv_id (not channel) so the existing 30-min rollover gives each conversation its own one-shot.
- ✓ M5.2 — Increment + last_ts update in `_process_message` after `_record_conversation_text` (after the ingest path admits the message).
- ✓ M5.3 — `aboutness.extract_topics(turns, model)` LLM helper. Prompt asks for up to 3 noun-phrase topics, one per line, or `NONE` for chitchat. Defensively strips bullets/numbering if the model leaks them.
- ✓ M5.4 — `aboutness.find_repo_matches(ingestor, topics, source_prefix, tau)` — embeds each topic, vector-searches `episode_text_vec` filtered by source prefix, returns `{topic: top_match}` for topics scoring ≥ τ.
- ✓ M5.5 — Subsumed by M5.8 — the per-conversation `summarized` flag means each conv only ever fires once, so per-topic dedup isn't needed.
- ✓ M5.6 — `aboutness.build_aboutness_embed(project_name, matches, n_turns, trigger_reason)` returns a violet (`0x7B61FF`) Discord embed with one field per matched topic. Returns None when matches is empty (caller suppresses post).
- ✓ M5.7 — Background `_aboutness_loop` started in `setup_hook` once the event loop is alive. Sleeps `LAYER2_LOOP_INTERVAL_S` between scans; cancellable on close. `_aboutness_scan` enumerates eligible conversations and spawns `_fire_aboutness` tasks for each (parallel summaries OK).
- ✓ M5.8 — Hard cap enforced by `state["summarized"] = True` set BEFORE awaiting the fire so a concurrent scan iteration can't double-trigger. Failure inside fire still leaves it set — silence on failure is preferred to duplicates.
- ✓ M5.9 — Env knobs in `.env.example`: `LAYER2_ENABLED`, `LAYER2_TRIGGER_MSGS`, `LAYER2_TRIGGER_IDLE_S`, `LAYER2_TAU`, `LAYER2_LOOP_INTERVAL_S`.
- M5.10 — A/B observation period: deferred. To run after a few days of real chat in #sparkeye-demo. Will track 🧭 fire rate vs how many felt redundant with Layer 1 📚.

**Acceptance:** Bot logs `Layer 2 aboutness loop started` at startup. After 8 substantive messages OR 3 minutes idle following ≥3 messages in a conversation, a violet 🧭 embed posts naming the matched topics with their GitHub source links. Each conversation only fires one 🧭. Banter-only conversations stay silent (extractor returns NONE).

---

## Phase 6 — GitHub Action for auto-sync 🚧 (in progress, 2026-05-03)

**Goal:** Repo pushes auto-trigger ingest into the project's graph,
eliminating the manual `/sync` step.

**Milestones (pre-work):**

- ✓ M6.0a — **Decision:** self-hosted runner (path a), NOT webhook-on-bot (path b). Self-hosted does outbound HTTPS only — no public reachability, no tunnel, no port-forward. Runner has direct access to local Ollama, Neo4j, and the prototype repo. Tradeoff: a one-time runner install + Windows-service registration.

**Milestones (implementation):**

- ⊘ M6.1 — *(skipped: design changed)* HTTP webhook endpoint on bot — not needed; the runner invokes the ingest script directly.
- ⊘ M6.2 — *(skipped: design changed)* HMAC verification — not applicable without an inbound endpoint.
- ⊘ M6.3 — *(skipped: design changed)* GitHub IP allowlist — not applicable.
- ⊘ M6.4 — *(skipped: design changed)* Webhook-side project lookup — replaced by the workflow's hard-coded prototype path + pre-existing `projects.yaml`.
- ✓ M6.5 — Authored workflow YAML at `product/discord_demo/artifacts/sparkeye-driftgraph-ingest.yml`. Triggers on push to main with `paths: ["**.md"]`, `concurrency: cancel-in-progress` so a quick succession of pushes doesn't queue. Runs on `[self-hosted, windows, x64]` label, invokes the prototype's `ingest_sparkeye_repo.py --quiet --commit <sha> --summary-webhook <URL>`.
- ✓ M6.5a — Extended `ingest_sparkeye_repo.py` with `--quiet`, `--commit`, `--summary-webhook` flags. New helper `_post_summary_webhook` POSTs a 🔄 summary to a Discord webhook URL. `--commit` also threads through to per-section metadata as `triggering_commit` for provenance.
- ✓ M6.5b — Added `extra_metadata` parameter to `run_ingest()` so callers can inject provenance fields without changing the function signature in places that don't need it.
- ⏸ M6.6 — **Blocked: gh token lacks `workflow` scope.** Tried opening a PR via `gh api` to add `.github/workflows/driftgraph-ingest.yml` to `jsuppe/sparkeye`; got HTTP 404 (GitHub requires the `workflow` scope to create/modify files under `.github/workflows/`). Resolved by either (a) running `gh auth refresh -s workflow` to grant the scope and re-running this milestone, or (b) the user opening the PR manually via the GitHub web UI (paste content from the artifacts file). The orphan branch was cleaned up.
- ⏸ M6.7 — Awaits user's runner setup + secret + workflow merge. Then: push a trivial markdown change, verify within 30s that the workflow runs, ingest reports new sections, and a 🔄 message appears in #sparkeye-demo.
- ✓ M6.8 — Observability lives in the script, not the workflow — `--summary-webhook` posts the 🔄 message after each successful run. Zero-change runs are silenced (the script skips the post when `n_new == 0 AND n_failed == 0`).
- ✓ M6.9 — `docs/auto-sync.md` covers the full setup: runner registration, webhook creation, secret config, workflow PR, verification, troubleshooting, design rationale.

**Acceptance:** Push a single-character change to `PLAN.md` →
within 30 seconds, the workflow runs on the self-hosted runner,
the ingest script ingests changed sections, and a 🔄 summary
posts in #sparkeye-demo.

---

## Phase 7 — Multi-project `/sync` 📋

**Goal:** `/sync` works for any project that declares a repo
manifest, not just sparkeye.

**Milestones:**

- M7.1 — Add `github_files: list[str]` field to `ProjectConfig` in `projects.py` (default empty list)
- M7.2 — Update `projects.yaml` schema doc; add `github_files: [...]` to sparkeye entry with current 7 files
- M7.3 — Refactor `prepare_sections()` to accept `(repo, files)` from caller (already does via params, just needs to be invoked with project's config)
- M7.4 — Drop the `if project.name != "sparkeye": return` hardcode in `_handle_sync`
- M7.5 — Add a fixture project for testing — e.g., a small dummy GitHub repo with 2-3 files
- M7.6 — Test `/sync` from the fixture project's channel; confirm it ingests its own files into its own database
- M7.7 — Update `docs/projects.md` to document `github_files`

**Acceptance:** A second project with `github_repo:
jsuppe/example` and `github_files: [README.md, docs/spec.md]` in
projects.yaml runs `/sync` cleanly without code changes.

---

## Phase 8 — Chat-to-spec promotion (`/decide`) ✅ (2026-05-02)

**Goal:** Promote a chat decision to an ADR PR in the project's
GitHub repo.

**Milestones:**

- ✓ M8.1 — Add `github_repo: Optional[str]` and `decide_authors: frozenset[str]` to `ProjectConfig`
- ✓ M8.2 — Update `projects.yaml`: sparkeye gets `github_repo: jsuppe/sparkeye`, `decide_authors: [klathzazt]`
- ✓ M8.3 — Create `decide.py` module with `DecideError`, `DecideResult`, helpers
- ✓ M8.4 — Implement `_list_existing_adrs(repo)` via `gh api`; handle 404 (no `docs/decisions/` directory yet) → return []
- ✓ M8.5 — Implement `_next_adr_number(filenames)` (first unused 4-digit slot starting at 1; survives gaps)
- ✓ M8.6 — Implement `_slugify(text, max_len=60)` for ADR filenames
- ✓ M8.7 — Implement `summarize_turns(turns, model)` Ollama call returning 3 bullet lines
- ✓ M8.8 — Design ADR template: frontmatter (status, date, proposer, proposer_id, discord_url) + ## Decision / ## Rationale / ## Discussion log / ## Status history
- ✓ M8.9 — Implement `build_adr_markdown()` with template substitution
- ✓ M8.10 — Implement `open_decide_pr()`: gh-api end-to-end (no clone) — get base SHA → create branch ref → PUT file (auto-commits) → POST pull request
- ✓ M8.11 — Branch name `auto/decide-NNNN-<slug>-<ts>` so retries don't collide
- ✓ M8.12 — Register `/decide` slash command with `title: str` + `rationale: str` parameters
- ✓ M8.13 — Implement `_handle_decide`: project routing, github_repo presence check, allowlist check, validation
- ✓ M8.14 — Implement `_run_decide` worker: pull last 6 turns from `_conv_recent`, run summarize, run open_decide_pr
- ✓ M8.15 — Add per-project `_decide_locks` to prevent concurrent ADR-numbering races
- ✓ M8.16 — Verify `gh auth status` confirms admin/push on jsuppe/sparkeye

**Acceptance:** A user in the allowlist runs `/decide` → PR opens
against jsuppe/sparkeye in `docs/decisions/0001-<slug>.md`, bot
posts `📌 ADR #0001 → PR #N`. A user not in the allowlist gets an
ephemeral rejection naming the allowlist.

### Phase 8.1 — Conflict gating + `supersede:` parameter ✅ (2026-05-02)

**Goal:** `/decide` blocks decisions that contradict existing
live claims unless the proposer explicitly names what they're
superseding.

**Milestones:**

- ✓ M8.1.1 — Add `Ingestor.preview_conflicts(text, kind="authoritative", conversation_id=None)` method to `experiments/v03/ingest.py` — read-only conflict scan, writes nothing
- ✓ M8.1.2 — Implementation: extract claims, embed each, run RESOLVE_ENTITY (read-only) + RESOLVE_PRED (read-only); skip claims whose entity/predicate doesn't already exist
- ✓ M8.1.3 — For each resolved claim, run FIND_PRIOR_CLAIMS scoped to `kind="authoritative"`; decorate with episode source/metadata via UNWIND query
- ✓ M8.1.4 — Apply same trivial-paraphrase pre-check ingest_episode does (substring match either direction + matching polarity → skip judge)
- ✓ M8.1.5 — Run conflict_judge on each remaining prior; collect verdicts that say "supersedes"
- ✓ M8.1.6 — Return list of conflict dicts with new_claim, old_claim (with source/metadata), verdict
- ✓ M8.1.7 — Add `supersede: int = 0` parameter to `/decide` slash command
- ✓ M8.1.8 — Pre-PR conflict check in `_run_decide`: if conflicts AND supersede==0 → block
- ✓ M8.1.9 — Implement `_format_decide_conflict_block` (originally — superseded by 8.2)
- ✓ M8.1.10 — Implement `_format_decide_conflict_summary` for ADR `## Conflicts overridden` body section
- ✓ M8.1.11 — Implement `_format_old_claim_citation` — prefer `repo_path§section_slug` with GitHub URL when present
- ✓ M8.1.12 — Implement `_suggest_supersede_number` — extract ADR numbers from `docs/decisions/NNNN-` paths in conflict metadata, return min
- ✓ M8.1.13 — Update `build_adr_markdown` for `supersedes:` frontmatter, `## Supersedes` body section, supersede status-history line
- ✓ M8.1.14 — Update `open_decide_pr` to thread supersede + conflict_summary through to PR title prefix and body

**Acceptance:** `/decide` of "watchdog enabled in v1" without
supersede → blocked with conflict cited from PLAN.md§4.2; same
command with `supersede:1` → PR opens with `supersedes: 0001` in
frontmatter, `## Conflicts overridden` section in PR body.

### Phase 8.2 — Public conflict-block embeds ✅ (2026-05-02)

**Goal:** Conflict blocks are visible to the whole channel, not
just the proposer.

**Milestones:**

- ✓ M8.2.1 — Implement `_build_decide_block_embed()` returning a red `discord.Embed` (`0xCF3838`) with proposer/title in description, up to 3 conflicts as fields, override hint at bottom
- ✓ M8.2.2 — Replace ephemeral text followup with public embed in the conflict-block path
- ✓ M8.2.3 — Update success reply to surface override count: `📌 ... · N conflict(s) overridden` when `conflicts` was non-empty
- ✓ M8.2.4 — Verify permission rejections ("not in allowlist") and validation errors ("title is empty") stay ephemeral
- ✓ M8.2.5 — Footer carries truncated rationale so the user can copy-paste into the supersede retry without retyping

**Acceptance:** Blocked `/decide` in #sparkeye-demo posts a red
embed visible to everyone naming the conflict + override hint;
non-allowlisted user gets ephemeral rejection only they see.

---

## Phase 9 — Explicit justification edges (chain-of-thought as graph) ✅ (2026-05-03)

**Goal:** Make the implicit "X because Y" reasoning structure
queryable by adding `BECAUSE_OF` and `CONSIDERED` edges; expose
`/why` and `/depends-on` slash commands; detect drift on
foundations, not just on conclusions.

**Pre-work decisions (all resolved 2026-05-03):**

- ✓ M9.0a — **Extractor patterns: LLM-driven, not regex.** Trust the model to disambiguate causal-but-not-foundational "because" from real grounding. The grounding prompt has explicit DO / DON'T examples and a reject case ("we waited because we were tired" → no edge). Falls back to bare-claims if the model returns the wrong shape.
- ✓ M9.0b — **Back-fill: yes.** One-time ~20-min cost; without it `/why` and `/depends-on` return empty until enough new `/decide` ADRs accumulate. PLAN.md has lots of explicit "given X" structure that yields real BECAUSE_OF edges. Idempotent via MERGE so safe to re-run.
- ✓ M9.0c — **`:Decision` super-nodes: skip.** ADR Episodes already carry everything (`metadata.section_slug` identifies the file uniquely; SUPERSEDES handles supersession). Adding `:Decision` would double the representation. Revisit if Phase 9 queries become awkward.

**Milestones (implementation):**

- ✓ M9.1 — No schema DDL needed (Neo4j doesn't constrain relationship types). Edge types are documented inline in `chains.py` and `Ingestor.write_justifications` instead.
- ✓ M9.2 — Extended `experiments/v03/extract.py` with new method `extract_with_grounding(text, prior=None) → tuple[list, list]` returning (claims, justifications). New `_first_json_object` + `_parse_grounding_or_empty` + `_sanitize_justifications` helpers. Old `extract()` and `extract_with_context()` unchanged for back-compat.
- ✓ M9.3 — Added new `EXTRACTION_GROUNDING_PROMPT` constant. Asks for a single JSON object `{claims: [...], justifications: [{from_claim_idx, kind, target_subject, target_predicate, target_object, rationale, confidence}]}`. Includes three worked examples covering grounded decisions, plain assertions, and chitchat.
- ✓ M9.4 — Added `Ingestor.write_justifications(claims_with_ids, justifications, source_episode_id, observed_at, kind)` method. For each justification: embeds target S+P, runs RESOLVE_ENTITY + RESOLVE_PRED (read-only), then FIND_PRIOR_CLAIMS to locate the target Claim, then MERGE the BECAUSE_OF / CONSIDERED edge. Drops justifications whose target can't be resolved (no spurious nodes ever created). Returns counts.
- ✓ M9.5 — Wired into `ingest_episode` after the claim-write loop. Justifications are best-effort — exceptions get logged + swallowed so they never block the primary ingest. Stats accumulate in `Ingestor.stats` (`justifications_extracted` / `_resolved` / `_dropped` / `edges_written`).
- ⊘ M9.6 — Skipped per M9.0c.
- ✓ M9.7 — `/why <topic>` slash command in `driftgraph_bot.py` calling `chains_mod.walk_why()`.
- ✓ M9.8 — Cypher for /why in `chains.py`: `RESOLVE_TOPIC_TO_LIVE_CLAIM` (vector search Entity index → live Claim) followed by `WALK_BACKWARDS` (`SUPERSEDES|BECAUSE_OF*0..10` with each step's source episode joined). Renders as a green embed with `↩ supersedes` / `🪨 because of` labels per step.
- ✓ M9.9 — `/depends-on <adr>` slash command calling `chains_mod.walk_depends_on()`. Resolves ADR by number via `metadata.repo_path` substring match, then walks `BECAUSE_OF` forward up to 10 hops.
- ✓ M9.10 — Foundation-drift detection in `_process_message`: after the alerts loop, the bot fetches the just-superseded `claim_id`s via new `_fetch_old_claim_ids()` helper, then calls `chains_mod.find_foundation_drift()` to see if any of them are BECAUSE_OF targets. If so, emits a separate amber 🪨 embed per affected dependent.
- ✓ M9.11 — Amber `0xE6C200` embed style for foundation-drift alerts in `chains.build_foundation_drift_embed()`. Title: "🪨 Foundation drift — a downstream decision's grounding moved". One field per affected decision with the prior fact, the affected decision, the source citation, and the original grounding rationale.
- 🚧 M9.12 — Back-fill running. Script `backfill_justifications.py` re-extracts each of the 220 sparkeye episodes with the grounding-aware extractor, aligns extracted claims to existing claim_ids by (subject, predicate, [object]) matching, then writes BECAUSE_OF / CONSIDERED edges via the same `write_justifications` method. First edge already wrote within ~30s of starting.
- M9.13 — Test (post-back-fill): hand-write a `/decide` rationale containing "given that X is deferred to v2"; verify the new claim gets a BECAUSE_OF edge to the X-deferral claim on the next ingest.
- M9.14 — Test (post-back-fill): `/why safety watchdog` should return a chain mixing SUPERSEDES + BECAUSE_OF; `/depends-on 4` should list every claim grounded in PLAN.md §4 (POC v1 scope).

**Acceptance criteria:**
- A `/decide` PR's rationale containing "given that X is deferred to v2" produces, on next `/sync`, a BECAUSE_OF edge from the new claim to the X-deferral claim
- `/why safety watchdog` returns a numbered chain with each step's source
- `/depends-on 0005` returns dependent ADRs with hop count
- A new chat utterance contradicting a BECAUSE_OF target fires both a normal ⚠️ alert AND a foundation-drift alert tagging the dependent ADRs

---

## Phase 10 — Quality scoring (`/quality`) ✅ (2026-05-03)

**Goal:** Make graph quality measurable so future Phases 11 (gap
detection) and 12 (guided spec wizard) have something concrete to
optimize. Without a baseline, "is the graph good for inference?" is
a vibes question.

**Pre-work decisions (resolved 2026-05-03):**

- ✓ M10.0a — **Dimensions:** 5 graph-derivable booleans, equally weighted (mean = score). Skip "specificity" (no cheap proxy) and "stability" (would need supersede-rate tracking) for now; layer them in if the 5-dim score doesn't separate good from bad claims.
- ✓ M10.0b — **Aggregation:** per-claim atomic, mean-roll up to per-project. Per-entity / per-ADR rolls deferred until proven useful.
- ✓ M10.0c — **`/quality` UI:** public embed (not ephemeral). Project score + per-dimension breakdown + top-5 high + top-5 low. No persistent dashboard yet — query on demand.

**Milestones (implementation):**

- ✓ M10.1 — New module `quality.py` with `score_claim(row) → {score, dimensions}`, `compute_project_quality(ingestor) → report`, `build_quality_embed(report, project_name) → discord.Embed`.
- ✓ M10.2 — Single Cypher query `ALL_LIVE_CLAIMS_FOR_SCORING` pulls every live Claim with its source Episode metadata + `BECAUSE_OF` in/out degree (uses Neo4j 5's `COUNT { … }` subquery so per-claim row already has degree counts).
- ✓ M10.3 — `/quality` slash command in `driftgraph_bot.py` calling `quality_mod.compute_project_quality()` off the event loop.
- ✓ M10.4 — Embed builder with color tier (green ≥ 75%, amber 50–75%, red < 50%), per-dimension ASCII bars, claim one-liners with their score and missing-dimensions list.
- ✓ M10.5 — Validation against the live sparkeye graph: 1,436 live claims scored, overall 54.9%, dimension breakdown surfaced two real cleanup targets (incomplete claims, low groundedness).

**Acceptance:** `/quality` in #sparkeye-demo posts a colored embed
showing project score + dimension breakdown + 5 anchors + 5 cleanup
candidates. Numbers match what `compute_project_quality()` returns
when called directly from the CLI.

---

## Phase 11 — Gap detection (`/gaps` + 🛠 alerts) ✅ (2026-05-03)

**Goal:** Surface specific, actionable spec gaps that future inference
will benefit from filling — without requiring users to know what to
look for.

**Pre-work decisions (resolved 2026-05-03):**

- ✓ M11.0a — **Detector set:** four single-Cypher detectors for the first slice. Skip stale-proposed-ADRs (needs status-field tracking), drift-unresolved (needs chat-source SUPERSEDES distinction), near-canonicalization misses (O(N²) without vector pre-filter), foundation-stale ADRs (Phase 9 already does the on-supersede version).
- ✓ M11.0b — **Surfacing model:** `/gaps` on-demand (shows everything) AND periodic background scan (shows fresh findings only, per-project dedup with 24h cooldown). Same scan logic; different throttling.

**Milestones (implementation):**

- ✓ M11.1 — New module `gap_detector.py` with `scan_all(ingestor) → dict[detector, list[finding]]`.
- ✓ M11.2 — Cypher query `UN_GROUNDED_ADRS` — ADR Episodes (matched by `metadata CONTAINS '"repo_path": "docs/decisions/'`) whose Claims have zero outbound `BECAUSE_OF`.
- ✓ M11.3 — Cypher query `NO_ALTERNATIVES_DECISIONS` — same shape as M11.2 but for `CONSIDERED`.
- ✓ M11.4 — Cypher query `ORPHAN_ENTITIES` — `:Entity` with exactly 1 incoming claim. Returns the canonical name and the lone claim's source for context.
- ✓ M11.5 — Cypher query `CHAT_ONLY_HOT_ENTITIES` — `:Entity` with ≥3 chat-source claims (`coalesce(ep.kind, 'authoritative') = 'chat'`) and 0 authoritative-source claims. Promote-to-spec candidates.
- ✓ M11.6 — `_shape_*_finding()` per-detector formatters that produce a uniform finding dict with `key` (stable string for dedup) and `label` (short identifier). All findings include source citations where available.
- ✓ M11.7 — `build_gaps_embed()` brown 🛠 embed (`0x8B6F47`) with one section per non-empty detector. Each section includes a one-line "what to do" hint inline. Items capped at 5 per section with overflow note.
- ✓ M11.8 — `/gaps` slash command in `driftgraph_bot.py`. On-demand path. Always returns the full embed (even when empty findings → green "no gaps" message).
- ✓ M11.9 — Background `_gap_detector_loop` task started in `setup_hook`. Initial 60s delay, then scan every `GAP_SCAN_INTERVAL_MIN` minutes. Per-project cache `_gap_surfaced[project_name][finding_key] = surfaced_at_seconds`.
- ✓ M11.10 — Cache eviction: each scan iteration drops cache entries older than `GAP_SUPPRESS_HOURS` so cache size stays bounded.
- ✓ M11.11 — Filter to NEW findings only in the periodic path (the on-demand path ignores the cache); skip the embed entirely if no new findings.
- ✓ M11.12 — Env knobs in `.env.example`: `GAP_DETECTOR_ENABLED`, `GAP_SCAN_INTERVAL_MIN`, `GAP_SUPPRESS_HOURS`, `GAP_PER_DETECTOR_LIMIT`.
- ✓ M11.13 — Validated against the live sparkeye graph: 10 orphan entities surfaced (`"EXPIRED"/"SOON"`, `"Slim pickings"`, `"take a photo"` etc. — all chat-source one-offs that confirm the detector finds real anomalies); 0 ADR-related findings (no merged ADRs in the graph yet).

**Acceptance:** `/gaps` in #sparkeye-demo posts a brown 🛠 embed with
findings; background scan posts the same embed shape automatically
when new findings appear. Already-surfaced findings stay quiet for
24h. The on-demand path shows all findings; the periodic path shows
only new ones.

---

## Phase 12 — Guided `/spec` wizard ✅ (2026-05-03)

**Goal:** Help users author higher-quality ADRs by walking them
through the structured pieces (rationale, dependencies,
alternatives, falsifier) instead of asking for everything in one
shot. Output is structured ADR text that the Phase 9 extractor
turns into BECAUSE_OF / CONSIDERED edges on the next `/sync`.

**Pre-work decisions (resolved 2026-05-03):**

- ✓ M12.0a — **UX model: Discord threads.** `/spec start <title>` creates a thread under the invocation message; bot posts each prompt as a thread message; user replies in the thread. Threads keep the multi-turn flow visible to the team without locking the user out of the main channel. Ruled out: state-machine in main channel (intrusive), modal forms (max 5 fields, no follow-up logic, no mid-flow vector-search assist).
- ✓ M12.0b — **Question sequence (fixed for v1):** rationale → dependencies → alternatives → falsifier → confirm. Driving the sequence from gap-detector findings is parked for Phase 12.1+.
- ✓ M12.0c — **Graph edges via /sync, not direct write.** Wizard produces structured ADR text with explicit "Depends on:" and "Alternatives considered:" sections; the Phase 9 grounding-aware extractor reads them on the next `/sync` and writes BECAUSE_OF + CONSIDERED edges automatically. Cleaner separation: wizard produces text, graph derives structure.
- ✓ M12.0d — **Conflict handling: abort to `/decide supersede:N`.** Wizard is for green-field decisions only. If `preview_conflicts` fires at the confirm step, abort with a pointer to `/decide supersede:N` instead of trying to handle supersession inline.

**Milestones (implementation):**

- ✓ M12.1 — New module `wizard.py` with `WizardState` dataclass tracking thread_id, user_id, project_name, title, started_at, last_activity, step, and the four collected fields (rationale, dependencies, alternatives, falsifier).
- ✓ M12.2 — Six-state step machine: `awaiting_rationale` → `awaiting_dependencies` → `awaiting_alternatives` → `awaiting_falsifier` → `confirming` → `done`. Pure state transitions in `wizard.advance(state, reply_text) → (next_message, next_step)`.
- ✓ M12.3 — Step prompts: `INTRO_PROMPT` (greets + step 1), `STEP_PROMPTS` dict for steps 2–4, `_confirm_summary()` for step 5. `cancel_message()` / `expired_message()` / `wrong_user_message()` for the abort paths.
- ✓ M12.4 — `_split_list(text)` parses comma- or newline-separated free-form lists. Strips bullet markers. Returns [] for "none" / "n/a".
- ✓ M12.5 — Validation per step: rationale must be ≥10 chars; "skip" allowed only on falsifier; "cancel" works at any step.
- ✓ M12.6 — `compose_adr_rationale(state)` combines the four collected fields into the structured ADR text. Format: rationale paragraph → "**Depends on:**" bullet list → "**Alternatives considered:**" bullet list → "**Falsifier:**" paragraph. Sections omitted when empty.
- ✓ M12.7 — `/spec start <title>` slash command. Permission check (project routed, github_repo set, decide_authors allowlist), then posts a public message, creates a thread on it via `msg.create_thread(name=..., auto_archive_duration=60)`, registers `WizardState` in `bot._wizards`.
- ✓ M12.8 — `_route_wizard_message(msg)` called from `on_message` for thread messages with active wizard state. Returns True (handled) for any thread message that's part of a wizard, so normal ingest skips. Filters out wrong-user messages with an informational reply but doesn't advance state.
- ✓ M12.9 — Hooked into `on_message` BEFORE the project routing check — `if isinstance(msg.channel, discord.Thread) and msg.channel.id in self._wizards: handled = await self._route_wizard_message(msg); if handled: return`. Wizard messages never enter the normal ingest pipeline.
- ✓ M12.10 — Lazy expiration: `WizardState.is_expired()` checks `now - last_activity > WIZARD_TIMEOUT_S` (30 min). On next message in the thread, expired state is evicted with a timeout message.
- ✓ M12.11 — `_wizard_open_pr(state, channel)`: runs `Ingestor.preview_conflicts` against the wizard's title + composed rationale. If conflicts found → abort with `/decide supersede:N` pointer (auto-detected ADR number when applicable). Otherwise calls `decide.open_decide_pr` with the composed rationale and a "via /spec wizard" discussion summary; posts the public 📌 reply with the PR link.
- ✓ M12.12 — Validated end-to-end with a synthetic step-through: rationale → 2 dependencies → 2 alternatives → skip falsifier → yes → composed rationale matches the expected format with the structured sections in place.

**Acceptance criteria:**
- `/spec start <title>` opens a thread and posts step 1
- Each user reply advances the wizard with the right next prompt
- `cancel` aborts at any step with the proper message
- 30-minute idle → wizard evicted with timeout message on next thread post
- Final confirm `yes` opens a PR with rationale + Depends on + Alternatives + Falsifier sections in the ADR body
- After PR is merged + `/sync`, the Phase 9 grounding-aware extractor picks up the "Depends on" / "Alternatives considered" sections and writes BECAUSE_OF / CONSIDERED edges (no manual graph writes from the wizard)
- A wizard whose claims conflict with prior live claims aborts at confirm time with a pointer to `/decide supersede:N`
- Wizard Q&A messages don't get ingested as project claims (`on_message` short-circuits before routing)
- Other team members can post in the thread to comment but their replies don't advance the flow

**Future work (Phase 12.1+):**
- Drive question sequence from gap-detector findings: when the user starts a wizard, if Phase 11 has flagged this topic as having un-grounded ADRs in the graph, the wizard prompts more aggressively for the dependencies field
- Vector-search assist on the dependencies step: embed the user's free-text answer, surface 3 closest existing claims as confirmable suggestions ("did you mean X, Y, or Z?")
- Resume support: if the bot restarts mid-wizard, persist state to disk and resume from the last completed step

---

## Phase 13 — Loom integration adapter ✅ (2026-05-03)

**Goal:** Make Driftgraph cleanly consumable as the warranted-reason
substrate for `jsuppe/loom` (and future similar consumers), without
bolting Loom-specific assumptions into the chat-overlay codebase.
See `roadmap.md` Phase 13 for context. Loom-side handoff:
[`jsuppe/loom` PR #13](https://github.com/jsuppe/loom/pull/13).

**Pre-work decisions (resolved 2026-05-03):**

- ✓ M13.0a — **Boundary: HTTP.** aiohttp web server in-process with the discord.py event loop. Same Python interpreter, same Neo4j driver, no extra IPC. Library import path was the alternative; deferred until cross-process latency becomes a problem.
- ✓ M13.0b — **Validators: Loom-owned, end-to-end.** Driftgraph stores verdict + metadata as opaque blobs (`validator_id`, `validator_score`, `validation_metadata`). The philosophical apparatus stays in Loom's research turf; the graph mechanics stay in Driftgraph.
- ✓ M13.0c — **Retraction: triggers existing cascade.** Loom POSTs `retraction_target_claim_id` → Driftgraph sets `invalidated_at` on the target Claim → Phase 9's foundation-drift cascade fires automatically when downstream queries walk through. No new code for the cascade itself; the retraction endpoint just sets the timestamps.

**Milestones (implementation):**

- ✓ M13.1 — `"warrant"` is now a recognized value for `:Episode.kind`. The existing `FIND_PRIOR_CLAIMS` Cypher already filters by `coalesce(ep.kind, 'authoritative') = $kind` — passing `kind="warrant"` to `Ingestor.ingest_episode()` works without DDL changes (Neo4j is schemaless on relationship/node properties).
- ✓ M13.2 — Three optional properties added to `:Claim`: `validator_id` (string), `validator_score` (float), `validation_metadata` (JSON-encoded string). Set via a small `MATCH (c) SET ...` query inside the per-Claim ingest loop when `validator_metadata` is supplied to `ingest_episode`.
- ✓ M13.3 — `Ingestor.ingest_episode()` accepts new optional `validator_metadata: dict` kwarg. When set, the per-Claim writes attach `validator_id` / `validator_score` / `validation_metadata` to each newly-created Claim node. Old callers unaffected.
- ✓ M13.4 — New module `product/discord_demo/warrants_endpoint.py`. `aiohttp.web.Application` with `POST /warrants` and `GET /health` routes. Started from the bot's `setup_hook` via `start_warrants_server(bot, host, port, secret)`; runs on the same asyncio event loop as discord.py.
- ✓ M13.5 — HMAC-SHA256 signature verification (`X-Hub-Signature-256` header, GitHub-style `sha256=<hex>` format). Verified via `hmac.compare_digest`. Bad / missing signature → 401 before any other processing.
- ✓ M13.6 — `quality.py` extended with `logically_complete` as a 6th `DIMENSIONS` entry. `score_claim()` now reads `validator_id` + `validator_score` from the row and sets `logically_complete = bool(validator_id) and validator_score >= 0.7`. `_missing_dims()` short label is `logic`. Score denominator went from 5 to 6 — a meaningful behavior change: pre-Phase-13 claims max out at 5/6 = 83%.
- ✓ M13.7 — `chains.WALK_BACKWARDS` now returns `validator_id` and `validator_score` per step. `build_why_embed` renders `_validated by_ **<id>** (score X.XX)` after the rationale when present.
- ✓ M13.8 — New `compute_warrant_quality()` and `build_warrants_embed()` in `quality.py`. Scoping query filters `WHERE ep.kind = 'warrant'`. Embed includes a per-validator breakdown ("Toulmin@v1: N claims, mean structural X%, mean validator Y.YY"). New `/warrants` slash command in `driftgraph_bot.py` calls this.
- ✓ M13.9 — Per-project `loom_enabled: bool` field added to `ProjectConfig`. `loom_writers` allowlist (originally proposed) was simplified to a single global HMAC secret + per-project opt-in flag, since the HMAC secret already proves the request comes from a trusted Loom instance — adding a second identity layer would have been redundant for the prototype. Sparkeye opted in (`loom_enabled: true` in `projects.yaml`).
- ✓ M13.10 — `docs/loom-integration.md` covers full contract: endpoint URLs, auth (HMAC + opt-in), request schema, response codes, retraction semantics, smoke-test commands, surfacing in bot commands, known limitations.
- ✓ M13.11 — Smoke-tested end-to-end with curl: valid HMAC → 201 Created with `episode_id` and `claim_id`; invalid HMAC → 401; the smoke claim landed in Neo4j as `kind="warrant"` with `validator_id="smoke@v1"` and `validator_score=0.9`. `/warrants` shows it; `/quality` reflects the new 6th dimension (project-wide overall dropped from 54.9% to 45.8% as expected — pre-Phase-13 claims have no validator and now max at 5/6).
- ✓ M13.12 — **Side-fix:** `_handle_why` had been accidentally renamed to `_handle_quality` in a prior edit (since at least Phase 10), shadowing the real `_handle_quality` handler. Bot was wiring the `/quality` slash command but invoking the `/why` body. Fixed during Phase 13's edits because the Phase 13 wiring needed a clean `_handle_quality` to insert `_handle_warrants` next to.

**Acceptance criteria:**

- Loom can `POST /warrants` with a Toulmin-validated payload; the bot logs the ingest, the claim appears in the project's graph as `kind="warrant"`, and the validator metadata shows up in `/why` and `/quality`.
- A retraction `POST /warrants {retraction_target: <claim_id>}` causes the target to be superseded; if the retracted claim was a `BECAUSE_OF` target, the existing foundation-drift cascade fires automatically.
- An invalid HMAC signature returns 403 without ingest.
- A non-allowlisted project / writer returns 403 without ingest.
- `/warrants` slash command in `#sparkeye-demo` shows zero warrants until Loom is wired up; once wired, shows the warrant subset's quality.
- The new `logically_complete` dimension in `/quality` only counts warrant-kind claims with `validator_score >= 0.7`.

**Open Loom-side questions (parked, but tracked here for visibility):**

- Which scaffold first? Recommended: Toulmin × `loom extract` rationale (closest test of the ratchet hypothesis).
- Validator output schema: `{validator_id, score, passes: bool, critical_questions: [{q, a}], extracted_warrants: [SPO triples]}`. The `extracted_warrants` field maps to BECAUSE_OF edges Driftgraph will write.
- Trust boundary: if Loom's Toulmin validator falsely admits a bad warrant, Driftgraph faithfully records it. Mitigations belong on Loom's side (validator self-tests, periodic re-validation). Driftgraph's role is to record what Loom asserts, not to second-guess.

---

## Phase 14 — Rationale embedding (Level A) ✅ (2026-05-07)

**Goal:** make edge rationale text (`SUPERSEDES.rationale`,
`BECAUSE_OF.rationale`, `CONSIDERED.rationale`) semantically
findable via vector search, not just walkable from a known node.
Closes the Phase 13 era gap where "false-positive risk" doesn't
match the SUPERSEDES rationale "deferred because false-positive
risk would erode trust."

Out of scope: decomposing rationale into sub-claims (Level B) or
promoting rationale to first-class `:Rationale` nodes (Level C).
Both are bigger moves; Phase 14 is the cheap infrastructure that
generates the observational data to decide whether B or C are
worth the migration cost.

**Pre-work decisions:**

- ✓ M14.0a — **Embed timing.** Recommend at edge-write time. Edge writes happen during ingest/judge paths that already cost 5–15s each; +50ms per embedding is in the noise. Deferred-batch alternative trades real-time visibility for marginally lower per-write cost — not worth it.
- ✓ M14.0b — **Embedding model.** Recommend the same `mxbai-embed-large` (1024-d) used everywhere else. Avoid introducing a second embedding model into the stack.
- ✓ M14.0c — **Failure handling.** Embedding is best-effort. If Ollama is down or the embed call fails, the edge still writes with `rationale` text but `rationale_emb` stays NULL. Back-fill catches up later. Hard-fail on embedding would be wrong — the edge structure is more important than the search affordance.
- ✓ M14.0d — **Back-fill scope.** Recommend re-embed all existing edges with non-empty rationale + missing embedding. ~5–10 min llama time on the ~30 existing BECAUSE_OF edges in sparkeye plus N SUPERSEDES (mostly chat-side; small).

**Milestones (implementation):**

- ✓ M14.1 — Add three vector index DDL statements to `experiments/v03/schema.py`'s `VECTOR_INDEXES` list: `supersedes_rationale_vec`, `because_of_rationale_vec`, `considered_rationale_vec` — all 1024-d cosine on `rationale_emb`. `init_schema()` picks them up automatically.
- ✓ M14.2 — Extend `SUPERSEDE` Cypher in `experiments/v03/ingest.py` to also SET `r.rationale_emb = $rationale_emb` when the property is supplied. Caller (`ingest_episode`) embeds the rationale before calling.
- ✓ M14.3 — Same change for `Ingestor.write_justifications`'s MERGE block — the `BECAUSE_OF` / `CONSIDERED` edges get their rationale_emb at write time.
- ✓ M14.4 — Same change for the direct-MERGE in `warrants_endpoint._ingest_warrant`'s `target_claim_id` path. Loom-supplied rationales get embedded.
- ✓ M14.5 — Helper `Ingestor._embed_rationale(text) → list[float] | None` that wraps the embed call with try/except and returns None on failure. Single point of failure-handling for all edge-write call sites.
- ✓ M14.6 — New script `product/discord_demo/backfill_edge_rationale_emb.py` analogous to the existing `backfill_justifications.py`. Cypher: find all edges of the three types where `rationale IS NOT NULL AND rationale <> '' AND rationale_emb IS NULL`. Embed each, MERGE the `rationale_emb` property by edge id (`MATCH ()-[r]->() WHERE id(r) = $eid SET r.rationale_emb = $emb`).
- ✓ M14.7 — New module-level Cypher in `chains.py`: `RECALL_RATIONALES_SUPERSEDES`, `RECALL_RATIONALES_BECAUSE_OF`, `RECALL_RATIONALES_CONSIDERED` (or a single union query). Each does `CALL db.index.vector.queryNodes('<edge>_rationale_vec', $k, $emb)` against the edge index, then MATCH the edge endpoints + source episode and return shape suitable for embed rendering.
- ✓ M14.8 — New helper `chains.search_by_rationale(ingestor, query_text, k=10) → list[dict]` that embeds the query, runs the three recall queries in parallel (or sequentially), and returns a unified ranked list across edge types.
- ✓ M14.9 — New slash command `/rationale-search <query>` in `driftgraph_bot.py`. Calls `search_by_rationale` and renders results as a brown 🔍 embed (color distinct from the existing 8 styles): one section per matched edge with the rationale text, edge type, both endpoint claim subjects, score.
- ✓ M14.10 — Read-API extension: new endpoint `GET /rationales/search?project=<n>&q=<text>&k=<int>&edge_type=<all|supersedes|because_of|considered>` (Bearer-auth like the other GETs). Returns the same shape `search_by_rationale` produces. Loom can use this to find "what rationale-text in our graph mentions X?" without scanning text or duplicating the embedding model.
- M14.11 — (deferred to Phase 15.x) Update `chains.build_why_embed` to optionally surface "related rationales" — when the direct walk returns < 3 steps, supplement with the top 2 rationale-similarity matches so `/why` doesn't return a single-step chain when there's clearly more nearby reasoning.
- M14.12 — (in flight) Loom doc update: append a short section to PR #13's doc covering the new endpoint + the recall semantics it gives Loom.
- M14.13 — (pending bot restart) Smoke tests:
  - Run back-fill, verify all existing rationale-bearing edges get `rationale_emb` set
  - `/rationale-search "false-positive risk"` returns the SUPERSEDES edge from the watchdog conversation (assuming such a SUPERSEDES exists)
  - `GET /rationales/search?q=...&project=sparkeye` returns the same results
  - `/why` for a topic with thin direct chain shows a "related rationales" section

**Acceptance criteria:**
- All edges with non-empty rationale have `rationale_emb` populated (verifiable via `MATCH ()-[r:BECAUSE_OF|SUPERSEDES|CONSIDERED]->() WHERE r.rationale <> '' RETURN count(r) AS total, count(r.rationale_emb) AS embedded` — both numbers should match)
- Three new vector indexes exist (`SHOW INDEXES` lists them)
- Vector search across edge rationales returns relevant matches; results include edge type, endpoint claim_ids, source episode, and the rationale text
- New slash command + HTTP endpoint surface the search to humans + Loom respectively
- Phase 14 doesn't change any existing behavior — old `/why`, `/depends-on`, `/quality`, `/gaps`, etc. work identically

**What Phase 14 generates that informs B vs C:**

After Phase 14 ships and runs for a while, two pieces of data emerge that inform whether to invest in Level B (decompose to sub-claims) or Level C (promote to first-class `:Rationale` nodes):

1. **How often does rationale-search return useful results that the existing claim/episode searches missed?** If frequently, rationale text contains substantive content not captured by extracted claims → Level B is worth it (turn that content into sub-claims for richer recall).
2. **How often do queries want to operate on rationales as objects (compare two rationales, count rationales per validator, find rationales shared across decisions)?** If frequently, Level C's first-class node is worth the migration cost.

If neither pattern emerges, Level A is sufficient and we never need B or C.

---

## Phase 15.0 — Alert enrichment ✅ (2026-05-07)

**Goal:** make the existing ⚠️ contradiction and 🪨 foundation-
drift embeds actionable. Today they show the conflict but neither
the system's reasoning (the SUPERSEDES rationale was written but
never rendered) nor what the user should do next. Phase 15.0
spends Phase 14's rationale-similarity capability where users
actually live.

**Milestones (implementation):**

- ✓ M15.0.1 — `_build_alert` in `driftgraph_bot.py` renders SUPERSEDES `rationale` text as a "Why this drifts" field (was previously written-and-never-shown).
- ✓ M15.0.2 — `_build_alert` adds an explicit "To resolve, pick one" footer with `/decide supersede:N` (when prior came from an ADR — detected by `docs/decisions/NNNN-` regex on `metadata.repo_path`) or `/decide title:/rationale:` (otherwise), `/why "<topic>"` for chain walk, and a reply-or-jump-to-prior-speaker hint.
- ✓ M15.0.3 — Best-effort related-rationale lookup at the alert call site: keyed off `topic + new_object` (not the just-written rationale itself, to avoid tautological self-match), runs `chains.search_by_rationale(k=2, tau=0.62)` in a thread, filters out the (new_claim, old_claim) edge we just wrote, attaches results to `a["related_rationales"]`.
- ✓ M15.0.4 — `_build_alert` renders `related_rationales` as a "Related reasoning elsewhere" field with one bullet per match: edge type, similarity score, rationale text (140-char clip), and the source → target subjects.
- ✓ M15.0.5 — `chains.build_foundation_drift_embed` gains a `related_rationales` parameter. Caller pre-fetches keyed off the first affected dependent's `dep_subject + dep_object` (analogous logic to the alert path).
- ✓ M15.0.6 — `build_foundation_drift_embed` renders the same "Related reasoning elsewhere" field plus a resolution-path footer with ADR-update / `/why` walk / thread-reply suggestions.
- M15.0.7 — (pending bot restart) Smoke tests:
  - Force a contradiction in sparkeye chat; observe the new embed shape rendering all four enrichments (rationale, resolution paths, related reasoning when matches exist, earlier readings)
  - Force a foundation-drift event; observe the equivalent enrichments on the amber embed
  - Confirm graceful degrade: turn off the embedder (or use empty rationale text) and verify the basic alert still posts without "Related reasoning elsewhere"

**Acceptance criteria:**
- ⚠️ alerts now include a "Why this drifts" field whenever `SUPERSEDES.rationale` is non-empty
- ⚠️ and 🪨 alerts both include a resolution-path footer
- "Related reasoning elsewhere" surfaces when matches exist above tau=0.62, and is silently absent otherwise
- Failure modes (Ollama down, tau filters out everything, empty rationale text) leave the basic embed intact — no exceptions bubble to the user

---

## ⏰ Calendar item — Neo4j Enterprise license decision (~2026-06-01)

**Goal:** Have a non-trial license in place before the 30-day
evaluation expires.

**Milestones:**

- ✓ C.1 — Schedule reminder agent: one-shot routine `trig_01SUJ1Y1EVDBjA9TRcF1YW6w`, fires 2026-05-22 at 13:00 UTC, opens a license-decision PR against jsuppe/sdr-graph-memory
- C.2 — When agent fires: review its PR, decide path (a/b/c), comment on PR with the decision
- C.3 — If path (a) Developer Edition: apply at <https://neo4j.com/developer/dev-edition/>; lead time uncertain — start by 2026-05-23 to leave buffer
- C.4 — Receive license file from Neo4j (estimated 2-5 business days)
- C.5 — `neo4j-admin server license --accept-commercial --license-path <file>` against the existing install
- C.6 — Restart Neo4j (`Ctrl-C` console + `bin/neo4j console` again, or `neo4j stop && neo4j start`)
- C.7 — Verify `SHOW DATABASES` lists driftgraph + sparkeye still online; verify bot reconnects cleanly
- C.8 — Update `docs/neo4j-setup.md` with the new license path; commit + close the agent's PR
- C.9 — If path (a) is NOT taken (e.g., license application denied): decide between (b) commercial purchase or (c) per-project Community containers, and execute accordingly

**Acceptance:** Bot continues to function after 2026-06-01;
`SHOW DATABASES` confirms multi-database still works.

---

## How to use this doc

- Reference milestones by ID in commits and PRs (e.g., "Phase 4 M4.7 — implement suppression rules")
- When a planned milestone ships, flip its bullet to ✓ and add a date on the parent phase if all its milestones are now done
- Add new milestones to existing planned phases freely as the work clarifies — but don't renumber existing ones (M4.7 stays M4.7 even if M4.6 is split)
- Don't decompose work that hasn't been committed to (the "Discussed but not on roadmap" items stay in `roadmap.md` only)
- Phase numbers are stable forever; sub-phase numbers (8.1, 8.2) get added as needed
