# Work log

Append-only, paragraph-per-session record of what happened in
each Driftgraph Discord-demo working session. Sister doc to the
`roadmap.md` changelog: the changelog records what *shipped*; the
work log records what we *did*, including scoping work, debugging,
methodology discussions, and dead ends that wouldn't otherwise
have a paper trail. New entries go at the bottom.

Convention adopted 2026-05-07 to mirror the same practice on the
Loom side.

---

## 2026-05-02 — Phases 0-4 + 8 shipped (retroactive) — multi-project routing

> Retroactive entry reconstructed from `memory/reference_discord_demo.md`
> on 2026-05-23. The work-log convention wasn't adopted until 05-07,
> so this is a summary, not a session narrative.

Discord-demo bot landed with multi-project routing as the central
architectural choice: one process, one Caspar bot token, many
isolated project graphs via Neo4j Enterprise multi-database.
`projects.yaml` keyed on `(guild_id, channel_id) → project →
neo4j_database` is the routing table. `Ingestor` and `schema.py`
both take a `database=` kwarg.

Installed Neo4j Enterprise 5.26.25 at
`v03_local/neo4j-enterprise-5.26.25/`, password `v1daypw_local`,
30-day evaluation license expiring ~2026-06-01. Provisioned
databases `system`, `neo4j`, `driftgraph`, `sparkeye`. Bot
connects to Magi guild `1469443982424543446`, routes
`#sparkeye-demo` (channel `1500016121586122915`) to the
`sparkeye` DB. Caspar bot id `1469441440475250937`. Message
Content Intent ON.

Three slash commands at this point: `/log` (manual entry, slash
fallback), `/sync` (pull repo + ingest), `/decide` (open ADR PR
via `gh api`). Per-project `decide_authors` allowlist (seeded
with `klathzazt` for sparkeye); ADRs land at
`docs/decisions/NNNN-slug.md` in the target repo. Notification
styles: ⚠️ contradiction, 📚 relevance, 💬 mention answer.

**Phase 6 gh-token gotcha** caught here: the local `gh` CLI is
authed with scopes `admin:public_key gist read:org repo` —
NOT `workflow`. Any PUT to `.github/workflows/` via `gh api`
returns HTTP 404. `gh auth refresh -s workflow` unblocks
workflow-file PRs. `/decide` is unaffected (writes to
`docs/decisions/`, not `.github/`).

---

## 2026-05-03 — Phases 5, 9-13 shipped (retroactive) — six phases in a day

> Retroactive entry reconstructed from
> `memory/reference_discord_demo.md` and
> `memory/reference_loom_integration.md` on 2026-05-23.

Six phases shipped in a single day, each adding a primitive to the
graph or a new bot surface.

**Phase 5** — Layer-2 conversation aboutness 🧭. Hybrid trigger
(8-message counter OR 3-minute idle, ≥3 messages minimum). New
violet embed style.

**Phase 9** — Justification edges and chain-of-thought commands.
New module `chains.py` (walk_why / walk_depends_on /
find_foundation_drift + embed builders). `extract.py` extended
with `extract_with_grounding()` returning `(claims,
justifications)`. `Ingestor.write_justifications()` MERGES
`BECAUSE_OF` / `CONSIDERED` edges (read-only target resolution;
drops when target not in graph). New slash commands `/why <topic>`
and `/depends-on <adr>`. Back-fill script
`backfill_justifications.py` runs the new extractor over existing
220 sparkeye episodes (idempotent via MERGE; ~20-40 min).
Decisions: LLM-driven extraction (not regex), back-fill yes, skip
`:Decision` super-nodes for now. 🧬 green embed.

**Phase 10** — Quality scoring + `/quality` slash command. New
module `quality.py` with `score_claim()`,
`compute_project_quality()`, `build_quality_embed()`. Five
graph-derivable boolean dimensions equally weighted: completeness,
provenance, confidence, groundedness (BECAUSE_OF out), linkability
(BECAUSE_OF in). Public embed with per-dimension ASCII bars + top
5 anchors + top 5 cleanup candidates. First baseline on sparkeye =
54.9% across 1,436 live claims. Two visible weaknesses: ~27% of
claims missing `object_text` (older extractor outputs),
groundedness only 1.3% (will grow as `/decide` rationales
accumulate).

**Phase 11** — Gap detection + 🛠 alerts. New module
`gap_detector.py` with `scan_all()` running 4 detectors
(`un_grounded_adrs`, `no_alternatives_decisions`, `orphan_entities`,
`chat_only_hot_entities`). Two entry points: `/gaps` slash command
(on-demand, shows everything) and `_gap_detector_loop` background
task (every 60 min, per-project surfaced-cache with 24h cooldown).
Brown 🛠 embed `0x8B6F47`. Env knobs: `GAP_DETECTOR_ENABLED`,
`GAP_SCAN_INTERVAL_MIN`, `GAP_SUPPRESS_HOURS`,
`GAP_PER_DETECTOR_LIMIT`. First scan on sparkeye: 10 orphan
entities (chat-source one-offs), 0 ADR-related (no merged ADRs
yet).

**Phase 12** — Guided `/spec` wizard. Multi-turn Discord-thread
flow asking for rationale → dependencies → alternatives →
falsifier → confirm. Wizard composes structured ADR text; the
Phase 9 grounding-aware extractor turns "Depends on:" /
"Alternatives considered:" sections into `BECAUSE_OF` /
`CONSIDERED` edges on the next `/sync` (no direct graph writes
from the wizard). Conflict gate at confirm time aborts to
`/decide supersede:N` for non-green-field decisions. New module
`wizard.py`. `_route_wizard_message` short-circuits `on_message`
so wizard Q&A doesn't pollute the project graph. 30-min idle
timeout. Same `decide_authors` allowlist as `/decide`.

**Phase 13** — Loom integration (warranted-reason substrate). New
module `warrants_endpoint.py` runs an aiohttp server in-process
with the bot. `POST /warrants` accepts a JSON payload (project,
validator_id, validator_score, validator_metadata, claim_text,
rationale, justifications, retraction_target_claim_id),
HMAC-verified via `LOOM_WEBHOOK_SECRET`, gated by per-project
`loom_enabled: true` in `projects.yaml`. New `kind="warrant"`
Episode kind; `:Claim` gains `validator_id` / `validator_score` /
`validation_metadata` properties (set inside
`Ingestor.ingest_episode` via the new `validator_metadata`
kwarg). `quality.py` extended with a 6th dimension
`logically_complete` (validator score ≥ 0.7). New `/warrants`
slash command + `compute_warrant_quality()` +
`build_warrants_embed()`. `/why` (chains.py) surfaces validator
metadata per chain step. Smoke-tested end-to-end with curl;
sparkeye opted in. Docs at
`product/discord_demo/docs/loom-integration.md`. First read after
ship: project-wide `/quality` dropped from 54.9% → 45.8%
because pre-Phase-13 claims have no validator and now max at 5/6 —
expected and correct.

**Side-fix during Phase 13:** `_handle_why` had been silently
renamed to `_handle_quality` since Phase 10, shadowing the real
quality handler. Repaired during Phase 13 edits.

End-of-day bot state: 10 slash commands, 10 notification colors,
two background loops (`_gap_detector_loop`, idle-aboutness),
Layer-2 aboutness watching, warrants endpoint live on port 8080.

---

## 2026-05-05 — Phase 13.5 + 13.5b shipped (retroactive) — substrate read API + push webhook

> Retroactive entry reconstructed from
> `memory/reference_loom_integration.md` on 2026-05-23.

Substrate-side delivery for Loom's M13.5 inbound channel.

New module `webhook_dispatcher.py`. Read endpoints in
`warrants_endpoint.py`:
- `GET /claims/{id}?project=<n>` — Bearer-auth → claim row with
  `foundation_drifted` bool
- `GET /projects/{n}/foundation-drift` — Bearer-auth → drifted
  claims list
- `POST /claims/lookup` — HMAC-over-body → batch lookup

Push events (HMAC-signed, fire-and-forget, no retry, sent to
`loom_drift_webhook` URL per project in `projects.yaml`):
- `foundation_drift_detected`
- `claim_superseded`
- `claim_invalidated`

Both flows end-to-end smoke-tested with a tiny aiohttp catcher
(`sdr-benchmark/_webhook_catcher.py`, listens on
`127.0.0.1:9001/drift-events`, HMAC-verifies, logs payload). The
catcher is the canonical local test target; not the substrate
itself.

**Side-fix:** the bot's `_fetch_alerts` Cypher now also returns
`old.claim_id` and `new.claim_id` (previously missing — needed for
the `claim_superseded` event payload).

Loom L1 + L2 outcome shipped on the Loom side (commits `15a2bb6`,
`72b3b0c` on `jsuppe/loom` main):
- L1 acceptance: substrate /health reachable, Python wrapper
  produces same result as curl, `push_retraction` returns
  200 + `supersedes_edges_written: 1`
- L2 on qwen3.5: 0/5 false positives canary, 31.6% (6/19) pass
  band — inside 30-60%, bimodality 8.50 with ZERO entries in
  the muddled middle (validator confidently discriminates)
- Live in Driftgraph `project=sparkeye`: 6 toulmin@v1 episodes
  (18 claims), 3 toulmin@v0 episodes (9 claims), 1 retraction

Doc bug fix shipped (commit `4efac368` on PR branch): `echo -n`
in the curl smoke test was unreliable on Git-Bash for Windows —
switched to `printf '%s'` AND added a Python-based HMAC option as
the recommended cross-shell path.

L3 (Falsifiability + retraction trigger) green-lighted at this
point. Loom dev waiting on no further substrate changes.

---

## 2026-05-07 — Phase 14 + 15.0 shipped as one connected delivery

Picked up from a context-compacted continuation of the May 6 design
conversation about rationale encoding. Plan going in was Stage A
(Phase 14 substrate) → B (search surface) → C (Phase 15.0 alert
enrichment) → D (docs + smoke tests).

Stage A added 3 vector indexes on edge `rationale_emb` properties
to `experiments/v03/schema.py`, an `Ingestor._embed_rationale`
best-effort helper, and FOREACH-guarded writes at every SUPERSEDE
/ BECAUSE_OF / CONSIDERED call site (`experiments/v03/ingest.py`
plus the direct-target MERGE in `warrants_endpoint._ingest_warrant`).
Created `backfill_edge_rationale_emb.py` for existing edges. Stage
B added `chains.search_by_rationale`, the `RECALL_RATIONALES`
Cypher dict, the `/rationale-search` slash command (rust 🔍), and
the `GET /rationales/search` HTTP route on the existing warrants
port.

Stage C took a deliberate design call on the rationale-similarity
matches in alerts: keyed the search off `topic + new_object`
(contradiction alert) or `dep_subject + dep_object` (foundation
drift) rather than the just-written SUPERSEDES rationale itself
— otherwise the search would tautologically self-match. Belt-and-
braces edge filter on the (new_claim, old_claim) pair excludes
the just-written edge. Used tau=0.62 in alert enrichment vs
tau=0.55 default for the search surface to keep the "Related
reasoning elsewhere" field tight. Also surfaced the SUPERSEDES
rationale itself as "Why this drifts" — that field had been
written to the edge but never rendered; it's the system's actual
verdict text and was a wasted UX surface. Added a "To resolve"
footer with `/decide supersede:N` (when prior came from an ADR,
detected by `docs/decisions/NNNN-` regex on `metadata.repo_path`)
or `/decide title:/rationale:` otherwise.

Stage D: bumped Phase 14 to ✅ in `roadmap.md` and `milestones.md`;
added Phase 15.0 ✅ section with M15.0.1–7 milestones; updated
`memory/reference_discord_demo.md` to a 10-slash-command / 10-color
state; appended a `Phase 14 — GET /rationales/search` section to
`loom-integration.md` for the Loom side. Stopped the running bot
(PID 46692), ran the back-fill (655/655 edges embedded — 580
SUPERSEDES + 66 BECAUSE_OF + 9 CONSIDERED — in 26s), restarted,
verified the 3 indexes existed and edge embedding coverage was 100%.

**Bug surfaced during smoke test (worth flagging for future Cypher
work).** First HTTP smoke-test got 200 OK with empty `results`
across every query, even when the query string was a literal
substring of an existing rationale. Direct Cypher probing showed
that `db.index.vector.queryNodes` rejects a relationship-property
vector index with an explicit error: "is an index on RELATIONSHIP,
so it cannot be queried for nodes." Neo4j 5 has *separate*
procedures for node-prop vs rel-prop vector indexes —
`queryRelationships` is the one for our edge indexes, and it
yields `relationship` (not `node`). Patched all three Cypher
templates in `chains.RECALL_RATIONALES` to use `queryRelationships`
and `startNode(r)` / `endNode(r)` for endpoint access, restarted,
re-tested. Now returning relevant matches across all three edge
types (e.g., "auto-upload on wifi" → 0.901 SUPERSEDES match, "voice
button" → 0.875 SUPERSEDES match, "requirements.md" → 0.815
CONSIDERED match). The compile-check pipeline doesn't catch this
class of bug — runtime Cypher procedure mismatches need actual
end-to-end smoke tests, not just import-and-syntax checks.

User flagged the lack of a per-session work log mid-session — the
roadmap changelog is per-ship-only and loses the scoping /
debugging / methodology work that doesn't bundle into a phase
ship. Adopted the Loom-side convention (this file + per-session
auto-memory `type: project` entry). Today's session is the first
entry, written retroactively at the user's ask.

Code is on disk and live in the running bot but **not git-committed
yet**.
