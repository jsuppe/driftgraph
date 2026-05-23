# Phase 13 — Loom integration adapter

This doc covers how Loom (or any external philosophical-validator
system) posts validated warrants to Driftgraph and how those
warrants surface in the bot's existing query commands.

The big picture is in
`product/discord_demo/docs/roadmap.md` Phase 13. The handoff
narrative is in [`jsuppe/loom`'s `experiments/philosophical-scaffolds/README.md`](https://github.com/jsuppe/loom/tree/claude/philosophical-llm-reasoning-wjmyj/experiments/philosophical-scaffolds).

## What "warrant" means here

A **warrant** is a Claim that's been admitted by an external
validator — typically Loom's Toulmin / falsifiability / Hegelian /
etc. scaffold. In the graph it's the same `:Claim` node type as
chat-extracted or repo-extracted claims, with three extra
properties:

- `validator_id` (e.g. `"toulmin@v1"`)
- `validator_score` (float 0–1)
- `validation_metadata` (free-form JSON, stored as a string)

And the parent `:Episode` has `kind = "warrant"` (alongside the
existing `"chat"` and `"authoritative"`).

Tier isolation: warrants only check for contradictions against
other warrants in the same scope (same as `kind` filtering on chat
and authoritative claims today). A chat utterance contradicting a
warrant won't fire `SUPERSEDES` — that's intentional. If you want
chat to override a warrant, the human goes through `/decide
supersede:N` like any other deliberate supersession.

## Endpoint

```
POST http://<bot-host>:<WARRANTS_PORT>/warrants
GET  http://<bot-host>:<WARRANTS_PORT>/health
GET  http://<bot-host>:<WARRANTS_PORT>/rationales/search
GET  http://<bot-host>:<WARRANTS_PORT>/claims/<claim_id>          (Phase 13.5)
GET  http://<bot-host>:<WARRANTS_PORT>/foundation_drift           (Phase 13.5)
POST http://<bot-host>:<WARRANTS_PORT>/claims/lookup              (Phase 13.5)
```

Default `WARRANTS_PORT=8080`, default bind `127.0.0.1`. Loom is
expected on the same host (or behind a tunnel). Set
`WARRANTS_BIND=0.0.0.0` only after vetting the auth + network
surface.

The endpoint is **silently disabled** when `LOOM_WEBHOOK_SECRET`
is empty in `.env`. The bot logs:

```
WARNING: Phase 13 warrants endpoint NOT started — LOOM_WEBHOOK_SECRET is empty.
```

Set the secret + restart to enable.

## Authentication

Two-layer auth, both must pass:

1. **HMAC-SHA256 signature.** Loom signs the raw request body with
   `LOOM_WEBHOOK_SECRET` and includes:
   ```
   X-Hub-Signature-256: sha256=<hex digest>
   ```
   We `hmac.compare_digest` against the expected. Any mismatch →
   401.

2. **Per-project opt-in.** The POST body's `project` field must
   match a project in `projects.yaml` that has
   `loom_enabled: true`. Without opt-in → 403, even with a valid
   signature.

Sparkeye is opted in by default in this prototype. Other projects
need explicit opt-in.

## Request schema

```json
{
  "project": "sparkeye",
  "validator_id": "toulmin@v1",
  "validator_score": 0.84,
  "validator_metadata": {
    "critical_questions": [
      {"q": "What's the data?", "a": "PLAN.md §4.2 …"},
      {"q": "What's the warrant?", "a": "…"}
    ]
  },
  "claim_text": "Chest mount hardware is Pixel 8 wide-lens primary",
  "rationale": "Best wide-lens-on-budget. Aligns with PLAN §7.1.",
  "justifications": [
    {
      "kind": "because_of",
      "target_subject": "Android target",
      "target_predicate": "is",
      "target_object": "POC v1 platform",
      "rationale": "follows from the Android-first scope decision",
      "confidence": 0.9
    }
  ],
  "retraction_target_claim_id": null
}
```

Required fields:
- `project` — must match a `loom_enabled: true` project
- `validator_id` — non-empty string
- `validator_score` — number, will be clamped to [0, 1]
- One of: `claim_text` (for new warrants) OR `retraction_target_claim_id` (for retractions)

Optional fields:
- `rationale` — recommended for new warrants
- `validator_metadata` — anything you want preserved (audit trail)
- `justifications` — `kind="because_of"` or `"considered"`; written
  as graph edges by the existing Phase 9 path if the targets exist
  in the graph (resolved by RESOLVE_ENTITY + RESOLVE_PRED at
  current thresholds — read-only, no spurious entity creation)

## Responses

**201 Created** — new warrant ingested:
```json
{
  "episode_id": "ep_...",
  "claim_ids": ["clm_..."],
  "edges_written": 1
}
```

**200 OK** — retraction processed:
```json
{
  "retracted_claim_id": "clm_...",
  "supersedes_edges_written": 0
}
```

**400 Bad Request** — schema / validation errors:
```json
{"error": "validator_id field is required"}
```

**401 Unauthorized** — bad / missing HMAC signature.

**403 Forbidden** — project hasn't opted in (`loom_enabled` is
false or missing).

**404 Not Found** — unknown project, or retraction target claim
doesn't exist or is already invalidated.

**500 Internal Server Error** — ingest or retraction crashed (see
bot logs).

**503 Service Unavailable** — the project's database isn't online.

## Retraction semantics

When Loom retracts a previously-validated claim:

1. POST with `retraction_target_claim_id` set to the claim's id.
2. The endpoint sets `c.invalidated_at = now` and
   `c.valid_to = now`, plus stores the retraction validator + reason
   on the claim (`retraction_validator`, `retraction_rationale`).
3. The Phase 9 foundation-drift cascade fires automatically the
   next time someone walks `/why` or `/depends-on` past the
   retracted claim — any downstream claim that BECAUSE_OF'd it
   shows up as a stale dependent.

Retractions don't write a `SUPERSEDES` edge — they're just
invalidations with provenance. The retracted claim is preserved in
the graph for historical query (the existing bitemporal model
handles this).

## Surfacing in the bot

Once warrants land in the graph, three commands change behavior:

- **`/quality`** — gains a 6th dimension `logically_complete` that
  counts only when `validator_id` is set and `validator_score >= 0.7`.
  All non-warrant Claims (chat, authoritative) score 0 on this
  dimension, so they max out at 5/6 = 83%. This is intentional: a
  claim with no external validation is by definition not
  logically-complete in the sense Loom validates. Pre-Phase-13
  graphs see their overall score drop slightly until warrants
  start landing.
- **`/why <topic>`** — each chain step rendered with
  `_validated by_ **<validator_id>** (score X.XX)` when the step's
  Claim has validator metadata.
- **`/warrants`** *(new)* — quality scoping to `kind="warrant"`
  only, plus per-validator breakdown ("Toulmin@v1: 12 claims, mean
  structural 67%, mean validator 0.81").

## Smoke test

With the bot running and `LOOM_WEBHOOK_SECRET=test-secret-123` in
`.env`:

```bash
SECRET="test-secret-123"
BODY='{"project":"sparkeye","validator_id":"smoke@v1","validator_score":0.9,"claim_text":"Smoke test warrant","rationale":"posted by curl to verify the endpoint."}'
SIG="sha256=$(echo -n "$BODY" | openssl dgst -sha256 -hmac "$SECRET" | awk '{print $2}')"

curl -X POST http://127.0.0.1:8080/warrants \
  -H "Content-Type: application/json" \
  -H "X-Hub-Signature-256: $SIG" \
  -d "$BODY"
```

Expected: `201 Created` with the new `episode_id`. Check `/warrants`
in `#sparkeye-demo` — the smoke claim should appear.

## What Loom needs to build

This doc is the contract. Loom's side needs:

1. A small HTTP client that POSTs to the endpoint with HMAC
   signature.
2. Validators that produce the `validator_id` / `validator_score` /
   `validator_metadata` payload (Loom's research direction —
   Toulmin, falsifiability, etc.).
3. A retraction trigger when a previously-passed warrant fails
   re-validation.

None of that is in scope here; Phase 13 is the substrate side.

## Phase 14 — `GET /rationales/search` (rationale vector recall)

Edge rationales (`SUPERSEDES.rationale`, `BECAUSE_OF.rationale`,
`CONSIDERED.rationale`) carry a `rationale_emb` 1024-d vector
(mxbai-embed-large) populated at write time. This endpoint runs
vector recall over those embeddings so Loom (or any caller) can
find "where in the graph was similar reasoning applied?" without
duplicating the embedding model or scanning rationale text.

```
GET /rationales/search?project=<name>&q=<text>&k=<int>&tau=<float>&edge_type=<all|supersedes|because_of|considered>
Authorization: Bearer <LOOM_WEBHOOK_SECRET>
```

Parameters:

- `project` (required) — project name from `projects.yaml`. Project
  must have `loom_enabled: true`.
- `q` (required) — query text. Embedded server-side with the same
  model used at write time.
- `k` (optional, default 10) — top-K per edge type before tau filter.
- `tau` (optional, default 0.55) — minimum cosine similarity for a
  match to be returned. Typical value 0.55–0.65.
- `edge_type` (optional, default `all`) — restrict to a single
  edge type, or `all` for unioned results across all three.

Response: `200 OK` with JSON
`{"project", "query", "tau", "k", "edge_type", "results", "count"}`
where each entry in `results` is `{rel_type, score, rationale,
confidence, src_claim_id, src_subject, src_object, tgt_claim_id,
tgt_subject, tgt_object, src_source, src_metadata, tgt_source,
tgt_metadata}`. Sorted by `score` descending.

Rationale embeddings are written best-effort: an edge with non-
empty `rationale` but missing `rationale_emb` (e.g., embedder was
offline at write time) won't appear in search results. Run
`backfill_edge_rationale_emb.py` to back-fill.

The same recall path is exposed in Discord as the `/rationale-search`
slash command (rust 🔍 embed).

## Calendar coupling

Phase 13's HTTP endpoint runs on the same Neo4j install that
Phase 0's calendar item (Enterprise license expires ~2026-06-01)
covers. If Neo4j stops, the endpoint returns 503 on every POST.
Watch the calendar item.

## Known limitations

- **Bot restart loses in-flight HTTP requests.** A POST in-flight
  during restart fails with a connection error. Loom should retry
  with idempotency (the `episode_id` is server-generated; clients
  can dedup at their end if needed).
- **No batch endpoint.** One claim per POST. If Loom needs to bulk-
  load, it loops. Future Phase 13.1+ candidate.
- **No GET introspection.** You can't list warrants via the HTTP
  endpoint; use the `/warrants` slash command in Discord, or
  `inspect_graph.py --project sparkeye` against the database
  directly.
