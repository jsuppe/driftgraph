"""
Phase 13 — HTTP endpoint accepting validated warrants from Loom (or
any external validator) and ingesting them into the project's
Driftgraph database as `kind="warrant"` Episodes + Claims with
validator metadata.

Runs in-process alongside the discord.py event loop (same asyncio
loop). Started from the bot's `setup_hook`. Listens on
`WARRANTS_PORT` (default 8080).

Authentication:
  * **Per-process HMAC secret** in env var `LOOM_WEBHOOK_SECRET`.
    Loom signs the request body with the secret and includes the
    signature in `X-Hub-Signature-256` (GitHub-style:
    `sha256=<hex>`). We `hmac.compare_digest` before processing.
  * **Per-project opt-in** via `loom_enabled: true` in
    `projects.yaml`. If a request targets a project that hasn't
    opted in, return 403 — even with a valid signature.

Payload (POST /warrants):
  {
    "project": "sparkeye",
    "validator_id": "toulmin@v1",
    "validator_score": 0.84,
    "validator_metadata": {...},        # free-form, stored as JSON
    "claim_text": "...",                # the assertion being validated
    "rationale": "...",                 # why the validator passed it
    "justifications": [                 # optional BECAUSE_OF / CONSIDERED targets
      {"kind": "because_of",
       "target_subject": "...",
       "target_predicate": "...",
       "target_object": "...",
       "rationale": "...",
       "confidence": 0.9}
    ],
    "retraction_target_claim_id": "..." # OR null. When set, supersedes
                                        # the named claim instead of
                                        # writing a new one.
  }

Response:
  201 with { "episode_id": ..., "claim_ids": [...], "edges_written": N }
  400 with { "error": "..." } on schema/validation errors
  401 / 403 on auth failures
  404 if the project doesn't exist or isn't loom-enabled

The endpoint does NOT do project routing by Discord channel —
warrants are not channel-scoped, they target a project explicitly
by name.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
from typing import Optional

from aiohttp import web

# Phase 13.5b — webhook event name constants. Imported here so the
# retraction handler can fire claim_invalidated.
from webhook_dispatcher import EVENT_CLAIM_INVALIDATED  # noqa


log = logging.getLogger("driftgraph.warrants")


# ────────────────────────────────────────────────────────────────────
#  HMAC verification
# ────────────────────────────────────────────────────────────────────


def verify_hmac(
    secret: str, body: bytes, signature_header: str,
) -> bool:
    """GitHub-style HMAC verification: header is `sha256=<hex>` and
    we compare-digest against `sha256=hmac(secret, body)`."""
    if not secret or not signature_header:
        return False
    if not signature_header.startswith("sha256="):
        return False
    expected_digest = hmac.new(
        secret.encode("utf-8"),
        body,
        hashlib.sha256,
    ).hexdigest()
    expected_header = f"sha256={expected_digest}"
    return hmac.compare_digest(expected_header, signature_header)


def verify_bearer(secret: str, header: str) -> bool:
    """Simple Bearer-token check for GET endpoints. Same secret as
    the HMAC body-signing path — Loom's LOOM_WEBHOOK_SECRET. We use
    Bearer for GET because there's no body to sign over; the
    authentication shape is "you know the shared secret" either way."""
    if not secret or not header:
        return False
    if not header.startswith("Bearer "):
        return False
    token = header[len("Bearer "):]
    return hmac.compare_digest(secret.encode(), token.encode())


# ────────────────────────────────────────────────────────────────────
#  Handler
# ────────────────────────────────────────────────────────────────────


def make_warrants_handler(*, bot, secret: str, host_log=None):
    """Build the `/warrants` POST handler closed over the bot
    instance. Factored so tests can pass a mock bot."""
    log_obj = host_log or log

    async def handle(request: web.Request) -> web.Response:
        # 1. Auth
        body = await request.read()
        signature = request.headers.get("X-Hub-Signature-256", "")
        if not verify_hmac(secret, body, signature):
            log_obj.warning(
                f"warrants: bad signature from "
                f"{request.remote!r}; rejecting"
            )
            return web.json_response(
                {"error": "invalid signature"}, status=401,
            )

        # 2. Parse + validate payload
        try:
            payload = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError:
            return web.json_response(
                {"error": "body is not JSON"}, status=400,
            )
        if not isinstance(payload, dict):
            return web.json_response(
                {"error": "body is not a JSON object"}, status=400,
            )
        project_name = (payload.get("project") or "").strip()
        if not project_name:
            return web.json_response(
                {"error": "project field is required"}, status=400,
            )
        validator_id = (payload.get("validator_id") or "").strip()
        if not validator_id:
            return web.json_response(
                {"error": "validator_id field is required"},
                status=400,
            )
        try:
            validator_score = float(
                payload.get("validator_score", 0.0)
            )
        except (TypeError, ValueError):
            return web.json_response(
                {"error": "validator_score must be a number"},
                status=400,
            )
        claim_text = (payload.get("claim_text") or "").strip()
        rationale = (payload.get("rationale") or "").strip()
        if not claim_text and not payload.get("retraction_target_claim_id"):
            return web.json_response(
                {"error": ("claim_text required (or "
                           "retraction_target_claim_id for retractions)")},
                status=400,
            )
        validator_metadata = payload.get("validator_metadata") or {}
        if not isinstance(validator_metadata, dict):
            return web.json_response(
                {"error": "validator_metadata must be an object"},
                status=400,
            )
        retraction_id = payload.get("retraction_target_claim_id")
        if retraction_id is not None and not isinstance(retraction_id, str):
            return web.json_response(
                {"error": "retraction_target_claim_id must be a string"},
                status=400,
            )

        # 3. Resolve project + check opt-in
        try:
            project = bot.registry.by_name(project_name)
        except KeyError:
            return web.json_response(
                {"error": f"project {project_name!r} unknown"},
                status=404,
            )
        if not getattr(project, "loom_enabled", False):
            return web.json_response(
                {"error": (f"project {project_name!r} has not "
                           "opted into Loom warrants. Set "
                           "loom_enabled: true in projects.yaml.")},
                status=403,
            )
        ingestor = bot.ingestors.get(project.name)
        if ingestor is None:
            return web.json_response(
                {"error": (f"project {project_name!r} has no live "
                           "ingestor")},
                status=503,
            )

        # 4. Retraction path (short-circuits)
        if retraction_id:
            now_ms = int(time.time() * 1000)
            try:
                superseded = await _retract_claim(
                    ingestor, retraction_id, validator_id,
                    rationale or "loom retraction", now_ms,
                )
            except Exception:
                log_obj.exception(
                    f"warrants: retraction crashed for "
                    f"claim_id={retraction_id}"
                )
                return web.json_response(
                    {"error": "retraction failed; see bot logs"},
                    status=500,
                )
            if not superseded:
                return web.json_response(
                    {"error": (f"retraction target "
                               f"{retraction_id!r} not found "
                               f"or already invalidated")},
                    status=404,
                )
            log_obj.info(
                f"warrants: retracted claim_id={retraction_id} "
                f"validator={validator_id} project={project.name}"
            )
            # Phase 13.5b — fire claim_invalidated to Loom's
            # webhook so its cache stays current. The bot's
            # WebhookRegistry is available via bot._webhook_registry.
            try:
                bot._webhook_registry.fire_and_forget(
                    project.name,
                    EVENT_CLAIM_INVALIDATED,
                    {
                        "claim_id": retraction_id,
                        "retraction_validator": validator_id,
                        "rationale": rationale,
                        "invalidated_at": now_ms,
                    },
                )
            except Exception:
                log_obj.exception(
                    f"warrants: webhook fire failed for "
                    f"retraction claim_id={retraction_id}"
                )
            return web.json_response({
                "retracted_claim_id": retraction_id,
                "supersedes_edges_written": superseded,
            }, status=200)

        # 5. New-warrant path: ingest as a kind="warrant" Episode
        # with validator metadata.
        episode_metadata = {
            "project": project.name,
            "validator_id": validator_id,
            "validator_score": validator_score,
            "validator_metadata": validator_metadata,
            "ingest_trigger": "loom_warrant",
        }
        try:
            result = await _ingest_warrant(
                ingestor=ingestor,
                project_name=project.name,
                claim_text=claim_text,
                rationale=rationale,
                episode_metadata=episode_metadata,
                validator_id=validator_id,
                validator_score=validator_score,
                validator_metadata=validator_metadata,
                justifications=payload.get("justifications") or [],
            )
        except Exception:
            log_obj.exception(
                f"warrants: ingest crashed for "
                f"project={project.name}"
            )
            return web.json_response(
                {"error": "ingest failed; see bot logs"},
                status=500,
            )

        log_obj.info(
            f"warrants: ingested project={project.name} "
            f"validator={validator_id} score={validator_score:.2f} "
            f"episode_id={result['episode_id']} "
            f"claims={len(result['claim_ids'])} "
            f"explicit_resolved={result.get('explicit_justifications_resolved', 0)}/"
            f"{result.get('explicit_justifications_submitted', 0)} "
            f"explicit_edges={result.get('explicit_edges_written', 0)}"
        )
        return web.json_response(result, status=201)

    return handle


# ────────────────────────────────────────────────────────────────────
#  Ingest + retraction helpers
# ────────────────────────────────────────────────────────────────────


async def _ingest_warrant(
    *,
    ingestor,
    project_name: str,
    claim_text: str,
    rationale: str,
    episode_metadata: dict,
    validator_id: str,
    validator_score: float,
    validator_metadata: dict,
    justifications: list[dict],
) -> dict:
    """Ingest a warrant via the existing pipeline + tag the resulting
    Claims with validator metadata. When ``justifications`` is
    non-empty (Loom-supplied explicit BECAUSE_OF / CONSIDERED targets,
    pointing FROM the new warrant TO a prior live Claim by canonical
    (subject, predicate, object)), call write_justifications
    explicitly so the edges are deterministic — no reliance on the
    LLM extractor noticing the grounding pattern in the source text.

    Runs the heavy work in a thread via asyncio.to_thread."""
    import asyncio, time
    # Combine claim_text + rationale into the Episode text. The
    # extractor pulls SPO claims from this. The validator_metadata
    # is attached separately so it survives the round trip.
    text = claim_text
    if rationale:
        text = f"{claim_text}. {rationale}"

    def _run():
        # Phase 13 path: pass kind="warrant" + validator_metadata.
        # The Ingestor needs the new validator_metadata kwarg (added
        # in this phase); per-claim validator_id/score get applied
        # below.
        result_obj = ingestor.ingest_episode(
            text=text,
            source="loom_warrant",
            metadata=episode_metadata,
            kind="warrant",
            validator_metadata={
                "validator_id": validator_id,
                "validator_score": validator_score,
                "validator_metadata": validator_metadata,
            },
        )
        return result_obj

    result_obj = await asyncio.to_thread(_run)

    # Per-edge-type counters for the response. The inline-text
    # extraction inside ingest_episode already wrote whatever
    # because_of / considered edges it inferred from the rationale
    # text; we add to that count when explicit justifications
    # resolve.
    inline_supersedes = result_obj.n_supersedes
    explicit_resolved = 0
    explicit_dropped = 0
    explicit_edges = 0

    if justifications and result_obj.claim_ids:
        # Source claim is the first claim produced by ingest_episode
        # (typically there's only one for a single claim_text +
        # rationale). All Loom-supplied justifications point FROM
        # this claim.
        source_claim_id = result_obj.claim_ids[0]

        # Loom can target a prior claim two ways:
        #   (a) by explicit `target_claim_id` — direct lookup, no
        #       canonicalization alignment needed. RECOMMENDED for
        #       Loom's case since parent claim_ids are returned in
        #       the parent POST's response and Loom can pass them
        #       through verbatim. Deterministic.
        #   (b) by (target_subject, target_predicate, target_object) —
        #       semantic resolution via the existing entity +
        #       predicate canonicalization. Works when the canonical
        #       form aligns between parent and child posts; brittle
        #       when the LLM normalizes terms differently across
        #       calls (e.g. "POC v1 scope" → "POC scope",
        #       "is_set_to" → "uses").
        # Both can be used in the same justifications array; they're
        # split into two passes below.
        direct_targets = []
        semantic_targets = []
        for j in (justifications or []):
            kind = (j.get("kind") or "because_of").strip().lower()
            if kind not in ("because_of", "considered"):
                continue
            tcid = (j.get("target_claim_id") or "").strip()
            if tcid:
                direct_targets.append({
                    "kind": kind,
                    "target_claim_id": tcid,
                    "rationale": (j.get("rationale") or "")[:500],
                    "confidence": max(0.0, min(1.0,
                        float(j.get("confidence", 0.9)))),
                })
                continue
            tsubj = (j.get("target_subject") or "").strip()
            tpred = (j.get("target_predicate") or "").strip()
            tobj = (j.get("target_object") or "").strip()
            if not (tsubj and tpred):
                continue
            semantic_targets.append({
                "from_claim_idx": 0,
                "kind": kind,
                "target_subject": tsubj,
                "target_predicate": tpred,
                "target_object": tobj,
                "rationale": (j.get("rationale") or "")[:500],
                "confidence": max(0.0, min(1.0,
                    float(j.get("confidence", 0.9)))),
            })

        # ------- Direct path: target_claim_id → MERGE edge ------
        for d in direct_targets:
            rel_type = ("BECAUSE_OF" if d["kind"] == "because_of"
                        else "CONSIDERED")

            def _write_direct(rel=rel_type, t=d):
                # Phase 14 — embed rationale for vector search.
                # Done outside the session block so an embed failure
                # falls back to NULL without aborting the edge write.
                rat_emb = ingestor._embed_rationale(t["rationale"])
                # AGE port: MERGE...ON CREATE SET / FOREACH unsupported.
                # Probe for existing edge, CREATE if absent, write
                # rationale_emb to the pgvector side table.
                rationale_table = {
                    "SUPERSEDES": "supersedes_rationale_emb",
                    "BECAUSE_OF": "because_of_rationale_emb",
                    "CONSIDERED": "considered_rationale_emb",
                }.get(rel, "supersedes_rationale_emb")
                with ingestor.session() as sess:
                    existing = sess.run(
                        f"""
                        MATCH (src:Claim {{claim_id: $src_id}})
                              -[r:{rel}]->
                              (tgt:Claim {{claim_id: $tgt_id}})
                        RETURN r AS rel
                        """,
                        src_id=source_claim_id,
                        tgt_id=t["target_claim_id"],
                    ).single()
                    if existing:
                        return 1
                    rec = sess.run(
                        f"""
                        MATCH (src:Claim {{claim_id: $src_id}})
                        MATCH (tgt:Claim {{claim_id: $tgt_id}})
                        CREATE (src)-[r:{rel} {{
                            rationale: $rationale,
                            confidence: $confidence,
                            extracted_from_episode_id: $eid,
                            detected_at: $now,
                            write_path: 'explicit_target_claim_id'
                        }}]->(tgt)
                        CREATE (src)-[:CHAIN_LINK]->(tgt)
                        RETURN r AS rel
                        """,
                        src_id=source_claim_id,
                        tgt_id=t["target_claim_id"],
                        rationale=t["rationale"],
                        confidence=t["confidence"],
                        eid=result_obj.episode_id,
                        now=int(time.time() * 1000),
                    ).single()
                    if rec and rat_emb is not None:
                        sess.upsert_edge_emb(
                            rationale_table, rec["rel"].id, rat_emb
                        )
                    return 1 if rec else 0

            try:
                wrote = await asyncio.to_thread(_write_direct)
                if wrote:
                    explicit_resolved += 1
                    explicit_edges += 1
                else:
                    # MERGE shouldn't fail unless one of the claim
                    # nodes doesn't exist. Treat as dropped.
                    explicit_dropped += 1
            except Exception:
                log.exception(
                    f"warrants: direct-target edge write failed "
                    f"src={source_claim_id} "
                    f"tgt={d.get('target_claim_id')}"
                )
                explicit_dropped += 1

        # ----- Semantic path: try each kind tier in turn -------
        if semantic_targets:
            pairs = [(source_claim_id, {"subject": claim_text})]
            unresolved = list(semantic_targets)
            for target_kind in ("warrant", "authoritative"):
                if not unresolved:
                    break

                def _write_semantic(k=target_kind, fj=unresolved):
                    return ingestor.write_justifications(
                        claims_with_ids=pairs,
                        justifications=fj,
                        source_episode_id=result_obj.episode_id,
                        observed_at=int(time.time() * 1000),
                        kind=k,
                    )

                try:
                    stats = await asyncio.to_thread(_write_semantic)
                    explicit_resolved += stats["resolved"]
                    explicit_edges += stats["edges_written"]
                    # If any matches were dropped (target not found
                    # in this kind tier), keep them for the next
                    # tier attempt; tracked only on the final pass.
                    if target_kind == "authoritative":
                        explicit_dropped += stats["dropped_unresolved"]
                except Exception:
                    log.exception(
                        f"warrants: semantic justifications write "
                        f"failed for kind={target_kind}"
                    )

    return {
        "episode_id": result_obj.episode_id,
        "claim_ids": list(result_obj.claim_ids),
        # Per-edge-type counts. Loom can verify its explicit
        # justifications resolved vs were dropped.
        "supersedes_edges_written": inline_supersedes,
        "explicit_justifications_submitted": len(justifications or []),
        "explicit_justifications_resolved": explicit_resolved,
        "explicit_justifications_dropped": explicit_dropped,
        "explicit_edges_written": explicit_edges,
        # Deprecated — kept for backward compat with any client
        # already reading this field. Use the per-type counts
        # above going forward.
        "edges_written": inline_supersedes + explicit_edges,
    }


_SUPERSEDES_RETRACTION = """
MATCH (c:Claim {claim_id: $cid})
WHERE c.invalidated_at IS NULL
SET c.invalidated_at = $now,
    c.valid_to = $now,
    c.retraction_validator = $validator_id,
    c.retraction_rationale = $rationale
RETURN c.claim_id AS claim_id
"""


async def _retract_claim(
    ingestor,
    claim_id: str,
    validator_id: str,
    rationale: str,
    now_ms: int,
) -> int:
    """Mark a Claim as invalidated by a Loom retraction. Phase 9's
    foundation-drift cascade fires automatically on the next
    relevant query — no extra writes needed here, since the existing
    cascade just looks for SUPERSEDES targets that are BECAUSE_OF
    targets. A retraction without a successor (no new claim
    superseding) doesn't write SUPERSEDES, just marks invalidated.
    Returns 1 if the claim was found+invalidated, 0 otherwise."""
    import asyncio

    def _run():
        with ingestor.session() as s:
            row = s.run(
                _SUPERSEDES_RETRACTION,
                cid=claim_id,
                now=now_ms,
                validator_id=validator_id,
                rationale=rationale[:500],
            ).single()
            return 1 if row else 0

    return await asyncio.to_thread(_run)


# ────────────────────────────────────────────────────────────────────
#  Read API (Phase 13.5) — Cypher
# ────────────────────────────────────────────────────────────────────

# AGE port: pattern comprehensions and reduce() are not supported.
# CLAIM_STATUS is split into three queries; the handler aggregates
# in Python via _claim_status_assemble().
CLAIM_STATUS_BASE = """
MATCH (c:Claim {claim_id: $cid})
MATCH (ep:Episode)-[:OBSERVED]->(c)
OPTIONAL MATCH (c)-[:HAS_PREDICATE]->(p:Predicate)
RETURN c.claim_id AS claim_id,
       coalesce(ep.kind, 'authoritative') AS kind,
       (c.invalidated_at IS NULL) AS valid,
       c.invalidated_at AS invalidated_at,
       c.observed_at AS observed_at,
       c.confidence AS confidence,
       c.validator_id AS validator_id,
       c.validator_score AS validator_score,
       c.subject_text AS subject,
       coalesce(p.canonical, c.predicate_text) AS predicate,
       c.object_text AS object,
       ep.episode_id AS source_episode_id,
       ep.source AS source
"""

# Longest SUPERSEDES* chain *strictly after* the given claim. We
# return ordered (depth, claim_id) rows; the handler picks the
# deepest leaf and walks back to assemble the chain.
CLAIM_STATUS_CHAIN = """
MATCH path = (c:Claim {claim_id: $cid})-[:SUPERSEDES*1..10]->(prev:Claim)
WITH prev, length(path) AS depth
RETURN prev.claim_id AS claim_id, depth AS depth
ORDER BY depth ASC
"""

# Direct BECAUSE_OF parents and whether they are invalidated.
CLAIM_STATUS_BECAUSE = """
MATCH (c:Claim {claim_id: $cid})-[:BECAUSE_OF]->(t:Claim)
RETURN t.claim_id AS claim_id,
       (t.invalidated_at IS NOT NULL) AS is_invalidated
"""

# All live claims in the project's database whose direct BECAUSE_OF
# target has been invalidated. Bounded — Loom should treat this as
# "the most-recent N drifted claims", not exhaustive.
# AGE port: ORDER BY must reference a RETURN alias, so observed_at
# is added to RETURN.
PROJECT_FOUNDATION_DRIFT = """
MATCH (c:Claim)
WHERE c.invalidated_at IS NULL
MATCH (c)-[r:BECAUSE_OF]->(target:Claim)
WHERE target.invalidated_at IS NOT NULL
MATCH (ep:Episode)-[:OBSERVED]->(c)
OPTIONAL MATCH (c)-[:HAS_PREDICATE]->(p:Predicate)
WITH c, ep, p,
     collect({
        target_claim_id: target.claim_id,
        target_subject: target.subject_text,
        target_object: target.object_text,
        retracted_at: target.invalidated_at,
        retraction_validator: target.retraction_validator,
        rationale: r.rationale
     }) AS broken_chain
RETURN c.claim_id AS claim_id,
       coalesce(ep.kind, 'authoritative') AS kind,
       c.subject_text AS subject,
       coalesce(p.canonical, c.predicate_text) AS predicate,
       c.object_text AS object,
       c.validator_id AS validator_id,
       c.validator_score AS validator_score,
       ep.source AS source,
       c.observed_at AS observed_at,
       broken_chain
ORDER BY observed_at DESC
LIMIT $limit
"""

# Bulk variant of CLAIM_STATUS — kept for API symmetry but the
# AGE port runs CLAIM_STATUS_{BASE,CHAIN,BECAUSE} per claim_id in
# the handler. There is no single-cypher bulk form because the
# pattern comprehension / reduce constructs aren't supported.


def _claim_status_assemble(
    base: dict,
    chain_rows: list[dict],
    because_rows: list[dict],
) -> dict:
    """Combine the three CLAIM_STATUS sub-query results into the
    shape the read API contract requires."""
    # Deepest leaf = max depth in chain_rows. Walk from that leaf
    # back toward `c` to recover the longest path. Because AGE
    # returns each pair (c, prev), we can reconstruct the chain
    # from the (claim_id, depth) pairs: the chain is exactly the
    # claim_ids in increasing depth order along the longest path.
    # In practice all paths share the same head c, so the longest
    # path is simply the maximum-depth row's ancestry. Since AGE
    # doesn't expose intermediate path nodes here, we approximate
    # the chain by ordering all distinct prev-claim_ids by depth.
    seen: dict[str, int] = {}
    for r in chain_rows:
        cid = r.get("claim_id")
        depth = int(r.get("depth") or 0)
        if cid and (cid not in seen or depth < seen[cid]):
            seen[cid] = depth
    supersedes_chain = [
        cid for cid, _ in sorted(seen.items(), key=lambda kv: kv[1])
    ]
    because_of_targets = [
        r["claim_id"] for r in because_rows if r.get("claim_id")
    ]
    n_invalidated_parents = sum(
        1 for r in because_rows if r.get("is_invalidated")
    )
    out = dict(base)
    out["supersedes_chain"] = supersedes_chain
    out["because_of_targets"] = because_of_targets
    out["n_invalidated_parents"] = n_invalidated_parents
    return out


def _fetch_claim_status(session, claim_id: str) -> Optional[dict]:
    base_row = session.run(
        CLAIM_STATUS_BASE, cid=claim_id,
    ).single()
    if not base_row:
        return None
    chain_rows = session.run(
        CLAIM_STATUS_CHAIN, cid=claim_id,
    ).data()
    because_rows = session.run(
        CLAIM_STATUS_BECAUSE, cid=claim_id,
    ).data()
    return _claim_status_assemble(
        dict(base_row), chain_rows, because_rows,
    )


def _resolve_project_ingestor(bot, project_name: str):
    """Look up project + its ingestor; return (project, ingestor, error_response)
    where error_response is a web.Response if anything failed, else None."""
    if not project_name:
        return None, None, web.json_response(
            {"error": "project query parameter is required"},
            status=400,
        )
    try:
        project = bot.registry.by_name(project_name)
    except KeyError:
        return None, None, web.json_response(
            {"error": f"project {project_name!r} unknown"},
            status=404,
        )
    ingestor = bot.ingestors.get(project.name)
    if ingestor is None:
        return None, None, web.json_response(
            {"error": (f"project {project_name!r} has no live "
                       "ingestor")},
            status=503,
        )
    return project, ingestor, None


def _shape_claim_row(row: dict) -> dict:
    """Normalize a Cypher row into the JSON shape the read API
    returns. `n_invalidated_parents > 0` becomes the bool
    `foundation_drifted` so Loom can boolean-test directly."""
    n_inv = row.get("n_invalidated_parents") or 0
    return {
        "claim_id": row.get("claim_id"),
        "kind": row.get("kind"),
        "valid": bool(row.get("valid")),
        "invalidated_at": row.get("invalidated_at"),
        "observed_at": row.get("observed_at"),
        "confidence": row.get("confidence"),
        "validator_id": row.get("validator_id"),
        "validator_score": row.get("validator_score"),
        "subject": row.get("subject"),
        "predicate": row.get("predicate"),
        "object": row.get("object"),
        "source_episode_id": row.get("source_episode_id"),
        "source": row.get("source"),
        "supersedes_chain": list(row.get("supersedes_chain") or []),
        "because_of_targets": list(row.get("because_of_targets") or []),
        "foundation_drifted": n_inv > 0,
        "n_invalidated_parents": n_inv,
    }


# ────────────────────────────────────────────────────────────────────
#  Read API (Phase 13.5) — handlers
# ────────────────────────────────────────────────────────────────────


def make_claim_status_handler(*, bot, secret: str):
    """GET /claims/{claim_id}?project=<name>"""
    async def handle(request: web.Request) -> web.Response:
        if not verify_bearer(secret,
                             request.headers.get("Authorization", "")):
            return web.json_response(
                {"error": "invalid or missing bearer token"},
                status=401,
            )
        claim_id = request.match_info.get("claim_id", "").strip()
        project_name = request.query.get("project", "").strip()
        if not claim_id:
            return web.json_response(
                {"error": "claim_id is required in the path"},
                status=400,
            )
        project, ingestor, err = _resolve_project_ingestor(
            bot, project_name)
        if err is not None:
            return err
        import asyncio

        def _run():
            with ingestor.session() as s:
                return _fetch_claim_status(s, claim_id)

        try:
            row = await asyncio.to_thread(_run)
        except Exception:
            log.exception(f"claim_status: query crashed for "
                          f"claim_id={claim_id} project={project_name}")
            return web.json_response(
                {"error": "query failed; see bot logs"},
                status=500,
            )
        if not row:
            return web.json_response(
                {"error": (f"claim_id {claim_id!r} not found in "
                           f"project {project_name!r}")},
                status=404,
            )
        return web.json_response(_shape_claim_row(row))

    return handle


def make_foundation_drift_handler(*, bot, secret: str):
    """GET /projects/{project_name}/foundation-drift"""
    async def handle(request: web.Request) -> web.Response:
        if not verify_bearer(secret,
                             request.headers.get("Authorization", "")):
            return web.json_response(
                {"error": "invalid or missing bearer token"},
                status=401,
            )
        project_name = request.match_info.get(
            "project_name", "").strip()
        try:
            limit = int(request.query.get("limit", "100"))
        except ValueError:
            return web.json_response(
                {"error": "limit must be an integer"}, status=400,
            )
        limit = max(1, min(limit, 500))
        project, ingestor, err = _resolve_project_ingestor(
            bot, project_name)
        if err is not None:
            return err
        import asyncio

        def _run():
            with ingestor.session() as s:
                return s.run(
                    PROJECT_FOUNDATION_DRIFT, limit=limit
                ).data()

        try:
            rows = await asyncio.to_thread(_run)
        except Exception:
            log.exception(f"foundation_drift: query crashed for "
                          f"project={project_name}")
            return web.json_response(
                {"error": "query failed; see bot logs"},
                status=500,
            )
        return web.json_response({
            "project": project_name,
            "drifted_claims": [
                {
                    "claim_id": r.get("claim_id"),
                    "kind": r.get("kind"),
                    "subject": r.get("subject"),
                    "predicate": r.get("predicate"),
                    "object": r.get("object"),
                    "validator_id": r.get("validator_id"),
                    "validator_score": r.get("validator_score"),
                    "source": r.get("source"),
                    "broken_chain": list(r.get("broken_chain") or []),
                }
                for r in rows
            ],
            "count": len(rows),
        })

    return handle


def make_rationale_search_handler(*, bot, secret: str):
    """GET /rationales/search?project=&q=&k=&edge_type=

    Phase 14 — vector search across edge rationale embeddings.
    Bearer auth (same secret as the rest of the read API)."""
    async def handle(request: web.Request) -> web.Response:
        if not verify_bearer(secret,
                             request.headers.get("Authorization", "")):
            return web.json_response(
                {"error": "invalid or missing bearer token"},
                status=401,
            )
        project_name = request.query.get("project", "").strip()
        q = request.query.get("q", "").strip()
        if not q:
            return web.json_response(
                {"error": "q query parameter is required"},
                status=400,
            )
        try:
            k = int(request.query.get("k", "10"))
        except ValueError:
            return web.json_response(
                {"error": "k must be an integer"}, status=400,
            )
        k = max(1, min(k, 50))
        try:
            tau = float(request.query.get("tau", "0.55"))
        except ValueError:
            return web.json_response(
                {"error": "tau must be a number"}, status=400,
            )
        tau = max(0.0, min(tau, 1.0))
        edge_type = (request.query.get("edge_type") or "all").lower()
        if edge_type == "all":
            edge_types = None  # search all three
        elif edge_type in ("supersedes", "because_of", "considered"):
            edge_types = [edge_type.upper()]
        else:
            return web.json_response(
                {"error": (f"edge_type must be one of all/supersedes/"
                           f"because_of/considered, got {edge_type!r}")},
                status=400,
            )
        project, ingestor, err = _resolve_project_ingestor(
            bot, project_name)
        if err is not None:
            return err
        # Lazy import to avoid making chains a hard dep of this
        # module; chains is in the bot's sys.path at runtime.
        try:
            import chains as chains_mod
        except ImportError:
            return web.json_response(
                {"error": ("chains module unavailable — bot startup "
                           "may be in a degraded state")},
                status=503,
            )
        import asyncio

        def _run():
            return chains_mod.search_by_rationale(
                ingestor, q, k=k, tau=tau, edge_types=edge_types,
            )

        try:
            results = await asyncio.to_thread(_run)
        except Exception:
            log.exception(f"rationale_search: query crashed for "
                          f"project={project_name} q={q!r}")
            return web.json_response(
                {"error": "search failed; see bot logs"},
                status=500,
            )
        # Return raw shape — the embed builder is for Discord; HTTP
        # callers (Loom) get the structured dicts.
        return web.json_response({
            "project": project_name,
            "query": q,
            "tau": tau,
            "k": k,
            "edge_type": edge_type,
            "results": results,
            "count": len(results),
        })

    return handle


def make_bulk_claim_lookup_handler(*, bot, secret: str):
    """POST /claims/lookup with body {project, claim_ids:[...]}.
    Bulk variant of /claims/{id}. We use POST (not GET with a long
    query string) because claim_ids lists can be hundreds long.
    Auth is HMAC-over-body for symmetry with /warrants — body
    integrity matters here too since Loom may dedup based on
    response shape."""
    async def handle(request: web.Request) -> web.Response:
        body = await request.read()
        sig = request.headers.get("X-Hub-Signature-256", "")
        if not verify_hmac(secret, body, sig):
            return web.json_response(
                {"error": "invalid signature"}, status=401,
            )
        try:
            payload = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError:
            return web.json_response(
                {"error": "body is not JSON"}, status=400,
            )
        if not isinstance(payload, dict):
            return web.json_response(
                {"error": "body is not a JSON object"}, status=400,
            )
        project_name = (payload.get("project") or "").strip()
        cids = payload.get("claim_ids") or []
        if not isinstance(cids, list) or not cids:
            return web.json_response(
                {"error": "claim_ids must be a non-empty list"},
                status=400,
            )
        if len(cids) > 500:
            return web.json_response(
                {"error": "claim_ids capped at 500 per request"},
                status=400,
            )
        # Filter to strings only
        cids = [c for c in cids if isinstance(c, str) and c]
        project, ingestor, err = _resolve_project_ingestor(
            bot, project_name)
        if err is not None:
            return err
        import asyncio

        def _run():
            with ingestor.session() as s:
                out: list[dict] = []
                for cid in cids:
                    row = _fetch_claim_status(s, cid)
                    if row is not None:
                        out.append(row)
                return out

        try:
            rows = await asyncio.to_thread(_run)
        except Exception:
            log.exception(f"bulk_lookup: query crashed for "
                          f"project={project_name} n_ids={len(cids)}")
            return web.json_response(
                {"error": "query failed; see bot logs"},
                status=500,
            )
        found = {r["claim_id"]: _shape_claim_row(r) for r in rows}
        return web.json_response({
            "project": project_name,
            "claims": [found.get(c) for c in cids],
            "found_count": len(found),
            "missing_claim_ids": [c for c in cids if c not in found],
        })

    return handle


# ────────────────────────────────────────────────────────────────────
#  Health endpoint (sanity check Loom's connection)
# ────────────────────────────────────────────────────────────────────


async def health_handler(request: web.Request) -> web.Response:
    return web.json_response({
        "ok": True,
        "service": "driftgraph-warrants",
    })


# ────────────────────────────────────────────────────────────────────
#  Server lifecycle (started from the bot's setup_hook)
# ────────────────────────────────────────────────────────────────────


async def start_warrants_server(
    bot, *,
    host: str = "127.0.0.1",
    port: int = 8080,
    secret: str = "",
):
    """Spin up the aiohttp app on the same event loop as the bot.
    Returns the AppRunner so the bot can clean up on close.

    Default bind is 127.0.0.1 — Loom is expected to live on the same
    host (or behind a tunnel that translates to localhost). Bind
    0.0.0.0 only if you've vetted the auth + network surface."""
    if not secret:
        log.warning(
            "Phase 13 warrants endpoint NOT started — "
            "LOOM_WEBHOOK_SECRET is empty. Set it in .env to enable."
        )
        return None
    app = web.Application()
    app.router.add_post(
        "/warrants",
        make_warrants_handler(bot=bot, secret=secret),
    )
    # Phase 13.5 — read API. Loom calls these to introspect graph
    # state without direct Cypher.
    app.router.add_get(
        "/claims/{claim_id}",
        make_claim_status_handler(bot=bot, secret=secret),
    )
    app.router.add_get(
        "/projects/{project_name}/foundation-drift",
        make_foundation_drift_handler(bot=bot, secret=secret),
    )
    app.router.add_post(
        "/claims/lookup",
        make_bulk_claim_lookup_handler(bot=bot, secret=secret),
    )
    # Phase 14 — rationale-search endpoint.
    app.router.add_get(
        "/rationales/search",
        make_rationale_search_handler(bot=bot, secret=secret),
    )
    app.router.add_get("/health", health_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host, port)
    await site.start()
    log.info(
        f"Phase 13 warrants endpoint listening on "
        f"http://{host}:{port}/warrants"
    )
    return runner
