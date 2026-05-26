"""
Phase 9 — chain-of-thought-as-graph queries.

Three things live here:

  * ``walk_why(ingestor, topic)`` — for ``/why <topic>``. Resolves the
    topic to its current live Claim, then walks SUPERSEDES + BECAUSE_OF
    backwards (up to MAX_HOPS) to render the full reasoning chain.
  * ``walk_depends_on(ingestor, adr_number)`` — for ``/depends-on <N>``.
    Finds the Claims OBSERVED by the ADR's Episode and walks BECAUSE_OF
    forward (incoming edges from descendants) to surface every claim or
    decision that's grounded in this one.
  * ``find_foundation_drift(ingestor, superseded_claim_ids)`` — called
    from the bot's drift-alert path. Given a set of Claim ids that just
    got superseded, returns the dependent claims/episodes that
    BECAUSE_OF'd them — i.e. ADRs whose foundation just moved.

Each function returns plain dicts the bot turns into Discord embeds.
The Cypher is intentionally read-only.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Optional


log = logging.getLogger("driftgraph.chains")


MAX_HOPS = 10
MIN_TOPIC_TAU = 0.55  # cosine threshold for resolving a /why topic


# ────────────────────────────────────────────────────────────────────
#  /why — backwards walk
# ────────────────────────────────────────────────────────────────────

# AGE port: vector index calls go through sess.vec_query() against
# the pgvector side table. Two-step: (1) find entity vertex_ids
# above threshold, (2) match the live claim about them.
RESOLVE_LIVE_CLAIM_BY_ENT = """
MATCH (subj_ent:Entity)<-[:ABOUT {role:'subject'}]-(c:Claim)
WHERE id(subj_ent) = $ent_vid AND c.invalidated_at IS NULL
OPTIONAL MATCH (c)-[:HAS_PREDICATE]->(p:Predicate)
RETURN c.claim_id AS claim_id,
       c.subject_text AS subject,
       coalesce(p.canonical, c.predicate_text) AS predicate,
       c.object_text AS object,
       c.observed_at AS observed_at
ORDER BY observed_at DESC
LIMIT 1
"""


def _resolve_topic_to_live_claim(session, emb, tau: float) -> Optional[dict]:
    """Two-step topic→live-claim resolver. Vector-search Entity
    canonicals, then for each candidate (best-first), find the
    newest live claim with that entity as subject. Returns the
    first hit, or None."""
    hits = session.vec_query(
        "entity_canon_emb", emb, k=5, min_score=tau,
    )
    for ent_vid, score in hits:
        row = session.run(
            RESOLVE_LIVE_CLAIM_BY_ENT, ent_vid=ent_vid,
        ).single()
        if row:
            out = dict(row)
            out["topic_score"] = score
            return out
    return None

# Walk SUPERSEDES + BECAUSE_OF backwards up to MAX_HOPS. Returns each
# step with its source Episode metadata (source, repo path, speaker)
# so the bot can render citations.
#
# AGE port: alternation `[:SUPERSEDES|BECAUSE_OF*..]` isn't supported,
# so we walk the `:CHAIN_LINK` shadow edge that ingest.py creates
# alongside every SUPERSEDES / BECAUSE_OF / CONSIDERED write. To
# preserve the rel_type/rationale citation surface, we MATCH the
# real edges on each (start, end) pair after the walk.
WALK_BACKWARDS = """
MATCH (start:Claim {claim_id: $start_id})
OPTIONAL MATCH path = (start)-[:CHAIN_LINK*0..%(hops)d]->(step:Claim)
WITH DISTINCT step, length(path) AS depth, path
ORDER BY depth ASC
WITH collect({step: step, depth: depth, path: path}) AS rows
UNWIND rows AS r
WITH r.step AS step, r.depth AS depth, r.path AS path
MATCH (ep:Episode)-[:OBSERVED]->(step)
OPTIONAL MATCH (step)-[:HAS_PREDICATE]->(p:Predicate)
OPTIONAL MATCH (step)-[:ABOUT {role:'subject'}]->(subj_ent:Entity)
WITH step, depth, path, ep, p, subj_ent,
     // Reconstruct the real rel types and rationales by walking the
     // CHAIN_LINK path endpoints back to the typed edges. Each hop in
     // a CHAIN_LINK path corresponds to one SUPERSEDES, BECAUSE_OF,
     // or CONSIDERED edge between the same node pair.
     [n IN nodes(path) | n.claim_id] AS step_ids
RETURN step.claim_id AS claim_id,
       depth,
       step_ids,
       step.subject_text AS subject,
       coalesce(p.canonical, step.predicate_text) AS predicate,
       step.object_text AS object,
       step.observed_at AS observed_at,
       step.invalidated_at AS invalidated_at,
       step.validator_id AS validator_id,
       step.validator_score AS validator_score,
       ep.episode_id AS episode_id,
       ep.source AS source,
       ep.kind AS kind,
       ep.metadata AS metadata
ORDER BY depth ASC
LIMIT 50
""" % {"hops": MAX_HOPS}

# Companion query: for a pair (parent, child) on the CHAIN_LINK path,
# fetch the typed rel between them (SUPERSEDES, BECAUSE_OF, or
# CONSIDERED) and its rationale. Called per-hop after WALK_BACKWARDS
# so the bot can render the rel_type / rationale per chain step.
HOP_DETAILS = """
MATCH (a:Claim {claim_id: $parent_id})-[r]->(b:Claim {claim_id: $child_id})
WHERE type(r) IN ['SUPERSEDES', 'BECAUSE_OF', 'CONSIDERED']
RETURN type(r) AS rel_type, r.rationale AS rationale
LIMIT 1
"""


def walk_why(ingestor, topic: str, *, kind: str = "authoritative") -> dict:
    """Resolve ``topic`` to a live Claim and walk backwards through
    SUPERSEDES + BECAUSE_OF. Returns:

        {
          "topic": "<resolved subject>",
          "live_claim": {subject, predicate, object, source, observed_at, ...},
          "chain": [
            {depth, claim_id, subject, predicate, object,
             source, repo_path, url, rel_type, rel_rationale, observed_at}, ...
          ],
        }

    Returns ``{"topic": topic, "live_claim": None, "chain": []}`` when
    no live claim resolves to the topic above MIN_TOPIC_TAU."""
    topic = (topic or "").strip()
    if not topic:
        return {"topic": "", "live_claim": None, "chain": []}
    try:
        emb = ingestor.embedder.embed(topic)
    except Exception:
        log.exception("walk_why: embed failed")
        return {"topic": topic, "live_claim": None, "chain": []}
    with ingestor.session() as s:
        live = _resolve_topic_to_live_claim(s, emb, MIN_TOPIC_TAU)
        if not live:
            return {"topic": topic, "live_claim": None, "chain": []}
        rows = s.run(
            WALK_BACKWARDS,
            start_id=live["claim_id"],
        ).data()
    chain: list[dict] = []
    seen_ids: set[str] = set()
    # Build a (parent_id, child_id) → (rel_type, rationale) map so we
    # can attach the typed-edge info to each chain step in O(1). One
    # HOP_DETAILS Cypher per pair of adjacent claim_ids on any
    # CHAIN_LINK path; small N, fast on AGE.
    hop_pairs: set[tuple[str, str]] = set()
    for r in rows:
        step_ids = r.get("step_ids") or []
        for parent, child in zip(step_ids, step_ids[1:]):
            if parent and child:
                hop_pairs.add((parent, child))
    rel_lookup: dict[tuple[str, str], dict] = {}
    if hop_pairs:
        with ingestor.session() as ses2:
            for parent_id, child_id in hop_pairs:
                hd = ses2.run(
                    HOP_DETAILS, parent_id=parent_id, child_id=child_id
                ).single()
                if hd:
                    rel_lookup[(parent_id, child_id)] = {
                        "rel_type": hd.get("rel_type"),
                        "rationale": hd.get("rationale") or "",
                    }

    for r in rows:
        cid = r["claim_id"]
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        meta = _meta(r.get("metadata"))
        # The step_ids list is the path from start to this step. The
        # LAST hop (parent, this) names the typed edge that brought
        # us in — that's what we surface.
        step_ids = r.get("step_ids") or []
        if len(step_ids) >= 2:
            last_hop = (step_ids[-2], step_ids[-1])
            hop_info = rel_lookup.get(last_hop, {})
        else:
            hop_info = {}
        rel_type = hop_info.get("rel_type")
        rel_rationale = hop_info.get("rationale", "")
        chain.append({
            "depth": r["depth"],
            "claim_id": cid,
            "subject": r.get("subject"),
            "predicate": r.get("predicate"),
            "object": r.get("object"),
            "observed_at": r.get("observed_at"),
            "invalidated_at": r.get("invalidated_at"),
            "source": r.get("source") or "(unknown)",
            "kind": r.get("kind"),
            "repo_path": meta.get("repo_path"),
            "url": meta.get("url"),
            "speaker": meta.get("speaker_display") or meta.get("speaker"),
            "rel_type": rel_type,
            "rel_rationale": rel_rationale,
            "validator_id": r.get("validator_id"),
            "validator_score": r.get("validator_score"),
        })
    return {"topic": topic, "live_claim": live, "chain": chain}


# ────────────────────────────────────────────────────────────────────
#  /depends-on — forward walk
# ────────────────────────────────────────────────────────────────────

# Resolve an ADR number to the Claims observed by the ADR's Episode(s).
# An ADR may produce multiple Episodes (one per markdown sub-chunk),
# each with multiple Claims.
RESOLVE_ADR_CLAIMS = """
MATCH (ep:Episode)
WHERE ep.metadata IS NOT NULL
  AND (ep.metadata CONTAINS $needle_lower
    OR ep.metadata CONTAINS $needle_padded)
MATCH (ep)-[:OBSERVED]->(c:Claim)
RETURN c.claim_id AS claim_id,
       c.subject_text AS subject,
       c.object_text AS object,
       ep.episode_id AS episode_id,
       ep.metadata AS metadata
"""

# Walk BECAUSE_OF forward from a starting Claim. Inbound BECAUSE_OF
# edges identify dependents.
WALK_DEPENDENTS = """
MATCH (start:Claim) WHERE start.claim_id IN $start_ids
OPTIONAL MATCH path = (dep:Claim)-[:BECAUSE_OF*1..%(hops)d]->(start)
WITH DISTINCT dep, length(path) AS depth, path
ORDER BY depth ASC
MATCH (ep:Episode)-[:OBSERVED]->(dep)
OPTIONAL MATCH (dep)-[:HAS_PREDICATE]->(p:Predicate)
RETURN dep.claim_id AS claim_id,
       depth,
       dep.subject_text AS subject,
       coalesce(p.canonical, dep.predicate_text) AS predicate,
       dep.object_text AS object,
       ep.source AS source,
       ep.metadata AS metadata,
       ep.observed_at AS observed_at
ORDER BY depth ASC
LIMIT 50
""" % {"hops": MAX_HOPS}


def walk_depends_on(ingestor, adr_number: int) -> dict:
    """Find every Claim that BECAUSE_OF's any of the ADR's claims.
    Returns:

        {
          "adr_number": N,
          "adr_repo_path": "docs/decisions/NNNN-...",
          "adr_url": "https://github.com/...",
          "anchor_claims": [{claim_id, subject, object}, ...],
          "dependents": [
            {depth, claim_id, subject, predicate, object,
             source, repo_path, url}, ...
          ],
        }

    Returns the dict with empty ``anchor_claims`` when no ADR resolves
    to the number."""
    needle = f"{adr_number:04d}-"
    # The ADR's metadata.repo_path contains "docs/decisions/NNNN-…"
    # We build two needle forms because the metadata is JSON-encoded
    # in the graph and may have slight escape variations.
    with ingestor.session() as s:
        rows = s.run(
            RESOLVE_ADR_CLAIMS,
            needle_lower=f"docs/decisions/{needle}",
            needle_padded=f"\\\"docs/decisions/{needle}",
        ).data()
    anchor: list[dict] = []
    seen_cids: set[str] = set()
    adr_path = None
    adr_url = None
    for r in rows:
        cid = r["claim_id"]
        if cid in seen_cids:
            continue
        seen_cids.add(cid)
        meta = _meta(r.get("metadata"))
        if not adr_path:
            adr_path = meta.get("repo_path")
            adr_url = meta.get("url")
        anchor.append({
            "claim_id": cid,
            "subject": r.get("subject"),
            "object": r.get("object"),
            "episode_id": r.get("episode_id"),
        })
    if not anchor:
        return {
            "adr_number": adr_number,
            "adr_repo_path": None,
            "adr_url": None,
            "anchor_claims": [],
            "dependents": [],
        }
    with ingestor.session() as s:
        deps_rows = s.run(
            WALK_DEPENDENTS,
            start_ids=[a["claim_id"] for a in anchor],
        ).data()
    dependents: list[dict] = []
    seen_dep_ids: set[str] = set()
    for r in deps_rows:
        cid = r.get("claim_id")
        if not cid or cid in seen_dep_ids:
            continue
        seen_dep_ids.add(cid)
        meta = _meta(r.get("metadata"))
        dependents.append({
            "depth": r.get("depth"),
            "claim_id": cid,
            "subject": r.get("subject"),
            "predicate": r.get("predicate"),
            "object": r.get("object"),
            "source": r.get("source"),
            "repo_path": meta.get("repo_path"),
            "url": meta.get("url"),
            "observed_at": r.get("observed_at"),
        })
    return {
        "adr_number": adr_number,
        "adr_repo_path": adr_path,
        "adr_url": adr_url,
        "anchor_claims": anchor,
        "dependents": dependents,
    }


# ────────────────────────────────────────────────────────────────────
#  Foundation drift — when superseded claims are BECAUSE_OF targets
# ────────────────────────────────────────────────────────────────────

FIND_FOUNDATION_DEPENDENTS = """
MATCH (target:Claim) WHERE target.claim_id IN $superseded_ids
MATCH (dep:Claim)-[r:BECAUSE_OF]->(target)
WHERE dep.claim_id <> target.claim_id
MATCH (ep:Episode)-[:OBSERVED]->(dep)
OPTIONAL MATCH (dep)-[:HAS_PREDICATE]->(p:Predicate)
RETURN target.claim_id AS target_claim_id,
       target.subject_text AS target_subject,
       target.object_text AS target_object,
       dep.claim_id AS dep_claim_id,
       dep.subject_text AS dep_subject,
       coalesce(p.canonical, dep.predicate_text) AS dep_predicate,
       dep.object_text AS dep_object,
       ep.source AS dep_source,
       ep.metadata AS dep_metadata,
       r.rationale AS rationale
"""


def find_foundation_drift(
    ingestor, superseded_claim_ids: list[str],
) -> list[dict]:
    """For each just-superseded Claim, find the dependents that
    BECAUSE_OF'd it. These are the foundations-just-moved cases the
    bot surfaces as a separate alert variant.

    Returns a list of dicts, one per (superseded_target → dependent)
    pair, keyed by ``dep_claim_id`` for de-dup if needed by the
    caller."""
    if not superseded_claim_ids:
        return []
    with ingestor.session() as s:
        rows = s.run(
            FIND_FOUNDATION_DEPENDENTS,
            superseded_ids=superseded_claim_ids,
        ).data()
    out: list[dict] = []
    for r in rows:
        meta = _meta(r.get("dep_metadata"))
        out.append({
            "target_claim_id": r["target_claim_id"],
            "target_subject": r.get("target_subject"),
            "target_object": r.get("target_object"),
            "dep_claim_id": r["dep_claim_id"],
            "dep_subject": r.get("dep_subject"),
            "dep_predicate": r.get("dep_predicate"),
            "dep_object": r.get("dep_object"),
            "dep_source": r.get("dep_source"),
            "dep_repo_path": meta.get("repo_path"),
            "dep_url": meta.get("url"),
            "dep_section_slug": (meta.get("parent_section_slug")
                                  or meta.get("section_slug")),
            "rationale": r.get("rationale") or "",
        })
    return out


# ────────────────────────────────────────────────────────────────────
#  Embed builders
# ────────────────────────────────────────────────────────────────────


def build_why_embed(result: dict, *, project_name: str):
    """Render a /why result as a Discord embed."""
    import discord
    topic = result.get("topic") or "(no topic)"
    live = result.get("live_claim")
    chain = result.get("chain") or []
    if not live:
        e = discord.Embed(
            title=f"❓ /why — no live belief found for `{topic}`",
            description=(
                "I couldn't find a live claim about this topic in the "
                f"`{project_name}` graph. Try `/sync` to refresh, or "
                "rephrase the topic with a more specific noun phrase."
            ),
            color=0x8E8E8E,  # grey
        )
        return e
    e = discord.Embed(
        title=f"🧬 /why — `{topic}`",
        description=(
            f"Currently believed: **{live['subject']}** → "
            f"_{live['predicate']}_ → **{live['object']}**"
        ),
        color=0x6FBA6F,  # green — distinct from the other styles
    )
    if not chain:
        e.add_field(
            name="(no prior chain)",
            value="No SUPERSEDES or BECAUSE_OF history yet for this claim.",
            inline=False,
        )
    else:
        # Skip the depth=0 entry — that's the live claim, already in
        # description. Render the rest as numbered steps.
        for i, step in enumerate(chain[1:], start=1):
            rel = step.get("rel_type") or "?"
            rel_label = {
                "SUPERSEDES": "↩ supersedes",
                "BECAUSE_OF": "🪨 because of",
            }.get(rel, rel)
            obj = step.get("object") or "(no value)"
            subject = step.get("subject") or "?"
            cite = _cite(step)
            value = (
                f"_{subject}_ → _{step.get('predicate')}_ → _{obj}_\n"
                f"{cite}"
            )
            rationale = step.get("rel_rationale") or ""
            if rationale:
                value += f"\n_{rel_label} rationale:_ {rationale[:200]}"
            # Phase 13 — surface validator audit when this step's
            # claim was admitted by an external validator (Loom).
            vid = (step.get("validator_id") or "").strip()
            if vid:
                try:
                    vscore = float(step.get("validator_score") or 0.0)
                except (TypeError, ValueError):
                    vscore = 0.0
                value += (
                    f"\n_validated by_ **{vid}** "
                    f"(score {vscore:.2f})"
                )
            e.add_field(
                name=f"{i}. {rel_label}  (depth {step['depth']})",
                value=value,
                inline=False,
            )
    e.set_footer(
        text=(f"project={project_name}  ·  walked SUPERSEDES + "
              f"BECAUSE_OF up to {MAX_HOPS} hops")
    )
    return e


def build_depends_on_embed(result: dict, *, project_name: str):
    """Render a /depends-on result as a Discord embed."""
    import discord
    n = result.get("adr_number")
    if not result.get("anchor_claims"):
        e = discord.Embed(
            title=f"❓ /depends-on — ADR {n:04d} not found",
            description=(
                f"No Episode in the `{project_name}` graph references "
                f"`docs/decisions/{n:04d}-…`. Either the ADR doesn't "
                f"exist yet, or its PR hasn't been merged + `/sync`-d."
            ),
            color=0x8E8E8E,
        )
        return e
    deps = result.get("dependents") or []
    title = (f"🪨 /depends-on — what's built on ADR {n:04d}")
    desc_parts = []
    repo_path = result.get("adr_repo_path")
    url = result.get("adr_url")
    if repo_path:
        if url:
            desc_parts.append(f"ADR file: [{repo_path}]({url})")
        else:
            desc_parts.append(f"ADR file: `{repo_path}`")
    desc_parts.append(
        f"This ADR has **{len(result['anchor_claims'])} claim(s)**, "
        f"depended on by **{len(deps)} downstream claim(s)**."
    )
    e = discord.Embed(
        title=title,
        description="\n".join(desc_parts),
        color=0x6FBA6F,
    )
    if not deps:
        e.add_field(
            name="No dependents",
            value=("Nothing in the graph BECAUSE_OF's this ADR's claims yet. "
                   "Safe to revisit without breaking downstream decisions."),
            inline=False,
        )
    else:
        for i, d in enumerate(deps[:10], start=1):
            obj = d.get("object") or "(no value)"
            subj = d.get("subject") or "?"
            cite = _cite({
                "source": d.get("source"),
                "repo_path": d.get("repo_path"),
                "url": d.get("url"),
            })
            value = (
                f"_{subj}_ → _{d.get('predicate')}_ → _{obj}_\n"
                f"{cite}"
            )
            e.add_field(
                name=f"{i}. depth {d['depth']}",
                value=value,
                inline=False,
            )
        if len(deps) > 10:
            e.add_field(
                name="​",
                value=f"_…and {len(deps) - 10} more not shown._",
                inline=False,
            )
    e.set_footer(text=f"project={project_name}")
    return e


def build_foundation_drift_embed(
    drift_rows: list[dict],
    *,
    project_name: str,
    new_episode_text: str = "",
    related_rationales: list[dict] | None = None,
):
    """Render a foundation-drift alert as a Discord embed. Built when
    a chat utterance just superseded a Claim that was a BECAUSE_OF
    target — meaning some downstream ADR's grounding moved.

    ``related_rationales`` (Phase 15.0) — optional list of rationale-
    similarity matches keyed off the affected dependent. Surfaces
    "where else in the graph was similar reasoning applied?" so the
    user has reach beyond the direct grounding chain.
    """
    import discord
    if not drift_rows:
        return None
    # Collapse to unique dependents (one row per dependent claim)
    seen: set[str] = set()
    by_dep: list[dict] = []
    for r in drift_rows:
        cid = r["dep_claim_id"]
        if cid in seen:
            continue
        seen.add(cid)
        by_dep.append(r)
    e = discord.Embed(
        title="🪨 Foundation drift — a downstream decision's grounding moved",
        description=(
            "A new claim just superseded a fact that other decisions in "
            "the graph were built on. Those decisions don't directly "
            "contradict the new claim — but their **rationale** no "
            "longer holds. Worth revisiting."
        ),
        color=0xE6C200,  # amber/yellow — distinct from orange contradiction
    )
    for i, r in enumerate(by_dep[:5], start=1):
        dep_label = r.get("dep_repo_path") or r.get("dep_source") or "(unknown)"
        slug = r.get("dep_section_slug") or ""
        if r.get("dep_url"):
            dep_label = f"[{dep_label}{(' §' + slug) if slug else ''}]({r['dep_url']})"
        elif slug:
            dep_label = f"`{r.get('dep_repo_path')}` §{slug}"
        else:
            dep_label = f"`{dep_label}`"
        target_obj = r.get("target_object") or "(no value)"
        rationale = r.get("rationale") or ""
        value = (
            f"**Depends on (now superseded):** _{r.get('target_subject')}_ → "
            f"_{target_obj}_\n"
            f"**Affected decision:** _{r.get('dep_subject')}_ → "
            f"_{r.get('dep_predicate')}_ → _{r.get('dep_object')}_\n"
            f"**Located in:** {dep_label}"
        )
        if rationale:
            value += f"\n**Original grounding:** {rationale[:180]}"
        e.add_field(name=f"Affected #{i}", value=value, inline=False)
    if len(by_dep) > 5:
        e.add_field(
            name="​",
            value=f"_…and {len(by_dep) - 5} more affected._",
            inline=False,
        )

    # Phase 15.0 — related reasoning, keyed off the first affected
    # dependent's subject+object. Pre-fetched at the call site.
    related = related_rationales or []
    if related:
        lines: list[str] = []
        for r in related[:2]:
            rt = (r.get("rel_type") or "?").lower()
            rationale_txt = (r.get("rationale") or "").strip()
            if not rationale_txt:
                continue
            src_subj = r.get("src_subject") or "?"
            tgt_subj = r.get("tgt_subject") or "?"
            score = r.get("score") or 0
            lines.append(
                f"• [{rt} · {score:.2f}] _{rationale_txt[:140]}_\n"
                f"   ↳ {src_subj} → {tgt_subj}"
            )
        if lines:
            e.add_field(
                name="Related reasoning elsewhere",
                value="\n".join(lines),
                inline=False,
            )

    # Phase 15.0 — explicit resolution paths. The user sees the
    # drift but otherwise has no obvious lever.
    next_steps = [
        "**To resolve, pick one:**",
        "• Update the affected ADR(s) to reflect the new grounding "
        "— or formally retire them if no longer load-bearing",
        "• Run `/why \"<topic>\"` to walk the full chain "
        "before deciding",
        "• Reply in this thread to discuss with the team",
    ]
    e.add_field(name="​", value="\n".join(next_steps), inline=False)

    e.set_footer(text=f"project={project_name}  ·  foundation drift")
    return e


# ────────────────────────────────────────────────────────────────────
#  Helpers
# ────────────────────────────────────────────────────────────────────


# ────────────────────────────────────────────────────────────────────
#  Phase 14 — rationale search (vector recall over edge rationales)
# ────────────────────────────────────────────────────────────────────


# AGE port: vector index on relationship properties doesn't exist
# server-side, so we split the recall into two steps:
#   1. sess.vec_query_edges("<rel>_rationale_emb", emb, k, min_score)
#      hits the pgvector side table and returns [(edge_id, score), ...]
#   2. RECALL_RATIONALES_FETCH joins those edge_ids back to the
#      endpoint Claims + their source Episodes via a Cypher MATCH.
#
# Per-rel-type config (rel_type label, side-table name,
# confidence-field name on the edge):
RATIONALE_EDGE_CONFIG = [
    ("SUPERSEDES", "supersedes_rationale_emb", "contradiction_p"),
    ("BECAUSE_OF", "because_of_rationale_emb", "confidence"),
    ("CONSIDERED", "considered_rationale_emb", "confidence"),
]

# Step 2 of rationale recall — once vec_query_edges returns edge_ids,
# join them back to their endpoint Claims and the Episodes that
# observed those Claims, so the caller can render a useful citation row.
# Per-rel-type because AGE's relationship type filter requires an
# explicit `[:<TYPE>]` pattern.
RECALL_RATIONALES_FETCH = {
    "SUPERSEDES": """
        UNWIND $edge_ids AS eid
        MATCH (src:Claim)-[r:SUPERSEDES]->(tgt:Claim)
        WHERE id(r) = eid
        OPTIONAL MATCH (srcep:Episode)-[:OBSERVED]->(src)
        OPTIONAL MATCH (tgtep:Episode)-[:OBSERVED]->(tgt)
        RETURN id(r) AS eid,
               r.rationale AS rationale,
               r.contradiction_p AS confidence,
               src.claim_id AS src_claim_id,
               src.subject_text AS src_subject,
               src.object_text AS src_object,
               tgt.claim_id AS tgt_claim_id,
               tgt.subject_text AS tgt_subject,
               tgt.object_text AS tgt_object,
               srcep.source AS src_source,
               srcep.metadata AS src_metadata,
               tgtep.source AS tgt_source,
               tgtep.metadata AS tgt_metadata
    """,
    "BECAUSE_OF": """
        UNWIND $edge_ids AS eid
        MATCH (src:Claim)-[r:BECAUSE_OF]->(tgt:Claim)
        WHERE id(r) = eid
        OPTIONAL MATCH (srcep:Episode)-[:OBSERVED]->(src)
        OPTIONAL MATCH (tgtep:Episode)-[:OBSERVED]->(tgt)
        RETURN id(r) AS eid,
               r.rationale AS rationale,
               r.confidence AS confidence,
               src.claim_id AS src_claim_id,
               src.subject_text AS src_subject,
               src.object_text AS src_object,
               tgt.claim_id AS tgt_claim_id,
               tgt.subject_text AS tgt_subject,
               tgt.object_text AS tgt_object,
               srcep.source AS src_source,
               srcep.metadata AS src_metadata,
               tgtep.source AS tgt_source,
               tgtep.metadata AS tgt_metadata
    """,
    "CONSIDERED": """
        UNWIND $edge_ids AS eid
        MATCH (src:Claim)-[r:CONSIDERED]->(tgt:Claim)
        WHERE id(r) = eid
        OPTIONAL MATCH (srcep:Episode)-[:OBSERVED]->(src)
        OPTIONAL MATCH (tgtep:Episode)-[:OBSERVED]->(tgt)
        RETURN id(r) AS eid,
               r.rationale AS rationale,
               r.confidence AS confidence,
               src.claim_id AS src_claim_id,
               src.subject_text AS src_subject,
               src.object_text AS src_object,
               tgt.claim_id AS tgt_claim_id,
               tgt.subject_text AS tgt_subject,
               tgt.object_text AS tgt_object,
               srcep.source AS src_source,
               srcep.metadata AS src_metadata,
               tgtep.source AS tgt_source,
               tgtep.metadata AS tgt_metadata
    """,
}


RATIONALE_SEARCH_DEFAULT_TAU = 0.55


def search_by_rationale(
    ingestor,
    query_text: str,
    *,
    k: int = 10,
    tau: float = RATIONALE_SEARCH_DEFAULT_TAU,
    edge_types: Optional[list[str]] = None,
) -> list[dict]:
    """Phase 14 — vector-search across edge rationales. Returns a
    unified list ranked by score across the requested edge types
    (defaults to all three: SUPERSEDES, BECAUSE_OF, CONSIDERED).
    Each result is a dict with rel_type, score, rationale, src + tgt
    claim info, and source episode metadata for citation rendering.

    Returns [] when no edges score above ``tau`` or when the query
    embedding fails."""
    query_text = (query_text or "").strip()
    if not query_text:
        return []
    try:
        emb = ingestor.embedder.embed(query_text)
    except Exception:
        log.exception("rationale_search: embed failed")
        return []
    requested = (
        set(edge_types) if edge_types is not None
        else {rt for rt, _, _ in RATIONALE_EDGE_CONFIG}
    )
    results: list[dict] = []
    for rel_type, side_table, _conf_field in RATIONALE_EDGE_CONFIG:
        if rel_type not in requested:
            continue
        try:
            with ingestor.session() as s:
                hits = s.vec_query_edges(
                    side_table, emb, k=k, min_score=tau
                )
                if not hits:
                    continue
                score_by_eid = {eid: score for eid, score in hits}
                fetch = RECALL_RATIONALES_FETCH[rel_type]
                rows = s.run(
                    fetch, edge_ids=[eid for eid, _ in hits]
                ).data()
                for row in rows:
                    row["rel_type"] = rel_type
                    row["score"] = score_by_eid.get(int(row["eid"]), 0.0)
        except Exception:
            log.exception(
                f"rationale_search: query failed for type={rel_type}"
            )
            continue
        # Preserve the original ordering: score descending.
        rows.sort(key=lambda r: r.get("score") or 0.0, reverse=True)
        for r in rows:
            results.append({
                "rel_type": r.get("rel_type"),
                "score": r.get("score"),
                "rationale": r.get("rationale"),
                "confidence": r.get("confidence"),
                "src": {
                    "claim_id": r.get("src_claim_id"),
                    "subject": r.get("src_subject"),
                    "object": r.get("src_object"),
                    "source": r.get("src_source"),
                    "metadata": r.get("src_metadata"),
                },
                "tgt": {
                    "claim_id": r.get("tgt_claim_id"),
                    "subject": r.get("tgt_subject"),
                    "object": r.get("tgt_object"),
                    "source": r.get("tgt_source"),
                    "metadata": r.get("tgt_metadata"),
                },
            })
    # Re-rank across types by score; cap at k overall.
    results.sort(key=lambda r: -(r.get("score") or 0))
    return results[:k]


def build_rationale_search_embed(
    results: list[dict], *, project_name: str, query: str,
):
    """Render rationale-search results as a Discord embed."""
    import discord
    if not results:
        return discord.Embed(
            title=f"🔍 Rationale search — {project_name}",
            description=(
                f"No edge rationales matched _{query}_ above τ. Try "
                f"different terms, or run `/sync` to ensure the "
                f"corpus is current."
            ),
            color=0x8E8E8E,
        )
    e = discord.Embed(
        title=f"🔍 Rationale search — {len(results)} match(es)",
        description=f"Query: _{query}_  ·  project={project_name}",
        color=0x9E5A2C,  # rust — distinct from the existing styles
    )
    for i, r in enumerate(results[:5], start=1):
        rel_label = {
            "SUPERSEDES": "↩ supersedes",
            "BECAUSE_OF": "🪨 because of",
            "CONSIDERED": "⚖️ considered",
        }.get(r["rel_type"], r["rel_type"])
        score = r.get("score") or 0.0
        rationale = (r.get("rationale") or "")[:180]
        src = r.get("src") or {}
        tgt = r.get("tgt") or {}
        src_text = (
            f"_{(src.get('subject') or '?')[:40]}_ → "
            f"_{(src.get('object') or '?')[:40]}_"
        )
        tgt_text = (
            f"_{(tgt.get('subject') or '?')[:40]}_ → "
            f"_{(tgt.get('object') or '?')[:40]}_"
        )
        src_cite = _cite({
            "source": src.get("source"),
            "repo_path": _meta(src.get("metadata")).get("repo_path"),
            "url": _meta(src.get("metadata")).get("url"),
        })
        value = (
            f"**Edge:** {rel_label}  ·  match {score:.0%}\n"
            f"**Rationale:** {rationale}\n"
            f"**From:** {src_text}\n"
            f"**To:** {tgt_text}\n"
            f"{src_cite}"
        )
        e.add_field(name=f"#{i}", value=value, inline=False)
    if len(results) > 5:
        e.add_field(
            name="​",
            value=f"_…and {len(results) - 5} more not shown._",
            inline=False,
        )
    e.set_footer(
        text=f"project={project_name}  ·  /rationale-search  ·  "
             f"τ={RATIONALE_SEARCH_DEFAULT_TAU}"
    )
    return e


def _meta(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except Exception:
            return {}
    return {}


def _cite(step: dict) -> str:
    """Compact origin line for a chain step."""
    repo_path = step.get("repo_path")
    url = step.get("url")
    if repo_path:
        if url:
            return f"📄 [{repo_path}]({url})"
        return f"📄 `{repo_path}`"
    speaker = step.get("speaker")
    if speaker:
        return f"💬 {speaker} on {step.get('source') or 'discord'}"
    return f"📦 `{step.get('source') or 'unknown'}`"


# Helper used by the bot when surfacing /why for a topic mentioned as
# the OBJECT of a claim too (e.g. "watchdog" might be the object of
# multiple claims). Returns the first ADR number found in any matched
# Episode's repo_path, or None.
_ADR_NUM_RE = re.compile(r"docs/decisions/(\d{4})-")


def adr_number_from_metadata(meta_raw) -> Optional[int]:
    meta = _meta(meta_raw)
    path = meta.get("repo_path") or ""
    m = _ADR_NUM_RE.search(path)
    if m:
        return int(m.group(1))
    return None
