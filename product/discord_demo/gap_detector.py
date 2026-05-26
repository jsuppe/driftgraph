"""
Phase 11 — gap detection.

Periodic + on-demand scans of the project graph for patterns that
indicate the spec is incomplete or unhealthy. Each detector is a
single Cypher query; results are bundled into a 🛠 embed and surfaced
in the routed channel.

Two entry points share the same scan logic:

  * ``scan_all(ingestor)`` — runs every detector, returns a dict
    keyed by detector name. Used by both `/gaps` (on-demand) and the
    background ``_gap_detector_loop`` in the bot.
  * The background loop adds dedup: each finding is keyed by
    `(detector, target_id)` and surfaced at most once per
    GAP_SUPPRESS_HOURS in the same channel.

Detectors in this first slice:

  1. un_grounded_adrs — ADR Episodes whose Claims have no outbound
     BECAUSE_OF. The decision exists; the rationale isn't in the
     graph. Most actionable target for `/decide` retrospective edits.
  2. no_alternatives_decisions — ADR Episodes whose Claims have no
     outbound CONSIDERED. Decision was made without recording the
     rejected alternatives.
  3. orphan_entities — Entities with exactly 1 incoming claim. Likely
     near-canonicalization misses or one-off mentions.
  4. chat_only_hot_entities — Entities with ≥3 chat-sourced claims
     and 0 authoritative-sourced claims. Concepts discussed in chat
     but never promoted to the spec.

This module never writes to the graph.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Iterable


log = logging.getLogger("driftgraph.gap_detector")


# ────────────────────────────────────────────────────────────────────
#  Cypher
# ────────────────────────────────────────────────────────────────────

# ADR Episodes are identified by metadata containing the ADR file path.
# We can't predicate-match on JSON sub-fields directly (metadata is
# stored as a JSON-encoded string), so we use CONTAINS on the path
# pattern. The ADR file convention is `docs/decisions/NNNN-slug.md`.
_ADR_PATH_NEEDLE = '"repo_path": "docs/decisions/'

# AGE port: COUNT { ... } subqueries (Cypher 5) and pattern
# comprehensions aren't supported. Use OPTIONAL MATCH + count()
# instead. ORDER BY references RETURN aliases per AGE convention.
UN_GROUNDED_ADRS = """
MATCH (ep:Episode)
WHERE ep.metadata CONTAINS $needle
MATCH (ep)-[:OBSERVED]->(c:Claim)
WHERE c.invalidated_at IS NULL
WITH ep, count(c) AS n_claims
WHERE n_claims > 0
OPTIONAL MATCH (ep)-[:OBSERVED]->(g:Claim)-[:BECAUSE_OF]->()
WITH ep, n_claims, count(DISTINCT g) AS n_grounded
WHERE n_grounded = 0
RETURN ep.episode_id AS episode_id,
       ep.metadata AS metadata,
       ep.observed_at AS observed_at,
       n_claims
ORDER BY observed_at DESC
LIMIT $limit
"""

NO_ALTERNATIVES_DECISIONS = """
MATCH (ep:Episode)
WHERE ep.metadata CONTAINS $needle
MATCH (ep)-[:OBSERVED]->(c:Claim)
WHERE c.invalidated_at IS NULL
WITH ep, count(c) AS n_claims
WHERE n_claims > 0
OPTIONAL MATCH (ep)-[:OBSERVED]->(g:Claim)-[:CONSIDERED]->()
WITH ep, n_claims, count(DISTINCT g) AS n_considered
WHERE n_considered = 0
RETURN ep.episode_id AS episode_id,
       ep.metadata AS metadata,
       ep.observed_at AS observed_at,
       n_claims
ORDER BY observed_at DESC
LIMIT $limit
"""

ORPHAN_ENTITIES = """
MATCH (e:Entity)<-[:ABOUT]-(c:Claim)
WITH e, count(c) AS n_claims
WHERE n_claims = 1
MATCH (e)<-[:ABOUT]-(c:Claim)
MATCH (ep:Episode)-[:OBSERVED]->(c)
RETURN e.entity_id AS entity_id,
       e.canonical AS canonical,
       c.claim_id AS claim_id,
       c.subject_text AS subject_text,
       c.object_text AS object_text,
       ep.source AS source,
       ep.metadata AS metadata,
       e.canonical AS canonical_sort
ORDER BY canonical_sort
LIMIT $limit
"""

CHAT_ONLY_HOT_ENTITIES = """
MATCH (e:Entity)<-[:ABOUT {role:'subject'}]-(c:Claim)
MATCH (ep:Episode)-[:OBSERVED]->(c)
WITH e,
     count(c) AS n_claims,
     count(CASE WHEN coalesce(ep.kind, 'authoritative') = 'authoritative'
                THEN 1 END) AS n_authoritative,
     count(CASE WHEN coalesce(ep.kind, 'authoritative') = 'chat'
                THEN 1 END) AS n_chat
WHERE n_chat >= $min_chat AND n_authoritative = 0
RETURN e.entity_id AS entity_id,
       e.canonical AS canonical,
       n_claims,
       n_chat
ORDER BY n_chat DESC
LIMIT $limit
"""


# ────────────────────────────────────────────────────────────────────
#  Scan
# ────────────────────────────────────────────────────────────────────


def _meta(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except Exception:
            return {}
    return {}


def scan_all(
    ingestor,
    *,
    per_detector_limit: int = 20,
    chat_hot_min_claims: int = 3,
) -> dict:
    """Run every detector against ``ingestor``'s database. Returns:

        {
            "un_grounded_adrs":          [finding, ...],
            "no_alternatives_decisions": [finding, ...],
            "orphan_entities":           [finding, ...],
            "chat_only_hot_entities":    [finding, ...],
        }

    Each finding is a dict with at least ``key`` (a stable string for
    dedup) and ``label`` (a short human-readable identifier)."""
    out: dict[str, list[dict]] = {}
    with ingestor.session() as s:
        # 1. Un-grounded ADRs
        rows = s.run(
            UN_GROUNDED_ADRS,
            needle=_ADR_PATH_NEEDLE,
            limit=per_detector_limit,
        ).data()
        out["un_grounded_adrs"] = [
            _shape_adr_finding(r, detector="un_grounded_adrs")
            for r in rows
        ]
        # 2. Decisions with no CONSIDERED
        rows = s.run(
            NO_ALTERNATIVES_DECISIONS,
            needle=_ADR_PATH_NEEDLE,
            limit=per_detector_limit,
        ).data()
        out["no_alternatives_decisions"] = [
            _shape_adr_finding(r, detector="no_alternatives_decisions")
            for r in rows
        ]
        # 3. Orphan entities
        rows = s.run(
            ORPHAN_ENTITIES,
            limit=per_detector_limit,
        ).data()
        out["orphan_entities"] = [
            _shape_orphan_finding(r) for r in rows
        ]
        # 4. Chat-only hot entities
        rows = s.run(
            CHAT_ONLY_HOT_ENTITIES,
            min_chat=chat_hot_min_claims,
            limit=per_detector_limit,
        ).data()
        out["chat_only_hot_entities"] = [
            _shape_chat_hot_finding(r) for r in rows
        ]
    return out


def _adr_number_from(meta: dict) -> str:
    """Extract the 4-digit ADR number from a `repo_path` metadata
    field. Returns the digit string, or empty when not found."""
    path = meta.get("repo_path") or ""
    m = re.search(r"docs/decisions/(\d{4})-", path)
    return m.group(1) if m else ""


def _shape_adr_finding(row: dict, *, detector: str) -> dict:
    meta = _meta(row.get("metadata"))
    adr_num = _adr_number_from(meta)
    repo_path = meta.get("repo_path") or "(unknown ADR file)"
    label = (f"ADR {adr_num}" if adr_num else repo_path)
    return {
        "detector": detector,
        "key": f"{detector}:{row['episode_id']}",
        "label": label,
        "episode_id": row["episode_id"],
        "adr_number": adr_num,
        "repo_path": repo_path,
        "url": meta.get("url"),
        "n_claims": row.get("n_claims", 0),
        "observed_at": row.get("observed_at"),
    }


def _shape_orphan_finding(row: dict) -> dict:
    meta = _meta(row.get("metadata"))
    canonical = row.get("canonical") or "(unnamed)"
    return {
        "detector": "orphan_entities",
        "key": f"orphan_entities:{row['entity_id']}",
        "label": canonical,
        "entity_id": row["entity_id"],
        "canonical": canonical,
        "claim_id": row.get("claim_id"),
        "subject_text": row.get("subject_text"),
        "object_text": row.get("object_text"),
        "source": row.get("source"),
        "repo_path": meta.get("repo_path"),
        "url": meta.get("url"),
        "speaker": meta.get("speaker_display") or meta.get("speaker"),
    }


def _shape_chat_hot_finding(row: dict) -> dict:
    canonical = row.get("canonical") or "(unnamed)"
    return {
        "detector": "chat_only_hot_entities",
        "key": f"chat_only_hot_entities:{row['entity_id']}",
        "label": canonical,
        "entity_id": row["entity_id"],
        "canonical": canonical,
        "n_claims": row.get("n_claims", 0),
        "n_chat": row.get("n_chat", 0),
    }


# ────────────────────────────────────────────────────────────────────
#  Embed builders
# ────────────────────────────────────────────────────────────────────


def _short(text: str, n: int = 60) -> str:
    text = (text or "").strip()
    if len(text) <= n:
        return text
    return text[: n - 1].rstrip() + "…"


# Brown/wrench color, distinct from the existing 6 styles.
GAP_EMBED_COLOR = 0x8B6F47


def build_gaps_embed(
    findings_by_detector: dict[str, list[dict]],
    *,
    project_name: str,
    on_demand: bool = False,
):
    """Render all detectors' findings as a single 🛠 embed. Returns
    None when there are zero findings across all detectors (caller
    suppresses the post for the periodic loop; on-demand still
    posts a "no gaps" message)."""
    import discord
    n_total = sum(len(v) for v in findings_by_detector.values())
    if n_total == 0:
        if not on_demand:
            return None
        e = discord.Embed(
            title=f"🛠 No gaps found — {project_name}",
            description=(
                "Every detector returned zero findings. Either the "
                "graph is in great shape or the detectors are too "
                "loose. (Detectors today: un-grounded ADRs, no-"
                "alternatives decisions, orphan entities, chat-only "
                "hot entities.)"
            ),
            color=0x6FBA6F,  # green
        )
        return e

    title = (
        f"🛠 Gap report — {project_name}  ·  {n_total} finding(s)"
        if on_demand
        else f"🛠 Gaps found — {project_name}  ·  {n_total} finding(s)"
    )
    description = (
        "These patterns indicate the project graph is missing "
        "structure that future inference (`/why`, `/depends-on`, "
        "drift detection) will benefit from. Each line below is a "
        "candidate for a `/decide` rationale, an entity merge, or "
        "an explicit alternative-considered edge."
    )
    e = discord.Embed(
        title=title,
        description=description,
        color=GAP_EMBED_COLOR,
    )

    sections = [
        ("un_grounded_adrs",
         "🪨 ADRs missing grounding (`BECAUSE_OF`)",
         _format_adr_findings,
         ("Edit the ADR's rationale to cite the prior facts it "
          "depends on, then merge + `/sync`.")),
        ("no_alternatives_decisions",
         "⚖️ ADRs missing alternatives (`CONSIDERED`)",
         _format_adr_findings,
         ("Add a 'Considered: X, Y, Z' section to the ADR, then "
          "merge + `/sync`.")),
        ("chat_only_hot_entities",
         "💬 Concepts hot in chat but absent from the spec",
         _format_chat_hot_findings,
         ("`/decide` an ADR for these to lift them from chat into "
          "the source of truth.")),
        ("orphan_entities",
         "🧩 Orphan entities (1 claim only)",
         _format_orphan_findings,
         ("Often near-canonicalization misses or typos. Inspect "
          "via `/why <name>` to see the lone claim's context.")),
    ]
    for key, heading, fmt, hint in sections:
        items = findings_by_detector.get(key) or []
        if not items:
            continue
        body = fmt(items[:5])
        if len(items) > 5:
            body += f"\n_…and {len(items) - 5} more._"
        body += f"\n_{hint}_"
        e.add_field(
            name=f"{heading}  ({len(items)})",
            value=body,
            inline=False,
        )
    e.set_footer(
        text=(f"project={project_name}  ·  "
              + ("/gaps (on-demand)" if on_demand
                 else "background scan")
              + f"  ·  {n_total} finding(s)")
    )
    return e


def _format_adr_findings(items: list[dict]) -> str:
    lines = []
    for f in items:
        rp = f.get("repo_path") or "(unknown)"
        url = f.get("url")
        link = f"[{rp}]({url})" if url else f"`{rp}`"
        lines.append(f"• {link}  ·  {f.get('n_claims', 0)} claim(s)")
    return "\n".join(lines)


def _format_orphan_findings(items: list[dict]) -> str:
    lines = []
    for f in items:
        canon = _short(f.get("canonical") or "(unnamed)", 50)
        sub = _short(f.get("subject_text") or "", 30)
        obj = _short(f.get("object_text") or "(no value)", 30)
        cite = ""
        if f.get("repo_path"):
            cite = f"  ·  {f['repo_path']}"
        elif f.get("speaker"):
            cite = f"  ·  {f['speaker']}"
        lines.append(f"• **{canon}** — _{sub}_ → _{obj}_{cite}")
    return "\n".join(lines)


def _format_chat_hot_findings(items: list[dict]) -> str:
    lines = []
    for f in items:
        canon = _short(f.get("canonical") or "(unnamed)", 50)
        n_chat = f.get("n_chat", 0)
        lines.append(
            f"• **{canon}** — {n_chat} chat claim(s), 0 authoritative"
        )
    return "\n".join(lines)
