"""
Phase 10 — claim quality scoring.

A claim is more useful for downstream inference (search, /why,
foundation-drift detection, /decide grounding) when it has all the
graph structure that makes it interpretable beyond just its raw text.

We score each live Claim on five booleans (each 0 or 1):

  1. completeness — has subject, predicate, AND object set (the
     extractor enforces this for new claims; older claims could be
     missing the object field)
  2. provenance   — the source Episode has a citable origin (a
     repo URL, or a Discord speaker_display, or both)
  3. confidence   — extractor confidence ≥ 0.7
  4. groundedness — has at least one outbound BECAUSE_OF (Phase 9):
     "I depend on these prior facts"
  5. linkability  — has at least one INCOMING BECAUSE_OF: "something
     downstream is built on me"

Score = mean of the five. So a claim scores 0.8 when it has 4 of 5
dimensions; 0.4 when it has 2 of 5; etc.

Per-project quality = mean of all live claim scores.

This module is read-only — never writes to the graph.
"""
from __future__ import annotations

import json
import logging
from typing import Iterable


log = logging.getLogger("driftgraph.quality")


DIMENSIONS = (
    "completeness", "provenance", "confidence",
    "groundedness", "linkability",
    # Phase 13 — populated only when a Loom validator has signed off.
    # Threshold: validator_id is set AND validator_score >= 0.7.
    "logically_complete",
)


# AGE port: COUNT { ... } subqueries unsupported. Use staged
# OPTIONAL MATCH + count(DISTINCT ...) to compute BECAUSE_OF
# in/out degree without multiplying rows.
ALL_LIVE_CLAIMS_FOR_SCORING = """
MATCH (c:Claim) WHERE c.invalidated_at IS NULL
MATCH (ep:Episode)-[:OBSERVED]->(c)
OPTIONAL MATCH (c)-[:HAS_PREDICATE]->(p:Predicate)
OPTIONAL MATCH (c)-[ob:BECAUSE_OF]->()
WITH c, ep, p, count(DISTINCT ob) AS n_because_of_out
OPTIONAL MATCH (c)<-[ib:BECAUSE_OF]-()
WITH c, ep, p, n_because_of_out, count(DISTINCT ib) AS n_because_of_in
RETURN c.claim_id AS claim_id,
       c.subject_text AS subject,
       coalesce(p.canonical, c.predicate_text) AS predicate,
       c.object_text AS object,
       c.confidence AS confidence,
       c.observed_at AS observed_at,
       c.validator_id AS validator_id,
       c.validator_score AS validator_score,
       ep.episode_id AS episode_id,
       ep.source AS source,
       ep.kind AS kind,
       ep.metadata AS episode_metadata,
       n_because_of_out,
       n_because_of_in
"""


def _meta(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except Exception:
            return {}
    return {}


def score_claim(row: dict) -> dict:
    """Score one claim row (from ``ALL_LIVE_CLAIMS_FOR_SCORING``).
    Returns ``{"score": float, "dimensions": {dim: bool, ...},
    "claim_id": str}``."""
    meta = _meta(row.get("episode_metadata"))
    completeness = bool(
        (row.get("subject") or "").strip()
        and (row.get("predicate") or "").strip()
        and (row.get("object") or "").strip()
    )
    provenance = bool(
        meta.get("url")
        or meta.get("speaker_display")
        or meta.get("speaker")
        or meta.get("repo_path")
    )
    try:
        conf = float(row.get("confidence") or 0.0)
    except (TypeError, ValueError):
        conf = 0.0
    confidence = conf >= 0.7
    groundedness = (row.get("n_because_of_out") or 0) > 0
    linkability = (row.get("n_because_of_in") or 0) > 0
    # Phase 13 — only counts as "logically complete" when an external
    # validator (Loom) has signed off with sufficient confidence.
    # Claims without a validator are never logically complete; this
    # is correct (the dimension means "passed a logical-shape audit",
    # which we can't assert about plain extracted claims).
    try:
        v_score = float(row.get("validator_score") or 0.0)
    except (TypeError, ValueError):
        v_score = 0.0
    logically_complete = bool(
        (row.get("validator_id") or "").strip()
    ) and v_score >= 0.7

    dims = {
        "completeness": completeness,
        "provenance": provenance,
        "confidence": confidence,
        "groundedness": groundedness,
        "linkability": linkability,
        "logically_complete": logically_complete,
    }
    score = sum(1 for v in dims.values() if v) / len(dims)
    return {
        "claim_id": row.get("claim_id"),
        "subject": row.get("subject"),
        "predicate": row.get("predicate"),
        "object": row.get("object"),
        "source": row.get("source"),
        "kind": row.get("kind"),
        "validator_id": row.get("validator_id"),
        "validator_score": v_score,
        "score": score,
        "dimensions": dims,
        "_meta": meta,  # internal — used by the embed builder for citations
    }


WARRANT_LIVE_CLAIMS_FOR_SCORING = """
MATCH (c:Claim) WHERE c.invalidated_at IS NULL
MATCH (ep:Episode)-[:OBSERVED]->(c)
WHERE ep.kind = 'warrant'
OPTIONAL MATCH (c)-[:HAS_PREDICATE]->(p:Predicate)
OPTIONAL MATCH (c)-[ob:BECAUSE_OF]->()
WITH c, ep, p, count(DISTINCT ob) AS n_because_of_out
OPTIONAL MATCH (c)<-[ib:BECAUSE_OF]-()
WITH c, ep, p, n_because_of_out, count(DISTINCT ib) AS n_because_of_in
RETURN c.claim_id AS claim_id,
       c.subject_text AS subject,
       coalesce(p.canonical, c.predicate_text) AS predicate,
       c.object_text AS object,
       c.confidence AS confidence,
       c.observed_at AS observed_at,
       c.validator_id AS validator_id,
       c.validator_score AS validator_score,
       ep.episode_id AS episode_id,
       ep.source AS source,
       ep.kind AS kind,
       ep.metadata AS episode_metadata,
       n_because_of_out,
       n_because_of_in
"""


def compute_warrant_quality(ingestor) -> dict:
    """Phase 13 — quality scoring scoped to kind='warrant' claims
    only. Used by `/warrants` to surface the validator-admitted
    subset's health distinctly from the project-wide `/quality`."""
    with ingestor.session() as s:
        rows = s.run(WARRANT_LIVE_CLAIMS_FOR_SCORING).data()
    if not rows:
        return {
            "n_claims": 0,
            "overall_score": 0.0,
            "per_dimension_pct": {d: 0.0 for d in DIMENSIONS},
            "top_high": [],
            "top_low": [],
            "by_validator": {},
        }
    scored = [score_claim(r) for r in rows]
    n = len(scored)
    overall = sum(c["score"] for c in scored) / n
    per_dim_pct = {
        d: 100.0 * sum(1 for c in scored if c["dimensions"][d]) / n
        for d in DIMENSIONS
    }
    high = sorted(
        scored, key=lambda c: (-c["score"], c["claim_id"] or "")
    )[:5]
    low_candidates = [c for c in scored if c["score"] < 1.0]
    low = sorted(
        low_candidates, key=lambda c: (c["score"], c["claim_id"] or "")
    )[:5]
    # Per-validator breakdown — useful for "which Loom validator is
    # producing the highest-quality output?"
    by_validator: dict[str, dict] = {}
    for c in scored:
        v = c.get("validator_id") or "(unknown)"
        if v not in by_validator:
            by_validator[v] = {
                "n": 0, "mean_score": 0.0, "mean_validator_score": 0.0,
            }
        b = by_validator[v]
        b["n"] += 1
        b["mean_score"] += c["score"]
        b["mean_validator_score"] += c.get("validator_score") or 0.0
    for v, b in by_validator.items():
        b["mean_score"] /= max(b["n"], 1)
        b["mean_validator_score"] /= max(b["n"], 1)
    return {
        "n_claims": n,
        "overall_score": overall,
        "per_dimension_pct": per_dim_pct,
        "top_high": high,
        "top_low": low,
        "by_validator": by_validator,
    }


def build_warrants_embed(report: dict, *, project_name: str):
    """Render a /warrants report. Same shape as build_quality_embed
    but with a per-validator breakdown and a tweaked title/footer."""
    import discord
    n = report["n_claims"]
    if n == 0:
        e = discord.Embed(
            title=f"📜 Warrants — {project_name}",
            description=(
                "No warrant-kind claims in the graph yet. Loom's "
                "validators haven't admitted any. Once Loom POSTs "
                "validated warrants to `/warrants`, they'll show "
                "up here with per-validator breakdowns."
            ),
            color=0x8E8E8E,
        )
        return e
    overall = report["overall_score"]
    if overall >= 0.75:
        color = 0x6FBA6F
    elif overall >= 0.5:
        color = 0xE6C200
    else:
        color = 0xCF3838
    e = discord.Embed(
        title=f"📜 Warrants — {project_name}",
        description=(
            f"Overall warrant score: **{overall * 100:.0f}%**  ·  "
            f"based on **{n}** validator-admitted claim(s).\n\n"
            f"Each warrant is scored on 6 dimensions including "
            f"`logically_complete` (validator score ≥ 0.7)."
        ),
        color=color,
    )
    pct = report["per_dimension_pct"]
    dim_lines = []
    for d in DIMENSIONS:
        v = pct[d]
        n_d = int(round(v * n / 100.0))
        dim_lines.append(
            f"`{_bar(v)}` **{d:<18}** {v:>5.1f}%  ({n_d}/{n})"
        )
    e.add_field(
        name="By dimension",
        value="\n".join(dim_lines),
        inline=False,
    )
    by_v = report.get("by_validator") or {}
    if by_v:
        v_lines = []
        for v_id, info in sorted(by_v.items(),
                                  key=lambda kv: -kv[1]["n"]):
            v_lines.append(
                f"• **{v_id}** — {info['n']} claim(s), "
                f"mean structural {info['mean_score']*100:.0f}%, "
                f"mean validator {info['mean_validator_score']:.2f}"
            )
        e.add_field(
            name="By validator",
            value="\n".join(v_lines),
            inline=False,
        )
    if report["top_high"]:
        lines = [
            f"`{int(c['score']*100):>3}%` {_claim_one_line(c)}"
            for c in report["top_high"]
        ]
        e.add_field(
            name="Top 5 warrant anchors",
            value="\n".join(lines),
            inline=False,
        )
    if report["top_low"]:
        lines = []
        for c in report["top_low"]:
            score_pct = int(round(c["score"] * 100))
            missing = _missing_dims(c)
            lines.append(
                f"`{score_pct:>3}%` {_claim_one_line(c)}  "
                f"_(missing: {missing})_"
            )
        e.add_field(
            name="Top 5 warrant cleanup candidates",
            value="\n".join(lines),
            inline=False,
        )
    e.set_footer(
        text=(f"project={project_name}  ·  /warrants  ·  "
              f"validator-admitted claims only")
    )
    return e


def compute_project_quality(ingestor) -> dict:
    """Score every live claim in this project's database. Returns a
    project-level summary suitable for rendering as the /quality
    embed:

        {
            "n_claims": int,
            "overall_score": float,                # mean of per-claim scores
            "per_dimension_pct": {dim: float, ...}, # % of claims with that dim true
            "top_high": [scored_claim, ...],       # top 5 by score (ties broken by id)
            "top_low": [scored_claim, ...],        # bottom 5 by score
        }

    Empty project (no live claims) returns the same shape with zeros."""
    with ingestor.session() as s:
        rows = s.run(ALL_LIVE_CLAIMS_FOR_SCORING).data()
    if not rows:
        return {
            "n_claims": 0,
            "overall_score": 0.0,
            "per_dimension_pct": {d: 0.0 for d in DIMENSIONS},
            "top_high": [],
            "top_low": [],
        }
    scored = [score_claim(r) for r in rows]
    n = len(scored)
    overall = sum(c["score"] for c in scored) / n
    per_dim_pct = {
        d: 100.0 * sum(1 for c in scored if c["dimensions"][d]) / n
        for d in DIMENSIONS
    }
    # Sort by (score desc, claim_id) for deterministic ties
    high = sorted(
        scored, key=lambda c: (-c["score"], c["claim_id"] or "")
    )[:5]
    # Sort by (score asc, claim_id) — only include claims that have
    # AT LEAST one dimension off, otherwise "top low" is just random
    # 1.0 claims when the project is healthy.
    low_candidates = [c for c in scored if c["score"] < 1.0]
    low = sorted(
        low_candidates, key=lambda c: (c["score"], c["claim_id"] or "")
    )[:5]
    return {
        "n_claims": n,
        "overall_score": overall,
        "per_dimension_pct": per_dim_pct,
        "top_high": high,
        "top_low": low,
    }


# ────────────────────────────────────────────────────────────────────
#  Embed builder
# ────────────────────────────────────────────────────────────────────


def _short(text: str, n: int = 60) -> str:
    text = (text or "").strip()
    if len(text) <= n:
        return text
    return text[: n - 1].rstrip() + "…"


def _claim_one_line(c: dict) -> str:
    subj = _short(c.get("subject") or "", 30)
    pred = _short(c.get("predicate") or "", 25)
    obj = _short(c.get("object") or "", 40)
    return f"_{subj}_ → _{pred}_ → _{obj}_"


def _missing_dims(c: dict) -> str:
    """Compact list of which dimensions failed for this claim. Used
    to make the 'cleanup candidates' list actionable rather than
    just naming the score."""
    short = {
        "completeness": "S/P/O",
        "provenance": "src",
        "confidence": "conf",
        "groundedness": "grd",
        "linkability": "lnk",
        "logically_complete": "logic",
    }
    fails = [short[d] for d in DIMENSIONS if not c["dimensions"][d]]
    return ", ".join(fails) if fails else "—"


def _bar(pct: float, width: int = 10) -> str:
    """Tiny ASCII bar for a percentage 0-100."""
    filled = int(round(width * (pct / 100.0)))
    return "█" * filled + "░" * (width - filled)


def build_quality_embed(report: dict, *, project_name: str):
    """Render the /quality report as a Discord embed."""
    import discord
    n = report["n_claims"]
    overall = report["overall_score"]
    if n == 0:
        e = discord.Embed(
            title=f"🩺 Quality — {project_name}",
            description=(
                f"No live claims in the `{project_name}` graph yet. "
                f"Try `/sync` to ingest the project's repo, or chat "
                f"some substantive messages in a routed channel."
            ),
            color=0x8E8E8E,
        )
        return e

    # Color tracks overall score: red < 0.5, amber 0.5–0.75, green > 0.75
    if overall >= 0.75:
        color = 0x6FBA6F
    elif overall >= 0.5:
        color = 0xE6C200
    else:
        color = 0xCF3838

    e = discord.Embed(
        title=f"🩺 Project quality — {project_name}",
        description=(
            f"Overall score: **{overall * 100:.0f}%**  ·  "
            f"based on **{n}** live claim(s)\n\n"
            f"Each claim is scored on 5 dimensions (1 point each): "
            f"completeness, provenance, confidence, groundedness "
            f"(`BECAUSE_OF` out), linkability (`BECAUSE_OF` in)."
        ),
        color=color,
    )

    # Per-dimension breakdown as a single field with bars
    dim_lines = []
    pct = report["per_dimension_pct"]
    for d in DIMENSIONS:
        v = pct[d]
        n_d = int(round(v * n / 100.0))
        dim_lines.append(
            f"`{_bar(v)}` **{d:<13}** {v:>5.1f}%  ({n_d}/{n})"
        )
    e.add_field(
        name="By dimension",
        value="\n".join(dim_lines),
        inline=False,
    )

    if report["top_high"]:
        lines = []
        for c in report["top_high"]:
            score_pct = int(round(c["score"] * 100))
            lines.append(
                f"`{score_pct:>3}%` {_claim_one_line(c)}"
            )
        e.add_field(
            name="Top 5 high-quality claims (anchors)",
            value="\n".join(lines),
            inline=False,
        )

    if report["top_low"]:
        lines = []
        for c in report["top_low"]:
            score_pct = int(round(c["score"] * 100))
            missing = _missing_dims(c)
            lines.append(
                f"`{score_pct:>3}%` {_claim_one_line(c)}  "
                f"_(missing: {missing})_"
            )
        e.add_field(
            name="Top 5 cleanup candidates",
            value="\n".join(lines),
            inline=False,
        )

    e.set_footer(
        text=(f"project={project_name}  ·  /quality  ·  "
              f"raise grounded% by writing /decide rationales that "
              f"cite priors")
    )
    return e
