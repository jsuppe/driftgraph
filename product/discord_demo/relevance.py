"""
Layer 1 — proactive relevance FYI for the Driftgraph Discord bot.

For every substantive chat message, after ingest, this module asks:
"is the user discussing something that's already documented in the
project's source-of-truth repo?" If yes (and the bot hasn't surfaced
the same section recently), the bot posts a low-key 📚 reply linking
the relevant section.

This is **not** drift detection. The contradiction path stays as it
is — alerts (⚠️) fire on actual conflicts. This module only surfaces
*relevance* — "FYI, the plan covers this" — even when there's no
contradiction.

See `docs/roadmap.md` Phase 4 for rationale and acceptance criteria.

Design choices:
  * **Reuse the embedding** the topic-window gate already computed.
    Cost of this layer = one Cypher query per message.
  * **Filter to repo episodes only** via `node.source STARTS WITH
    'sparkeye_repo_'`. Chat-to-chat relevance is pursued by the
    answer engine on @-mention; we don't want chat-to-chat 📚 spam.
  * **Per-channel cooldown.** Each surfaced episode goes into a
    deque; we won't re-cite the same section in the same channel
    until the cooldown elapses. Cooldown is the main noise control.
  * **Caller decides whether to fire.** This module just answers
    "what's the best repo match, if any?". Whether to suppress
    (because an alert fired, or because the bot was @-mentioned)
    is the bot's decision.
"""
from __future__ import annotations

import json
import logging
import re
import time
from collections import deque
from typing import Optional


log = logging.getLogger("driftgraph.relevance")


# AGE port: vector recall via sess.vec_query() against the
# episode_text_emb side table. Over-fetch and filter the
# source-prefix Python-side (the prefix can't go in vec_query).
FETCH_REPO_EPISODE_BY_VID = """
MATCH (ep:Episode) WHERE id(ep) = $vid
  AND ep.source STARTS WITH $source_prefix
RETURN ep.episode_id AS episode_id,
       ep.text       AS text,
       ep.source     AS source,
       ep.metadata   AS metadata,
       ep.observed_at AS observed_at
LIMIT 1
"""


class RelevanceFinder:
    """One per project. Holds the per-project Ingestor (source of
    the database session) and a per-channel cooldown cache."""

    def __init__(
        self,
        ingestor,
        *,
        project_name: str,
        source_prefix: str = "sparkeye_repo_",
        tau: float = 0.65,
        cooldown_minutes: int = 30,
        cooldown_capacity: int = 64,
    ):
        self.ingestor = ingestor
        self.project_name = project_name
        self.source_prefix = source_prefix
        self.tau = tau
        self.cooldown_seconds = cooldown_minutes * 60
        # Per-channel: deque of (episode_id, ts) — bounded to keep memory
        # in check on long-running channels.
        self._recent: dict[int, deque[tuple[str, float]]] = {}
        self._capacity = cooldown_capacity

    def _was_recent(self, channel_id: int, episode_id: str) -> bool:
        d = self._recent.get(channel_id)
        if not d:
            return False
        cutoff = time.time() - self.cooldown_seconds
        # Lazy eviction: drop expired from the left.
        while d and d[0][1] < cutoff:
            d.popleft()
        return any(eid == episode_id for eid, _ in d)

    def _mark_seen(self, channel_id: int, episode_id: str) -> None:
        d = self._recent.get(channel_id)
        if d is None:
            d = deque(maxlen=self._capacity)
            self._recent[channel_id] = d
        d.append((episode_id, time.time()))

    def find(
        self,
        msg_emb: list[float],
        *,
        channel_id: int,
    ) -> Optional[dict]:
        """Return the top repo match for ``msg_emb`` if it should be
        surfaced (score ≥ tau and not in this channel's cooldown
        cache). Otherwise return None.

        The caller should pass the SAME embedding the topic-window
        gate already computed for this message — the whole point of
        this layer being cheap is reusing that work.

        Synchronous; the bot wraps in ``asyncio.to_thread``."""
        K_FETCH = 10
        top: Optional[dict] = None
        try:
            with self.ingestor.session() as s:
                hits = s.vec_query(
                    "episode_text_emb", msg_emb,
                    k=K_FETCH, min_score=self.tau,
                )
                for vid, score in hits:
                    row = s.run(
                        FETCH_REPO_EPISODE_BY_VID,
                        vid=vid, source_prefix=self.source_prefix,
                    ).single()
                    if row:
                        top = dict(row)
                        top["score"] = score
                        break
        except Exception:
            log.exception("relevance: recall failed")
            return None
        if not top:
            return None
        episode_id = top.get("episode_id") or ""
        if self._was_recent(channel_id, episode_id):
            log.info(f"relevance: skip cited-recently {episode_id}")
            return None
        # Mark seen BEFORE returning so concurrent firings can't
        # double-cite. (Per-channel locking in the bot already
        # serializes message processing — this is belt-and-suspenders.)
        self._mark_seen(channel_id, episode_id)
        return top


# ────────────────────────────────────────────────────────────────────
#  Embed formatter
# ────────────────────────────────────────────────────────────────────

# Compact preview length for the embed body. Long enough to give
# context, short enough to not dominate the channel.
PREVIEW_CHARS = 220


def _meta(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except Exception:
            return {}
    return {}


def _short_preview(text: str) -> str:
    """One-line excerpt for the FYI embed: collapse whitespace, trim
    to PREVIEW_CHARS, ellipsis if cut. Strips leading markdown
    headings since the section title is shown separately."""
    if not text:
        return ""
    # Drop the leading H2 line if present — the title is shown above
    # the preview.
    lines = text.lstrip().splitlines()
    if lines and lines[0].startswith("## "):
        text = "\n".join(lines[1:])
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= PREVIEW_CHARS:
        return text
    return text[: PREVIEW_CHARS - 1].rstrip() + "…"


def build_fyi_embed(match: dict, *, project_name: str):
    """Build the discord.Embed for a relevance match. Imported lazily
    so unit tests of this module don't need discord.py."""
    import discord  # local import keeps relevance.py importable headless

    meta = _meta(match.get("metadata"))
    section_slug = meta.get("section_slug") or "(unknown)"
    parent_slug = meta.get("parent_section_slug") or section_slug
    repo_path = meta.get("repo_path") or "(unknown file)"
    url = meta.get("url")
    score = match.get("score") or 0.0

    title = f"📚 Related — {repo_path} #{parent_slug}"
    desc = _short_preview(match.get("text") or "")

    e = discord.Embed(
        title=title,
        description=desc,
        color=0x4F8EC2,  # blueish — distinct from the orange alert
    )
    if url:
        e.add_field(
            name="​",
            value=f"[Open on GitHub]({url})",
            inline=False,
        )
    e.set_footer(
        text=(f"project={project_name}  ·  match={score:.0%}  "
              f"·  cooldown=30m")
    )
    return e
