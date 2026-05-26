"""
Mention-answering for the Driftgraph Discord bot.

When a Discord user @mentions Caspar, the bot composes a reply using
(a) live claims and recent episodes from this project's Driftgraph
that semantically match the question, plus (b) the last few turns
in this channel's conversation. It does NOT browse the live web,
read a separate vector store, or call out to other services — the
"knowledge" the bot has is exactly what's been ingested into the
project's Neo4j database.

This module is deliberately small and contained. The bot ingests
mention messages through the normal claim-extraction path AS WELL —
so a mention that contains a fact still feeds drift detection.
Answering happens in addition to, not instead of, ingest.

Design notes:
  * Ollama is called the same way ClaimExtractor does — POST to
    /api/generate, temperature 0, stream False. Reuses the bot's
    existing model (llama3.1:8b) so we don't pay another model
    pull / RAM hit.
  * Vector recall uses the project's existing Neo4j vector indexes
    (claim_subject_vec for live claims, episode_text_vec for
    recently-ingested episodes). No extra index, no extra DDL.
  * Replies are plain text, not embeds. Embeds are reserved for
    drift alerts so the channel's two notification styles stay
    visually distinct.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Iterable, Optional

import requests


log = logging.getLogger("driftgraph.answer")


# ────────────────────────────────────────────────────────────────────
#  Cypher
# ────────────────────────────────────────────────────────────────────

# AGE port: vector recall goes through sess.vec_query() against the
# pgvector side tables. Each vec_query returns (vertex_id, score)
# pairs; we then UNWIND vertex_ids and MATCH-by-id() to fetch the
# row shape.
FETCH_CLAIMS_BY_VIDS = """
UNWIND $vids AS vid
MATCH (c:Claim) WHERE id(c) = vid AND c.invalidated_at IS NULL
MATCH (ep:Episode)-[:OBSERVED]->(c)
OPTIONAL MATCH (c)-[:HAS_PREDICATE]->(p:Predicate)
RETURN id(c) AS vid,
       c.subject_text AS subject,
       coalesce(p.canonical, c.predicate_text) AS predicate,
       c.object_text AS object,
       c.confidence AS confidence,
       c.polarity AS polarity,
       ep.source AS source,
       ep.metadata AS metadata,
       ep.observed_at AS observed_at
"""

FETCH_EPISODES_BY_VIDS = """
UNWIND $vids AS vid
MATCH (ep:Episode) WHERE id(ep) = vid
RETURN id(ep) AS vid,
       ep.episode_id AS episode_id,
       ep.text AS text,
       ep.source AS source,
       ep.metadata AS metadata,
       ep.observed_at AS observed_at
"""

# Last N turns in the same conversation, oldest-first, so the LLM sees
# the natural reading order.
CONVERSATION_TURNS = """
MATCH (ep:Episode {conversation_id: $conv_id})
WHERE ep.observed_at >= $cutoff
RETURN ep.text AS text, ep.metadata AS metadata,
       ep.observed_at AS observed_at
ORDER BY observed_at ASC
LIMIT $k
"""


# ────────────────────────────────────────────────────────────────────
#  Engine
# ────────────────────────────────────────────────────────────────────

ANSWER_PROMPT = """You are Caspar, an assistant for the {project_name} project on a Discord chat. A user just @mentioned you with a question. Use the project's knowledge graph (FACTS + DOC EXCERPTS) to answer.

If the relevant info isn't in the FACTS or DOC EXCERPTS, say so plainly — don't invent. It's better to say "I don't have that in the graph yet" than to guess.

Reply in 1–4 short sentences. Plain text, no Discord embed syntax. If you cite a source, mention the file or speaker name briefly. Don't restate the question.

USER QUESTION:
{question}

FACTS (live claims from the project's knowledge graph):
{facts}

DOC EXCERPTS (semantically related ingested text — repo docs and prior chat):
{excerpts}

CONVERSATION CONTEXT (last few turns in this channel, oldest first):
{conversation}

YOUR REPLY (1–4 sentences, plain text):"""


class AnswerEngine:
    """One engine per project. Holds the per-project Ingestor (which
    knows the right Neo4j database) and the Ollama config."""

    def __init__(
        self,
        ingestor,
        *,
        project_name: str,
        model: str = "llama3.1:8b",
        endpoint: str = "http://localhost:11434",
        top_k_claims: int = 8,
        top_k_episodes: int = 6,
        recall_min_score: float = 0.55,
        conv_max_turns: int = 8,
        conv_lookback_minutes: int = 60,
        timeout_s: int = 120,
        num_predict: int = 400,
    ):
        self.ingestor = ingestor
        self.project_name = project_name
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self.top_k_claims = top_k_claims
        self.top_k_episodes = top_k_episodes
        self.recall_min_score = recall_min_score
        self.conv_max_turns = conv_max_turns
        self.conv_lookback_ms = conv_lookback_minutes * 60_000
        self.timeout_s = timeout_s
        self.num_predict = num_predict

    def answer(
        self,
        question: str,
        *,
        conversation_id: Optional[str] = None,
        exclude_episode_id: Optional[str] = None,
    ) -> str:
        """Compose a reply for ``question``. Synchronous; the bot
        wraps this in ``asyncio.to_thread``."""
        question = (question or "").strip()
        if not question:
            return "(I didn't see a question in your mention.)"

        try:
            q_emb = self.ingestor.embedder.embed(question)
        except Exception:
            log.exception("answer: embed failed")
            return ("I hit an error embedding your question — check the "
                    "bot logs. (Is Ollama up?)")

        facts: list[dict] = []
        excerpts: list[dict] = []
        conv_turns: list[dict] = []
        try:
            with self.ingestor.session() as s:
                claim_hits = s.vec_query(
                    "claim_subject_emb", q_emb,
                    k=self.top_k_claims,
                    min_score=self.recall_min_score,
                )
                if claim_hits:
                    vids = [vid for vid, _ in claim_hits]
                    scores = {vid: sc for vid, sc in claim_hits}
                    rows = s.run(FETCH_CLAIMS_BY_VIDS, vids=vids).data()
                    for r in rows:
                        r["score"] = scores.get(r.get("vid"), 0.0)
                    facts = sorted(
                        rows, key=lambda r: r["score"], reverse=True,
                    )
                ep_hits = s.vec_query(
                    "episode_text_emb", q_emb,
                    k=self.top_k_episodes,
                    min_score=self.recall_min_score,
                )
                if ep_hits:
                    vids = [vid for vid, _ in ep_hits]
                    scores = {vid: sc for vid, sc in ep_hits}
                    rows = s.run(FETCH_EPISODES_BY_VIDS, vids=vids).data()
                    for r in rows:
                        r["score"] = scores.get(r.get("vid"), 0.0)
                    excerpts = sorted(
                        rows, key=lambda r: r["score"], reverse=True,
                    )
                if exclude_episode_id:
                    excerpts = [e for e in excerpts
                                if e.get("episode_id") != exclude_episode_id]
                if conversation_id:
                    cutoff_ms = (int(time.time() * 1000)
                                 - self.conv_lookback_ms)
                    conv_turns = s.run(
                        CONVERSATION_TURNS,
                        conv_id=conversation_id,
                        cutoff=cutoff_ms,
                        k=self.conv_max_turns,
                    ).data()
        except Exception:
            log.exception("answer: graph recall failed")
            return ("I hit an error reading the graph — check the bot "
                    "logs.")

        prompt = ANSWER_PROMPT.format(
            project_name=self.project_name,
            question=question,
            facts=_format_facts(facts) or "  (none)",
            excerpts=_format_excerpts(excerpts) or "  (none)",
            conversation=_format_conversation(conv_turns) or "  (none)",
        )

        try:
            r = requests.post(
                f"{self.endpoint}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.2,
                        "num_predict": self.num_predict,
                    },
                },
                timeout=self.timeout_s,
            )
            r.raise_for_status()
        except Exception:
            log.exception("answer: Ollama call failed")
            return ("I hit an error calling the local model — check "
                    "the bot logs.")
        reply = (r.json().get("response") or "").strip()
        if not reply:
            return ("(The model returned an empty reply. This usually "
                    "means the prompt overflowed num_predict.)")

        # Always note when the graph had nothing relevant — keeps the
        # bot honest and tells the user "ingest more" rather than
        # accepting hallucinated answers as truth.
        if not facts and not excerpts:
            reply = (
                f"{reply}\n\n_Note: nothing matched in the project's "
                f"knowledge graph. The bot only knows what's been "
                f"ingested. Ingest the {self.project_name} repo (see "
                f"`product/discord_demo/ingest_sparkeye_repo.py`) to "
                f"give me more to work with._"
            )
        return reply[:1900]  # Discord message hard limit is 2000 chars


# ────────────────────────────────────────────────────────────────────
#  Formatters
# ────────────────────────────────────────────────────────────────────

import json as _json


def _meta(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            return _json.loads(raw)
        except Exception:
            return {}
    return {}


def _short_source(source: str, meta: dict) -> str:
    """Compact, human-readable origin tag for citation lines."""
    if not source:
        return "(unknown)"
    speaker = meta.get("speaker_display") or meta.get("speaker")
    repo_path = meta.get("repo_path")
    if repo_path:
        return f"repo:{repo_path}"
    if speaker:
        return f"{speaker} on {source}"
    return source


def _format_facts(rows: Iterable[dict]) -> str:
    lines: list[str] = []
    for r in rows:
        subj = (r.get("subject") or "").strip()
        pred = (r.get("predicate") or "").strip() or "(unknown)"
        obj = (r.get("object") or "").strip() or "(no value)"
        polarity = r.get("polarity") or "positive"
        prefix = "NOT " if polarity == "negative" else ""
        meta = _meta(r.get("metadata"))
        cite = _short_source(r.get("source") or "", meta)
        lines.append(f"  - {subj} {pred} {prefix}{obj} (from {cite})")
    return "\n".join(lines)


def _format_excerpts(rows: Iterable[dict]) -> str:
    lines: list[str] = []
    for r in rows:
        text = (r.get("text") or "").strip()
        if not text:
            continue
        # Trim hard. We're feeding many excerpts to a small LLM;
        # whole pages of text drown the signal.
        text = re.sub(r"\s+", " ", text)[:300]
        meta = _meta(r.get("metadata"))
        cite = _short_source(r.get("source") or "", meta)
        lines.append(f"  - {text} (from {cite})")
    return "\n".join(lines)


def _format_conversation(rows: Iterable[dict]) -> str:
    lines: list[str] = []
    for r in rows:
        text = (r.get("text") or "").strip()
        if not text:
            continue
        meta = _meta(r.get("metadata"))
        speaker = (meta.get("speaker_display")
                   or meta.get("speaker")
                   or "unknown")
        text = re.sub(r"\s+", " ", text)[:200]
        lines.append(f"  - {speaker}: {text}")
    return "\n".join(lines)


# ────────────────────────────────────────────────────────────────────
#  Mention helper
# ────────────────────────────────────────────────────────────────────

_MENTION_RE = re.compile(r"<@!?(\d+)>")


def strip_mention(text: str, bot_user_id: int) -> str:
    """Remove the bot's @-mention token from the message text. Leaves
    other users' mentions intact (they're often relevant context)."""
    pattern = re.compile(rf"<@!?{bot_user_id}>")
    return pattern.sub("", text or "").strip(" ,.;:!?\n\t")
