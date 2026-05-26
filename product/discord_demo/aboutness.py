"""
Phase 5 — Layer 2: conversation aboutness summary.

Periodically (after a counter or idle threshold) summarize the
recent conversation arc, identify 1–3 topics, vector-search each
against the project's repo episodes, and post a 🧭 Context embed
linking the documented sources for the themes the conversation
has been touching.

Why this and not just Layer 1 (📚 relevance FYI):
  * Layer 1 is reactive per-message — it fires when ONE message
    crosses τ. Plenty of conversations talk around a topic without
    any single message scoring high enough on its own.
  * Layer 2 looks at the conversation tail as a whole, has the LLM
    extract themes, then matches each theme against the repo. It
    catches what Layer 1 misses by aggregating signal across turns.

Throttling:
  * At most ONE 🧭 per conversation_id (the bot's existing 30-min
    sliding window). After fire, the conv is marked done; the next
    🧭 for that channel waits for the next conversation_id rollover.
  * If the LLM extracts no clear topics ("NONE" output) or none of
    them have repo matches above the τ threshold, no embed posts.

Cost:
  * One llama call per fire (the topic-extraction prompt). Small —
    ~3–10 seconds. Bounded by hybrid trigger so we don't burn LLM
    on every message.
  * One vector query per topic against `episode_text_vec` filtered
    to repo episodes. Cheap.

This module is intentionally independent of the bot's runtime
state — the bot passes in the conversation tail + project info,
this module returns either a Discord embed or None. Keeps testing
straightforward.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Optional

import requests


log = logging.getLogger("driftgraph.aboutness")


# ────────────────────────────────────────────────────────────────────
#  LLM topic extraction
# ────────────────────────────────────────────────────────────────────


TOPIC_PROMPT = """The conversation below is recent chat from a Discord channel discussing a software project. Identify up to 3 specific topics, themes, or decisions being discussed.

Each topic should be a short noun phrase (3–10 words) that captures what's being weighed, designed, debated, or decided. Avoid generic topics like "the project" or "discussion" — be specific (e.g. "chest-mount hardware choice", "Gemini Live vs. Vertex AI", "POC v1 scope boundaries").

Rules:
- One topic per line. NO bullet points, numbering, or section headers.
- Maximum 3 topics.
- If the conversation is just chitchat / banter / greetings with no real themes, output exactly the word: NONE

CONVERSATION (oldest first):
{turns}

TOPICS:"""


def extract_topics(
    turns: list[str],
    *,
    model: str = "llama3.1:8b",
    endpoint: str = "http://localhost:11434",
    timeout_s: int = 60,
    max_topics: int = 3,
) -> list[str]:
    """Call Ollama to extract topic phrases from a conversation tail.
    Returns [] when the model says NONE or extraction fails — the
    bot uses that to mean "don't fire 🧭"."""
    if not turns:
        return []
    formatted = "\n".join(
        f"- {t.strip()[:280]}" for t in turns if t.strip()
    )
    if not formatted:
        return []
    try:
        r = requests.post(
            f"{endpoint.rstrip('/')}/api/generate",
            json={
                "model": model,
                "prompt": TOPIC_PROMPT.format(turns=formatted),
                "stream": False,
                "options": {"temperature": 0.2, "num_predict": 200},
            },
            timeout=timeout_s,
        )
        r.raise_for_status()
        text = (r.json().get("response") or "").strip()
    except Exception:
        log.exception("aboutness: extract_topics LLM call failed")
        return []
    if text.upper().strip() == "NONE" or not text:
        return []
    # Take first non-empty lines, strip leading bullet markers
    # defensively (the prompt forbids them but local models slip).
    out: list[str] = []
    for ln in text.splitlines():
        ln = ln.strip().lstrip("-•*").strip()
        # Strip a leading "1. " / "1) " numbering if the model added one.
        ln = re.sub(r"^\d+[.)]\s*", "", ln).strip()
        if not ln:
            continue
        if ln.upper() == "NONE":
            continue
        out.append(ln)
        if len(out) >= max_topics:
            break
    return out


# ────────────────────────────────────────────────────────────────────
#  Per-topic repo recall
# ────────────────────────────────────────────────────────────────────


# AGE port: vector recall via sess.vec_query() against the
# episode_text_emb side table. We over-fetch (k_fetch > 1) so we
# can filter to source-prefix episodes Python-side.
FETCH_REPO_EPISODE_BY_VID = """
MATCH (ep:Episode) WHERE id(ep) = $vid
  AND ep.source STARTS WITH $source_prefix
RETURN ep.episode_id AS episode_id,
       ep.text       AS text,
       ep.source     AS source,
       ep.metadata   AS metadata
LIMIT 1
"""


def find_repo_matches(
    ingestor,
    topics: list[str],
    *,
    source_prefix: str,
    tau: float,
) -> dict[str, dict]:
    """For each topic, embed it and vector-search the project's
    repo episodes. Returns {topic: top_match_or_omitted}. Topics
    with no above-τ match are simply absent from the dict."""
    if not topics:
        return {}
    out: dict[str, dict] = {}
    # We over-fetch from pgvector and filter to source-prefix-matching
    # episodes in Python; the prefix filter can't go in vec_query.
    K_FETCH = 10
    with ingestor.session() as s:
        for topic in topics:
            try:
                emb = ingestor.embedder.embed(topic)
            except Exception:
                log.exception(f"aboutness: embed failed for {topic!r}")
                continue
            try:
                hits = s.vec_query(
                    "episode_text_emb", emb,
                    k=K_FETCH, min_score=tau,
                )
            except Exception:
                log.exception(
                    f"aboutness: recall failed for {topic!r}"
                )
                continue
            for vid, score in hits:
                try:
                    row = s.run(
                        FETCH_REPO_EPISODE_BY_VID,
                        vid=vid, source_prefix=source_prefix,
                    ).single()
                except Exception:
                    log.exception(
                        f"aboutness: episode fetch failed for "
                        f"{topic!r} vid={vid}"
                    )
                    continue
                if row:
                    rec = dict(row)
                    rec["score"] = score
                    out[topic] = rec
                    break
    return out


# ────────────────────────────────────────────────────────────────────
#  Embed builder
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


def build_aboutness_embed(
    project_name: str,
    matches: dict[str, dict],
    *,
    n_turns: int,
    trigger_reason: str,
):
    """Build the 🧭 Context embed. Returns None when there are no
    matches (the bot uses that to mean "don't post anything")."""
    if not matches:
        return None
    import discord  # local import keeps this module headless-testable

    e = discord.Embed(
        title="🧭 Context — this conversation has touched documented topics",
        description=(
            f"Layer 2 summary of the recent conversation. Each topic "
            f"links to the part of the project's source of truth that "
            f"covers it."
        ),
        color=0x7B61FF,  # violet — distinct from orange/blue/red
    )
    for topic, match in matches.items():
        meta = _meta(match.get("metadata"))
        repo_path = meta.get("repo_path") or "(unknown file)"
        slug = (meta.get("parent_section_slug")
                or meta.get("section_slug") or "")
        url = meta.get("url") or ""
        link = f"[{repo_path}]({url})" if url else f"`{repo_path}`"
        score = match.get("score") or 0.0
        value = link + (f" §{slug}" if slug else "")
        value += f"  ·  match {score:.0%}"
        e.add_field(name=f"📌 {topic}", value=value, inline=False)
    e.set_footer(
        text=(f"project={project_name}  ·  Layer 2 aboutness  ·  "
              f"trigger: {trigger_reason}  ·  {n_turns} turns")
    )
    return e
