"""
Driftgraph Discord bot — MVP demo.

Listens to all messages in allow-listed Discord guild(s)/channel(s),
ingests each message as an Episode in the Driftgraph, and posts an
alert embed when the claim-level conflict path fires a SUPERSEDES
edge against a prior live claim.

Borrows the bot-account pattern from OpenClaw (~/.openclaw/openclaw.json)
but runs as a standalone Python process — does not touch OpenClaw's
runtime. Reuse OpenClaw's Caspar token via the .env file.

Architecture choice: episode-level structured judge is OFF (its prompts
are kernel-revert-shaped and refuse meeting/chat content). Detection
runs through the claim-level path:

  message → ClaimExtractor → entity-resolution + predicate-canon →
  same-subject + same-predicate prior search (with relaxed cosine
  fallback for short subjects) → conflict_judge → SUPERSEDES edge.

Then we Cypher-query for any new SUPERSEDES from this episode's claims
and format each into an embed.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Optional

import discord
from dotenv import load_dotenv

# Make the v0.3 modules importable.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sdr-benchmark"))

from experiments.v03.embed import Embedder                       # noqa
from experiments.v03.extract import ClaimExtractor               # noqa
from experiments.v03.conflict import StructuralPlusOllama        # noqa
from experiments.v03.ingest import Ingestor                      # noqa
from experiments.v03.schema import (                             # noqa
    DEFAULT_AUTH, DEFAULT_URI, connect, drop_all, init_schema,
)


# ────────────────────────────────────────────────────────────────────
#  Config
# ────────────────────────────────────────────────────────────────────

load_dotenv(Path(__file__).parent / ".env")

DISCORD_TOKEN = os.environ.get("DISCORD_TOKEN") or ""
GUILD_IDS = {int(g) for g in os.environ.get("DISCORD_GUILD_IDS", "").split(",")
             if g.strip().isdigit()}
CHANNEL_IDS = {int(c) for c in os.environ.get("DISCORD_CHANNEL_IDS", "").split(",")
               if c.strip().isdigit()}
NEO4J_URI = os.environ.get("NEO4J_URI", DEFAULT_URI)
NEO4J_USER = os.environ.get("NEO4J_USER", DEFAULT_AUTH[0])
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", DEFAULT_AUTH[1])
EXTRACT_MODEL = os.environ.get("EXTRACT_MODEL", "llama3.1:8b")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "mxbai-embed-large")
RESET_GRAPH = os.environ.get("RESET_GRAPH_ON_START", "0") == "1"

# When 1 (default), request the privileged Message Content intent so
# the bot sees every message in allow-listed channels. Set to 0 to
# fall back to slash-command-only mode (`/log <text>`), which works
# without privileged intents but loses the ambient-detection UX.
USE_MESSAGE_CONTENT = os.environ.get("DISCORD_USE_MESSAGE_CONTENT", "1") == "1"


# ────────────────────────────────────────────────────────────────────
#  Logging
# ────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
log = logging.getLogger("driftgraph")
# discord.py is chatty at INFO; keep its noise at WARNING.
logging.getLogger("discord").setLevel(logging.WARNING)


# ────────────────────────────────────────────────────────────────────
#  Bot
# ────────────────────────────────────────────────────────────────────

# ────────────────────────────────────────────────────────────────────
#  Pre-ingest message filter
# ────────────────────────────────────────────────────────────────────

# Cheap rule-based filter that skips chat-banter / non-requirement
# messages BEFORE the Driftgraph ingest. The LLM extractor would
# return 0 claims on most of these anyway; filtering here saves the
# 2-5s compute and keeps the Episode log focused on the substantive
# turns. For tighter precision (e.g. only ingest declarative claims
# about decisions), wire an LLM "is-this-a-claim" gate as a layer-2
# step on top of this.

_BANTER_LINE = re.compile(
    r"^\s*("
    r"yo|hey|hi|hello|sup|gm|gn|"
    r"brb|back|afk|omw|"
    r"ok+|kk+|k|sure|right|true|false|"
    r"yeah|yep|nope|no|yes|y|n|"
    r"lol|lmao|haha+|hehe+|"
    r"thx|thanks|ty|np|nw|"
    r"cool|nice|sweet|bet|"
    r"bye|cya|gn|ttyl|"
    r"got\s*it|on\s+my\s+way|"
    r"test|testing"
    r")\s*[\.!\?]*\s*$",
    re.IGNORECASE,
)

# A leading "@username" with maybe a short comment after.
_DISCORD_MENTION = re.compile(r"<[@#&]!?\d+>")


def should_ingest(text: str, *, min_chars: int = 12) -> tuple[bool, str]:
    """Decide whether a chat message is worth ingesting. Returns
    ``(True, "")`` if the message looks substantive enough to extract
    claims from, else ``(False, reason)`` where reason is a short tag
    we log for diagnosis."""
    t = (text or "").strip()
    if not t:
        return False, "empty"
    # Strip Discord mentions for length counting; a bare @mention
    # with nothing else is conversation-routing, not a claim.
    bare = _DISCORD_MENTION.sub("", t).strip()
    if not bare:
        return False, "mention-only"
    if len(bare) < min_chars:
        return False, f"short<{min_chars}"
    # Mostly-non-alphanumeric (emoji spam, punctuation, ASCII art).
    alnum = sum(c.isalnum() for c in bare)
    if alnum / max(len(bare), 1) < 0.30:
        return False, "low-alnum"
    # Banter: single-token greetings / acknowledgements / fillers.
    first_line = bare.splitlines()[0].strip()
    if _BANTER_LINE.match(first_line) and len(bare) < 30:
        return False, "banter"
    return True, ""


# ────────────────────────────────────────────────────────────────────
#  Topic-window relevance gate (Layer 2)
# ────────────────────────────────────────────────────────────────────
#
# Maintains a per-channel sliding window of recent message
# embeddings that PASSED the regex filter. New messages are
# compared (cosine) to the running centroid; below a threshold the
# message is treated as off-topic chat (e.g. "gettnig coffe one se"
# in a requirements channel). Cold start is permissive — until the
# window has at least MIN_CTX_MESSAGES, every message is admitted
# so the topic can build up.

import math
import time
from collections import deque

TOPIC_WINDOW_SIZE = 10        # messages
TOPIC_WINDOW_AGE_S = 30 * 60  # drop entries older than 30 minutes
TOPIC_RELEVANCE_TAU = 0.55    # mxbai-embed-large; empirical
TOPIC_MIN_CTX_MESSAGES = 3    # below this, admit by default


class TopicWindow:
    """Per-channel sliding window of recent embeddings + centroid."""

    def __init__(self):
        # channel_id -> deque[(ts_seconds, embedding)]
        self._buckets: dict[int, deque[tuple[float, list[float]]]] = {}

    def _get(self, channel_id: int) -> deque:
        b = self._buckets.get(channel_id)
        if b is None:
            b = deque(maxlen=TOPIC_WINDOW_SIZE)
            self._buckets[channel_id] = b
        return b

    def _prune(self, channel_id: int) -> None:
        now = time.time()
        b = self._get(channel_id)
        while b and (now - b[0][0]) > TOPIC_WINDOW_AGE_S:
            b.popleft()

    @staticmethod
    def _cos(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(x * x for x in b))
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)

    def relevance(self, channel_id: int, emb: list[float]) -> tuple[float, int]:
        """Return (cosine-to-centroid, window_size). Score is 1.0
        when window is empty (cold start admit-all)."""
        self._prune(channel_id)
        b = self._get(channel_id)
        if len(b) < TOPIC_MIN_CTX_MESSAGES:
            return 1.0, len(b)
        # Centroid = element-wise mean of stored embeddings.
        n = len(b)
        dim = len(b[0][1])
        centroid = [0.0] * dim
        for _, e in b:
            for i, v in enumerate(e):
                centroid[i] += v
        centroid = [c / n for c in centroid]
        return self._cos(emb, centroid), n

    def admit(self, channel_id: int, emb: list[float]) -> None:
        self._get(channel_id).append((time.time(), emb))


class _SlashAuthor:
    """Tiny shim so ``_build_alert`` can render an embed from the
    slash-command path. ``_build_alert`` only reads
    ``msg.author.display_name``; we don't have a real Message there."""

    def __init__(self, user):
        self.author = user


class DriftgraphBot(discord.Client):
    def __init__(self, *, ingestor: Ingestor, drv):
        intents = discord.Intents.default()
        # Default intents include guilds + (non-privileged) message events,
        # which is enough for slash commands. Two privileged intents are
        # opt-in and require portal toggles:
        #   * Message Content Intent — required for ambient on_message
        #     to read msg.content. Toggled by USE_MESSAGE_CONTENT.
        #   * Server Members Intent — required for member-cache features
        #     we don't use. msg.author / interaction.user work without it.
        # Both default to OFF so the bot connects with just the public
        # intents in slash-only mode.
        if USE_MESSAGE_CONTENT:
            intents.message_content = True
        super().__init__(intents=intents)
        self.ingestor = ingestor
        self.drv = drv
        self.tree = discord.app_commands.CommandTree(self)
        self._register_commands()
        # Per-channel ordering: each channel gets its own asyncio.Lock
        # so messages from the same conversation ingest one-at-a-time
        # in arrival order. Different channels run in parallel.
        # Without this, on_message handlers for two messages that
        # arrive within ms could ingest concurrently and have their
        # claim-conflict order be non-deterministic.
        self._channel_locks: dict[int, asyncio.Lock] = {}
        # Per-channel conversation tracking. A "conversation" is a
        # sliding-window thread: same channel + < 30 min idle = same
        # conversation_id. New thread on a longer gap. Phase-0 grouping
        # for tiered conflict-search and contextual extraction.
        self._channel_conv: dict[int, dict] = {}  # ch_id -> {"id":..., "last_ts":...}
        # Recent text per conversation, oldest first, capped — feeds
        # the extractor as cross-utterance context.
        self._conv_recent: dict[str, deque[str]] = {}
        # In-memory dedupe cache for episode_ids we've already
        # ingested in this process. Cheap O(1) check before talking
        # to Neo4j. Bounded to last N message ids to avoid unbounded
        # growth in long-lived processes.
        self._seen_msgs: deque[str] = deque(maxlen=4096)
        self._seen_set: set[str] = set()
        self._topic_window = TopicWindow()

    def _register_commands(self) -> None:
        @self.tree.command(
            name="log",
            description=("Record a chat-style assertion as a Driftgraph "
                         "Episode. Replies if it conflicts with prior."),
        )
        async def log_cmd(
            interaction: discord.Interaction, message: str
        ) -> None:
            await self._handle_log(interaction, message)

    async def setup_hook(self) -> None:
        # Sync slash commands per allow-listed guild for fast registration
        # (global sync takes up to an hour to propagate). When GUILD_IDS
        # is empty we skip — the user can still type messages but slash
        # commands won't appear until they restart with a guild set.
        for gid in GUILD_IDS:
            guild_obj = discord.Object(id=gid)
            self.tree.copy_global_to(guild=guild_obj)
            try:
                await self.tree.sync(guild=guild_obj)
                log.info(f"slash commands synced to guild {gid}")
            except Exception:
                log.exception(f"slash command sync failed for guild {gid}")

    async def on_ready(self):
        try:
            await self.change_presence(
                status=discord.Status.online,
                activity=discord.Activity(
                    type=discord.ActivityType.watching,
                    name="for contradictions",
                ),
            )
        except Exception:
            log.exception("change_presence failed (continuing)")
        log.info(f"Logged in as {self.user} (id={self.user.id})  "
                 f"message_content_intent={'on' if USE_MESSAGE_CONTENT else 'off (slash-only mode)'}")
        # Per-guild diagnostic: which text channels can Caspar actually read?
        for guild in self.guilds:
            if GUILD_IDS and guild.id not in GUILD_IDS:
                continue
            me = guild.me
            log.info(f"  guild '{guild.name}' member-as-bot: id={me.id}, "
                     f"top_role={me.top_role.name}")
            visible = []
            invisible = []
            for ch in guild.text_channels:
                p = ch.permissions_for(me)
                if p.view_channel and p.read_message_history:
                    visible.append(ch.name)
                else:
                    invisible.append(
                        f"{ch.name}(view={p.view_channel} hist={p.read_message_history})"
                    )
            log.info(f"  visible text channels: {visible}")
            if invisible:
                log.info(f"  hidden text channels:  {invisible}")
        if GUILD_IDS:
            for gid in GUILD_IDS:
                guild = self.get_guild(gid)
                if guild:
                    log.info(f"  monitoring guild: {guild.name} ({gid})")
                else:
                    log.warning(f"  guild {gid} not visible — invite the bot?")
        else:
            log.warning("DISCORD_GUILD_IDS empty — bot will see ALL guilds it's in")
        if CHANNEL_IDS:
            log.info(f"  channel allowlist: {sorted(CHANNEL_IDS)}")
        else:
            log.info("  no channel allowlist — listening in all channels of allowed guilds")

    async def on_message(self, msg: discord.Message):
        # Trace every arrival so we can tell if events aren't reaching
        # the bot vs reaching with empty content (privileged-intent
        # delivery issue).
        log.info(
            f"on_message: guild={getattr(msg.guild, 'id', None)} "
            f"channel={getattr(msg.channel, 'id', None)} "
            f"author={msg.author} bot={msg.author.bot} "
            f"content_len={len(msg.content or '')}"
        )
        # Skip own messages to prevent feedback loops.
        if msg.author.id == self.user.id:
            return
        # Skip other bots (configurable later).
        if msg.author.bot:
            return
        # Guild + channel allow-list.
        if GUILD_IDS and (not msg.guild or msg.guild.id not in GUILD_IDS):
            return
        if CHANNEL_IDS and msg.channel.id not in CHANNEL_IDS:
            return
        text = (msg.content or "").strip()
        if not text:
            return  # attachments-only / system messages

        episode_id = f"discord_{msg.id}"

        # Idempotency: short-circuit if we've already processed this
        # message id in this process. Cheap O(1).
        if episode_id in self._seen_set:
            log.info(f"  skipped (dup-in-process): {episode_id}")
            return

        ok, reason = should_ingest(text)
        if not ok:
            log.info(f"  skipped (filter={reason}): {text[:60]!r}")
            return

        # Per-channel serialization: process messages in arrival
        # order from the same channel. Different channels run in
        # parallel (separate locks). The filter+dedupe checks above
        # are cheap and don't need the lock; the slow LLM-driven
        # ingest path inside is what we serialize.
        ch_id = msg.channel.id
        lock = self._channel_locks.setdefault(ch_id, asyncio.Lock())
        async with lock:
            await self._process_message(msg, text, episode_id)

    async def _process_message(
        self, msg: discord.Message, text: str, episode_id: str
    ) -> None:
        """Serialized per-channel work: dedupe (against Neo4j),
        topic-window relevance gate (cheap embedding-only check),
        ingest, alert."""
        # Re-check the dedupe set under the lock (someone else might
        # have processed this id while we were queued) and Neo4j
        # (process-restarts wipe the in-memory set).
        if episode_id in self._seen_set:
            log.info(f"  skipped (dup-in-process, race): {episode_id}")
            return
        with self.drv.session() as s:
            existed = s.run(
                "MATCH (e:Episode {episode_id:$eid}) RETURN e LIMIT 1",
                eid=episode_id).single()
            if existed:
                log.info(f"  skipped (dup-in-graph): {episode_id}")
                self._mark_seen(episode_id)
                return

        # Topic-window relevance gate: embed first (cheap), then
        # cosine to the channel's running centroid. If the message
        # is off-topic relative to the active conversation, skip.
        try:
            emb = await asyncio.to_thread(
                self.ingestor.embedder.embed, text)
        except Exception:
            log.exception(f"embed for relevance gate failed; admitting "
                          f"by default for {episode_id}")
            emb = None
        if emb is not None:
            score, n = self._topic_window.relevance(msg.channel.id, emb)
            if n >= TOPIC_MIN_CTX_MESSAGES and score < TOPIC_RELEVANCE_TAU:
                log.info(f"  skipped (off-topic, cos={score:.2f} "
                         f"win={n}): {text[:60]!r}")
                # Don't add off-topic msgs to the window — keeps the
                # centroid focused on the active discussion.
                self._mark_seen(episode_id)
                return
            else:
                self._topic_window.admit(msg.channel.id, emb)

        speaker = f"{msg.author.name}@discord"
        # Pass just the message body to extraction. Speaker is captured
        # in metadata; including it in the text pulls the speaker into
        # subject position ("Alice said X") and produces speaker-said
        # claims that pollute the conflict-detection topic search.
        episode_text = text
        observed_at = int(msg.created_at.timestamp() * 1000)
        metadata = {
            "guild_id": str(msg.guild.id) if msg.guild else None,
            "guild_name": msg.guild.name if msg.guild else None,
            "channel_id": str(msg.channel.id),
            "channel_name": getattr(msg.channel, "name", None),
            "message_id": str(msg.id),
            "speaker": speaker,
            "speaker_display": msg.author.display_name,
            "jump_url": msg.jump_url,
        }

        # Phase-0 conversation tracking: derive a conversation_id for
        # this channel + collect the recent conversation context to
        # pass into the extractor. The Ingestor uses both to keep
        # chat episodes' conflict-search scoped to the conversation
        # graph (Tier 1) -- they don't supersede authoritative facts
        # in the broader knowledge graph.
        conv_id = self._conversation_id_for(msg.channel.id, observed_at)
        prior_context = self._conversation_context(conv_id)

        # Run the synchronous ingest off the event loop.
        try:
            await asyncio.to_thread(
                self.ingestor.ingest_episode,
                text=episode_text,
                source="discord_chat",
                metadata=metadata,
                observed_at=observed_at,
                episode_id=episode_id,
                source_id=str(msg.id),
                kind="chat",
                conversation_id=conv_id,
                conversation_context=prior_context,
            )
        except Exception:
            log.exception(f"ingest failed for msg {msg.id}")
            return

        # Record this turn into the conversation context ring buffer
        # so subsequent messages see it as prior context.
        self._record_conversation_text(conv_id, episode_text)

        # Look up any SUPERSEDES this message's claims fired.
        try:
            alerts = await asyncio.to_thread(self._fetch_alerts, episode_id)
        except Exception:
            log.exception(f"alert query failed for ep {episode_id}")
            return

        for a in alerts:
            try:
                await msg.channel.send(embed=self._build_alert(a, msg))
            except Exception:
                log.exception(f"alert send failed for ep {episode_id}")

        # Mark this episode_id as seen exactly once after the full
        # pipeline succeeded. If anything above bailed early via
        # log+return, the message is NOT marked seen — a reconnect
        # scan or replay would pick it up.
        self._mark_seen(episode_id)

    def _mark_seen(self, episode_id: str) -> None:
        if episode_id in self._seen_set:
            return
        if len(self._seen_msgs) == self._seen_msgs.maxlen:
            old = self._seen_msgs.popleft()
            self._seen_set.discard(old)
        self._seen_msgs.append(episode_id)
        self._seen_set.add(episode_id)

    # ---- conversation grouping (Phase 0) ------------------------------

    CONV_IDLE_GAP_MS = 30 * 60 * 1000   # 30 min idle => new conversation
    CONV_CONTEXT_TURNS = 6              # how many prior turns to pass

    def _conversation_id_for(
        self, channel_id: int, observed_at_ms: int
    ) -> str:
        """Per-channel sliding-window conversation id. New id when the
        gap since the last message in this channel exceeds 30 min."""
        st = self._channel_conv.get(channel_id)
        if st is not None and (
            observed_at_ms - st["last_ts"] <= self.CONV_IDLE_GAP_MS
        ):
            st["last_ts"] = observed_at_ms
            return st["id"]
        new_id_ = f"conv_{channel_id}_{observed_at_ms}"
        self._channel_conv[channel_id] = {
            "id": new_id_, "last_ts": observed_at_ms,
        }
        return new_id_

    def _conversation_context(self, conv_id: str) -> list[str]:
        return list(self._conv_recent.get(conv_id, ()))

    def _record_conversation_text(self, conv_id: str, text: str) -> None:
        buf = self._conv_recent.get(conv_id)
        if buf is None:
            buf = deque(maxlen=self.CONV_CONTEXT_TURNS)
            self._conv_recent[conv_id] = buf
        buf.append(text)

    async def _handle_log(
        self, interaction: discord.Interaction, message: str
    ) -> None:
        """Slash-command path. Same Driftgraph pipeline as on_message,
        but invoked via /log when Message Content Intent is unavailable.
        Shows the bot 'thinking' while extract+conflict runs (~2-5s)."""
        text = (message or "").strip()
        if not text:
            await interaction.response.send_message(
                "(empty message; nothing to log)", ephemeral=True
            )
            return
        # Defer immediately so Discord doesn't time out the interaction
        # while llama+mxbai run.
        await interaction.response.defer(thinking=True)

        user = interaction.user
        speaker = f"{user.name}@discord"
        # Use the interaction id as a stable episode_id; interactions
        # don't have a permanent message_id until we send a followup.
        episode_id = f"discord_slash_{interaction.id}"
        observed_at = int(interaction.created_at.timestamp() * 1000)
        guild = interaction.guild
        channel = interaction.channel
        metadata = {
            "guild_id": str(guild.id) if guild else None,
            "guild_name": guild.name if guild else None,
            "channel_id": str(channel.id) if channel else None,
            "channel_name": getattr(channel, "name", None),
            "interaction_id": str(interaction.id),
            "speaker": speaker,
            "speaker_display": user.display_name,
            # Slash-command messages don't have a jump_url until we
            # post the followup; populated below if we send one.
            "jump_url": None,
            "source_form": "slash",
        }

        try:
            await asyncio.to_thread(
                self.ingestor.ingest_episode,
                text=text, source="discord_chat",
                metadata=metadata, observed_at=observed_at,
                episode_id=episode_id, source_id=episode_id,
            )
        except Exception:
            log.exception(f"slash-command ingest failed for {episode_id}")
            await interaction.followup.send(
                "Sorry — failed to ingest that. Check the bot logs.",
                ephemeral=True,
            )
            return

        try:
            alerts = await asyncio.to_thread(self._fetch_alerts, episode_id)
        except Exception:
            log.exception(f"alert query failed for {episode_id}")
            await interaction.followup.send(
                "Logged, but alert query failed.", ephemeral=True
            )
            return

        if not alerts:
            await interaction.followup.send(
                f"_Logged: {text}_  — no contradiction.",
                ephemeral=False,
            )
            return

        # Send the most informative alert. Use a synthetic msg-like
        # object with the fields _build_alert reads.
        a = alerts[0]
        embed = self._build_alert(a, _SlashAuthor(user))
        await interaction.followup.send(
            content=f"_Logged: {text}_",
            embed=embed,
        )
        # Fire any further alerts as additional followups (rare).
        for extra in alerts[1:]:
            await interaction.followup.send(
                embed=self._build_alert(extra, _SlashAuthor(user))
            )

    def _fetch_alerts(self, episode_id: str) -> list[dict]:
        """Return all SUPERSEDES that this episode's claims wrote into
        prior live claims that came from a different episode (skip
        self-supersession when an episode's own duplicate claims chain).
        Also walks the SUPERSEDES chain backwards from the prior to
        surface any earlier readings of this same fact."""
        with self.drv.session() as s:
            rows = s.run(
                """
                MATCH (ep:Episode {episode_id:$eid})-[:OBSERVED]->(new:Claim)
                       -[r:SUPERSEDES]->(old:Claim)
                MATCH (oldep:Episode)-[:OBSERVED]->(old)
                WHERE oldep.episode_id <> $eid
                OPTIONAL MATCH (old)-[:ABOUT {role:"subject"}]->(esub:Entity)
                OPTIONAL MATCH (old)-[:HAS_PREDICATE]->(p:Predicate)
                // Walk SUPERSEDES outgoing from the prior to gather
                // earlier readings of the same fact (max 5 hops).
                OPTIONAL MATCH (old)-[:SUPERSEDES*1..5]->(older:Claim)
                OPTIONAL MATCH (olderep:Episode)-[:OBSERVED]->(older)
                WITH new, old, oldep, esub, p, r,
                     collect(DISTINCT {
                       value: older.object_text,
                       observed_at: olderep.observed_at,
                       source: olderep.source,
                       metadata: olderep.metadata
                     }) AS earlier_raw
                RETURN
                  esub.canonical AS topic,
                  p.canonical AS predicate,
                  old.subject_text AS old_subject,
                  old.object_text AS old_object,
                  new.subject_text AS new_subject,
                  new.object_text AS new_object,
                  oldep.episode_id AS old_episode_id,
                  oldep.text AS old_text,
                  oldep.observed_at AS old_observed_at,
                  oldep.source AS old_source,
                  oldep.metadata AS old_metadata,
                  earlier_raw AS earlier_readings,
                  r.contradiction_p AS confidence,
                  r.rationale AS rationale
                """,
                eid=episode_id,
            ).data()
        return rows

    def _build_alert(self, a: dict, msg: discord.Message) -> discord.Embed:
        topic = a.get("topic") or "(unknown topic)"
        old_obj = (a.get("old_object") or "").strip() or "(no value)"
        new_obj = (a.get("new_object") or "").strip() or "(no value)"
        confidence = a.get("confidence") or 0
        # Try to extract the prior speaker from the old episode's metadata.
        old_meta_raw = a.get("old_metadata")
        old_meta: dict = {}
        if isinstance(old_meta_raw, dict):
            old_meta = old_meta_raw
        elif isinstance(old_meta_raw, str):
            try:
                old_meta = json.loads(old_meta_raw)
            except Exception:
                pass
        old_speaker = (old_meta.get("speaker_display")
                       or old_meta.get("speaker")
                       or a.get("old_source") or "unknown")
        old_jump = old_meta.get("jump_url")

        e = discord.Embed(
            title=f"⚠️ Possible contradiction — {topic}",
            description=(
                f"**{msg.author.display_name}** just said something that "
                f"conflicts with a prior statement in this graph."
            ),
            color=0xE69A00,
        )
        e.add_field(name="Now", value=f"_{new_obj}_", inline=False)
        prior = f"_{old_obj}_  — by **{old_speaker}**"
        if old_jump:
            prior += f"\n[jump to prior message]({old_jump})"
        e.add_field(name="Prior", value=prior, inline=False)

        # Earlier readings: walk the supersession chain from the prior
        # backwards. Show up to 4 lines, oldest first.
        earlier = self._format_earlier(a.get("earlier_readings") or [])
        if earlier:
            e.add_field(name="Earlier readings", value=earlier, inline=False)

        e.set_footer(
            text=f"confidence={confidence:.0%}  ·  pred={a.get('predicate') or '?'}"
        )
        return e

    def _format_earlier(self, earlier_raw: list[dict]) -> str:
        """Format a list of older claims (chain walked backwards from
        the prior) into a compact bullet list. Oldest first."""
        if not earlier_raw:
            return ""
        cleaned: list[dict] = []
        seen: set[tuple] = set()
        for r in earlier_raw:
            if not r.get("value"):
                continue
            ts = r.get("observed_at") or 0
            key = (ts, r.get("value"))
            if key in seen:
                continue
            seen.add(key)
            meta = r.get("metadata")
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except Exception:
                    meta = {}
            elif not isinstance(meta, dict):
                meta = {}
            speaker = (meta.get("speaker_display")
                       or meta.get("speaker")
                       or r.get("source") or "unknown")
            cleaned.append({"ts": ts, "value": r["value"],
                            "speaker": speaker,
                            "jump_url": meta.get("jump_url")})
        cleaned.sort(key=lambda x: x["ts"] or 0)
        cleaned = cleaned[:4]
        lines = []
        for c in cleaned:
            line = f"• _{c['value']}_  — by **{c['speaker']}**"
            if c.get("jump_url"):
                line += f"  ([jump]({c['jump_url']}))"
            lines.append(line)
        return "\n".join(lines)


# ────────────────────────────────────────────────────────────────────
#  Wiring + entry point
# ────────────────────────────────────────────────────────────────────

def build_ingestor(drv) -> Ingestor:
    embedder = Embedder(model=EMBED_MODEL) if EMBED_MODEL else Embedder()
    extractor = ClaimExtractor(model=EXTRACT_MODEL)
    judge = StructuralPlusOllama(model=EXTRACT_MODEL)
    return Ingestor(
        drv,
        embedder=embedder,
        extractor=extractor,
        conflict_judge=judge,
        # Episode-level gate disabled: the structured judge prompt is
        # kernel-revert-shaped and refuses meeting/chat content. Drift
        # for chat goes through the claim-level path.
        episode_judge=None,
    )


def main():
    if not DISCORD_TOKEN:
        sys.exit("DISCORD_TOKEN not set in environment / .env")
    drv = connect(uri=NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    if RESET_GRAPH:
        log.info("[reset] dropping all Driftgraph data + re-initializing schema")
        drop_all(drv)
    init_schema(drv)
    ingestor = build_ingestor(drv)
    bot = DriftgraphBot(ingestor=ingestor, drv=drv)
    try:
        bot.run(DISCORD_TOKEN, log_handler=None)  # we handle logging
    except discord.errors.PrivilegedIntentsRequired:
        log.error(
            "Discord login succeeded but a privileged intent the bot "
            "requested is not enabled in the developer portal. With "
            "DISCORD_USE_MESSAGE_CONTENT=1, the Message Content Intent "
            "must be on. Open https://discord.com/developers/"
            "applications/<your-app-id>/bot, scroll to 'Privileged "
            "Gateway Intents', toggle 'Message Content Intent' ON, "
            "click 'Save Changes' at the bottom, then re-run. As a "
            "fallback, set DISCORD_USE_MESSAGE_CONTENT=0 in .env to "
            "run in slash-command-only mode (no privileged intents)."
        )
        sys.exit(2)
    except discord.errors.LoginFailure as exc:
        log.error(
            f"Discord login failed: {exc}. Check that DISCORD_TOKEN in "
            f"product/discord_demo/.env is the bot's token (not a user "
            f"token, not a client secret) and that no other process is "
            f"already connected as this bot."
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
