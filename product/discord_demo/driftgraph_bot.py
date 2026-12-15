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
    connect, drop_all, init_schema,
)

# Local module — must come after sys.path insert is irrelevant since
# this file lives next to projects.py.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from projects import ProjectRegistry, DEFAULT_PROJECTS_YAML, ProjectConfig  # noqa
from answer import AnswerEngine, strip_mention                              # noqa
from relevance import RelevanceFinder, build_fyi_embed                      # noqa
import aboutness as aboutness_mod                                           # noqa
import chains as chains_mod                                                 # noqa
import quality as quality_mod                                               # noqa
import gap_detector as gap_mod                                              # noqa
import wizard as wizard_mod                                                 # noqa
import warrants_endpoint as warrants_mod                                    # noqa
import webhook_dispatcher as webhook_mod                                    # noqa
import ingest_sparkeye_repo as repo_ingest                                  # noqa
import decide as decide_mod                                                 # noqa


# ────────────────────────────────────────────────────────────────────
#  Config
# ────────────────────────────────────────────────────────────────────

load_dotenv(Path(__file__).parent / ".env")

DISCORD_TOKEN = os.environ.get("DISCORD_TOKEN") or ""
# Driftgraph substrate is now Postgres + AGE; set via env. Legacy
# NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD are silently ignored if
# present (no longer used to derive a DSN).
DRIFTGRAPH_DB_URL = os.environ.get("DRIFTGRAPH_DB_URL")
EXTRACT_MODEL = os.environ.get("EXTRACT_MODEL", "llama3.1:8b")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
# OLLAMA_URL lets the bot run on a host that doesn't have Ollama
# (e.g. the Windows host) by pointing at a remote daemon or SSH tunnel
# (e.g. http://localhost:11435 for `ssh -L 11435:localhost:11434
# <linux-host>`). Threaded through every Ollama-talking constructor below.
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
RESET_GRAPH = os.environ.get("RESET_GRAPH_ON_START", "0") == "1"
PROJECTS_YAML = Path(os.environ.get("PROJECTS_YAML", str(DEFAULT_PROJECTS_YAML)))

# Layer 1 (proactive relevance) knobs. See `docs/roadmap.md` Phase 4.
RELEVANCE_ENABLED = os.environ.get("RELEVANCE_ENABLED", "1") == "1"
RELEVANCE_TAU = float(os.environ.get("RELEVANCE_TAU", "0.65"))
RELEVANCE_COOLDOWN_MIN = int(os.environ.get("RELEVANCE_COOLDOWN_MIN", "30"))

# Layer 2 (conversation aboutness) knobs. See `docs/roadmap.md` Phase 5
# and `docs/milestones.md` Phase 5 milestones for the trigger model.
LAYER2_ENABLED = os.environ.get("LAYER2_ENABLED", "1") == "1"
LAYER2_TRIGGER_MSGS = int(os.environ.get("LAYER2_TRIGGER_MSGS", "8"))
LAYER2_TRIGGER_IDLE_S = int(os.environ.get("LAYER2_TRIGGER_IDLE_S", "180"))
LAYER2_TAU = float(os.environ.get("LAYER2_TAU", "0.55"))
LAYER2_LOOP_INTERVAL_S = int(os.environ.get("LAYER2_LOOP_INTERVAL_S", "30"))

# Phase 11 — gap detection knobs.
GAP_DETECTOR_ENABLED = os.environ.get("GAP_DETECTOR_ENABLED", "1") == "1"
GAP_SCAN_INTERVAL_MIN = int(os.environ.get("GAP_SCAN_INTERVAL_MIN", "60"))
GAP_SUPPRESS_HOURS = int(os.environ.get("GAP_SUPPRESS_HOURS", "24"))
GAP_PER_DETECTOR_LIMIT = int(os.environ.get("GAP_PER_DETECTOR_LIMIT", "20"))

# Phase 13 — Loom warrants HTTP endpoint.
LOOM_WEBHOOK_SECRET = os.environ.get("LOOM_WEBHOOK_SECRET", "")
WARRANTS_PORT = int(os.environ.get("WARRANTS_PORT", "8080"))
WARRANTS_BIND = os.environ.get("WARRANTS_BIND", "127.0.0.1")

# Legacy single-project allowlists. Kept only to log a warning if set,
# since the new flow routes through projects.yaml. The bot ignores
# these vars at runtime — fix .env if you see the warning.
LEGACY_GUILDS = os.environ.get("DISCORD_GUILD_IDS", "").strip()
LEGACY_CHANNELS = os.environ.get("DISCORD_CHANNEL_IDS", "").strip()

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
# Neo4j 5.26 emits a NotificationCategory.UNRECOGNIZED warning for every
# MATCH against a label/relationship/property that doesn't exist yet —
# which is constant during normal early-graph operation (e.g. an
# inspector run before any SUPERSEDES has been written). It produces
# multi-page log entries per query. Suppress to ERROR; real connection
# / auth errors still surface.
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
logging.getLogger("neo4j").setLevel(logging.WARNING)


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
    def __init__(
        self,
        *,
        ingestors: dict[str, Ingestor],
        answer_engines: dict[str, AnswerEngine],
        relevance_finders: dict[str, RelevanceFinder],
        registry: ProjectRegistry,
        drv,
    ):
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
        # One Ingestor per routed project, each pinned to its own
        # Neo4j database. Lookup is by project name resolved from the
        # registry's (guild, channel) match. The driver is shared across
        # projects (one TLS handshake) but each Ingestor opens sessions
        # against its own database. AnswerEngines mirror the Ingestor
        # map 1:1 — each project has its own retrieval scope.
        self.ingestors = ingestors
        self.answer_engines = answer_engines
        # RelevanceFinders mirror the Ingestor map. Empty dict means
        # the relevance layer is globally disabled.
        self.relevance_finders = relevance_finders
        self.registry = registry
        self.drv = drv  # kept for cleanup hooks; routing uses ingestor.session()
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
        # One asyncio.Lock per project, taken by /sync to prevent
        # two simultaneous re-ingestions of the same repo.
        self._sync_locks: dict[str, asyncio.Lock] = {}
        # Per-project lock for /decide so concurrent calls can't both
        # claim the same ADR number (the gh-api flow would otherwise
        # race between "list existing" and "create branch").
        self._decide_locks: dict[str, asyncio.Lock] = {}
        # Phase 5 / Layer 2 — per-conversation summary state. Keyed
        # on conversation_id; the bot's existing 30-min sliding-window
        # rollover means each "conversation" gets at most one 🧭.
        # Shape: {conv_id: {counter, last_admitted_ts, summarized,
        #                   channel_id, project_name, fire_lock}}
        self._conv_summary_state: dict[str, dict] = {}
        # Background loop task that scans for idle-trigger conversations.
        # Started in setup_hook once the event loop is available.
        self._aboutness_loop_task: Optional[asyncio.Task] = None
        # Phase 11 — per-project dedup of gap findings already
        # surfaced. Shape: {project_name: {finding_key: surfaced_ts_seconds}}.
        # The background scan only emits a 🛠 embed for findings whose
        # key isn't in the cache OR has aged past GAP_SUPPRESS_HOURS.
        self._gap_surfaced: dict[str, dict[str, float]] = {}
        self._gap_loop_task: Optional[asyncio.Task] = None
        # Phase 12 — per-thread `/spec` wizard state. Indexed by
        # thread_id; each entry is a wizard_mod.WizardState.
        self._wizards: dict[int, "wizard_mod.WizardState"] = {}
        # Phase 13.5b — per-project outbound webhook dispatchers
        # for firing drift / claim events to Loom. Populated in
        # setup_hook from each routed project's loom_drift_webhook
        # config; empty when no projects opted in.
        self._webhook_registry = webhook_mod.WebhookRegistry()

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

        @self.tree.command(
            name="sync",
            description=("Pull this project's GitHub repo and ingest "
                         "any new/changed sections into the graph."),
        )
        async def sync_cmd(interaction: discord.Interaction) -> None:
            await self._handle_sync(interaction)

        @self.tree.command(
            name="quality",
            description=("Score the project graph's quality across "
                         "5 dimensions; surface anchors and cleanup "
                         "candidates."),
        )
        async def quality_cmd(
            interaction: discord.Interaction,
        ) -> None:
            await self._handle_quality(interaction)

        @self.tree.command(
            name="gaps",
            description=("Scan the project graph for gaps "
                         "(un-grounded ADRs, orphans, etc.)."),
        )
        async def gaps_cmd(
            interaction: discord.Interaction,
        ) -> None:
            await self._handle_gaps(interaction)

        @self.tree.command(
            name="warrants",
            description=("Quality of validator-admitted warrants "
                         "(Phase 13 — Loom-validated claims)."),
        )
        async def warrants_cmd(
            interaction: discord.Interaction,
        ) -> None:
            await self._handle_warrants(interaction)

        @self.tree.command(
            name="why",
            description=("Show the chain-of-thought (SUPERSEDES + "
                         "BECAUSE_OF) for the current live belief on "
                         "a topic."),
        )
        @discord.app_commands.describe(
            topic=("Topic phrase, e.g. 'safety watchdog' or "
                   "'chest mount hardware'."),
        )
        async def why_cmd(
            interaction: discord.Interaction, topic: str,
        ) -> None:
            await self._handle_why(interaction, topic)

        @self.tree.command(
            name="rationale-search",
            description=("Search edge rationale text across the "
                         "project graph (Phase 14)."),
        )
        @discord.app_commands.describe(
            query=("Free-text query, e.g. 'false-positive risk'."),
        )
        async def rationale_search_cmd(
            interaction: discord.Interaction, query: str,
        ) -> None:
            await self._handle_rationale_search(interaction, query)

        @self.tree.command(
            name="depends-on",
            description=("Show every claim/decision built on a given "
                         "ADR (forward BECAUSE_OF walk)."),
        )
        @discord.app_commands.describe(
            adr=("ADR number, e.g. 5 for ADR 0005."),
        )
        async def depends_on_cmd(
            interaction: discord.Interaction, adr: int,
        ) -> None:
            await self._handle_depends_on(interaction, adr)

        @self.tree.command(
            name="spec",
            description=("Open a guided wizard in a thread to "
                         "capture a new ADR."),
        )
        @discord.app_commands.describe(
            title=("Short decision title (becomes the ADR H1)."),
        )
        async def spec_cmd(
            interaction: discord.Interaction, title: str,
        ) -> None:
            await self._handle_spec(interaction, title)

        @self.tree.command(
            name="decide",
            description=("Promote a chat decision into an ADR PR "
                         "against the project's GitHub repo."),
        )
        @discord.app_commands.describe(
            title=("Short decision title (becomes the ADR H1, e.g. "
                   "'Chest-mount hardware: Pixel 8 wide-lens')."),
            rationale=("Why this decision. Required — empty rationale "
                       "is rejected."),
            supersede=("ADR number this decision supersedes, e.g. 5. "
                       "Required when Driftgraph detects a conflict "
                       "with a prior live claim. Default 0 = no "
                       "supersession (and command will be blocked "
                       "if a conflict is detected)."),
        )
        async def decide_cmd(
            interaction: discord.Interaction,
            title: str,
            rationale: str,
            supersede: int = 0,
        ) -> None:
            await self._handle_decide(
                interaction, title, rationale, supersede,
            )

    async def setup_hook(self) -> None:
        # Sync slash commands per routed guild for fast registration
        # (global sync takes up to an hour to propagate). The union of
        # guilds across all projects is what we sync to.
        all_guilds: set[int] = set()
        for cfg in self.registry.routed():
            all_guilds.update(cfg.guilds)
        if not all_guilds:
            log.warning("projects.yaml has no routed guilds — slash "
                        "commands will not register. Bot will still "
                        "connect; populate projects.yaml and restart.")
        for gid in all_guilds:
            guild_obj = discord.Object(id=gid)
            self.tree.copy_global_to(guild=guild_obj)
            try:
                await self.tree.sync(guild=guild_obj)
                log.info(f"slash commands synced to guild {gid}")
            except Exception:
                log.exception(f"slash command sync failed for guild {gid}")
        # Start the Layer 2 aboutness loop now that the event loop is
        # alive. The loop is a no-op when LAYER2_ENABLED is off.
        if LAYER2_ENABLED:
            self._aboutness_loop_task = self.loop.create_task(
                self._aboutness_loop()
            )
            log.info(f"Layer 2 aboutness loop started "
                     f"(every-N={LAYER2_TRIGGER_MSGS} msgs OR "
                     f"idle≥{LAYER2_TRIGGER_IDLE_S}s, "
                     f"τ={LAYER2_TAU}, scan every "
                     f"{LAYER2_LOOP_INTERVAL_S}s)")
        else:
            log.info("Layer 2 aboutness disabled (LAYER2_ENABLED=0)")
        # Phase 13 — start the Loom warrants HTTP endpoint, if a
        # secret is configured. Without LOOM_WEBHOOK_SECRET set,
        # the endpoint is silently disabled (see warrants_endpoint
        # for details).
        try:
            self._warrants_runner = await (
                warrants_mod.start_warrants_server(
                    self,
                    host=WARRANTS_BIND,
                    port=WARRANTS_PORT,
                    secret=LOOM_WEBHOOK_SECRET,
                )
            )
        except Exception:
            log.exception("Phase 13 warrants endpoint failed to start")
            self._warrants_runner = None

        # Phase 13.5b — register per-project outbound webhook
        # dispatchers. Project's `loom_drift_webhook` empty = skip.
        # All registered dispatchers share the same shared secret.
        if LOOM_WEBHOOK_SECRET:
            for cfg in self.registry.routed():
                if cfg.loom_drift_webhook:
                    self._webhook_registry.register(
                        cfg.name,
                        cfg.loom_drift_webhook,
                        LOOM_WEBHOOK_SECRET,
                    )
        else:
            log.info("Phase 13.5b outbound webhooks NOT enabled — "
                     "LOOM_WEBHOOK_SECRET is empty.")

        # Phase 11 — gap detector background loop.
        if GAP_DETECTOR_ENABLED:
            self._gap_loop_task = self.loop.create_task(
                self._gap_detector_loop()
            )
            log.info(f"Phase 11 gap detector loop started "
                     f"(scan every {GAP_SCAN_INTERVAL_MIN}m, "
                     f"suppress {GAP_SUPPRESS_HOURS}h, "
                     f"per-detector limit {GAP_PER_DETECTOR_LIMIT})")
        else:
            log.info("Phase 11 gap detector disabled "
                     "(GAP_DETECTOR_ENABLED=0)")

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
        # Routed guilds, by project — what's listening where.
        routed_guild_ids = {g for cfg in self.registry.routed() for g in cfg.guilds}
        for cfg in self.registry.routed():
            log.info(f"  project '{cfg.name}' -> db={cfg.neo4j_database}, "
                     f"guilds={sorted(cfg.guilds)}, "
                     f"channels={sorted(cfg.channels) if cfg.channels else '(any)'}")
        # Per-guild diagnostic: which text channels can Caspar actually read?
        for guild in self.guilds:
            if guild.id not in routed_guild_ids:
                continue
            me = guild.me
            log.info(f"  guild '{guild.name}' ({guild.id}) member-as-bot: id={me.id}, "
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
            log.info(f"    visible text channels: {visible}")
            if invisible:
                log.info(f"    hidden text channels:  {invisible}")
        for gid in routed_guild_ids:
            if not self.get_guild(gid):
                log.warning(f"  guild {gid} not visible — invite the bot?")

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
        # Phase 12 — if this is a thread we have wizard state for,
        # route to the wizard handler and skip normal ingest. The
        # wizard's intermediate Q&A shouldn't pollute the project
        # graph (the final ADR will get ingested via /sync after
        # merge, so the rationale lands as a proper warrant).
        if isinstance(msg.channel, discord.Thread):
            if msg.channel.id in self._wizards:
                handled = await self._route_wizard_message(msg)
                if handled:
                    return
        # Project routing: every message must map to exactly one
        # project (defined in projects.yaml). Anything else is dropped
        # so cross-project pollution is impossible.
        guild_id = msg.guild.id if msg.guild else None
        project = self.registry.lookup(guild_id, msg.channel.id)
        if project is None:
            log.info(
                f"  unrouted: guild={guild_id} channel={msg.channel.id} "
                f"(no project in projects.yaml claims this channel)"
            )
            return
        ingestor = self.ingestors.get(project.name)
        if ingestor is None:
            log.warning(
                f"  unroutable: project={project.name} has no live "
                f"Ingestor (database={project.neo4j_database} "
                f"may be offline). Dropping message."
            )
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
            await self._process_message(msg, text, episode_id, project, ingestor)

    async def _process_message(
        self,
        msg: discord.Message,
        text: str,
        episode_id: str,
        project: ProjectConfig,
        ingestor: Ingestor,
    ) -> None:
        """Serialized per-channel work: dedupe (against Neo4j),
        topic-window relevance gate (cheap embedding-only check),
        ingest, alert. All Neo4j work runs against the project's
        per-project database via the Ingestor's session helper."""
        # Re-check the dedupe set under the lock (someone else might
        # have processed this id while we were queued) and Neo4j
        # (process-restarts wipe the in-memory set).
        if episode_id in self._seen_set:
            log.info(f"  skipped (dup-in-process, race): {episode_id}")
            return
        with ingestor.session() as s:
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
                ingestor.embedder.embed, text)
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
            "project": project.name,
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
                ingestor.ingest_episode,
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

        # Phase 5 / Layer 2 — bump the per-conversation counter so the
        # background aboutness loop knows this conv has fresh
        # substantive material. Cheap; no LLM work here.
        if LAYER2_ENABLED:
            state = self._conv_summary_state.setdefault(conv_id, {
                "counter": 0,
                "last_admitted_ts": 0.0,
                "summarized": False,
                "channel_id": msg.channel.id,
                "guild_id": msg.guild.id if msg.guild else None,
                "project_name": project.name,
                "fire_lock": asyncio.Lock(),
            })
            state["counter"] += 1
            state["last_admitted_ts"] = time.time()

        # Look up any SUPERSEDES this message's claims fired (in this
        # project's database).
        try:
            alerts = await asyncio.to_thread(
                self._fetch_alerts, ingestor, episode_id)
        except Exception:
            log.exception(f"alert query failed for ep {episode_id}")
            return

        for a in alerts:
            # Phase 15.0 — best-effort related-rationale lookup. Key off
            # the topic + new value (not the just-written SUPERSEDES
            # rationale itself) so we don't tautologically self-match.
            try:
                query_text = " ".join(
                    p for p in (a.get("topic"), a.get("new_object")) if p
                )
                related = await asyncio.to_thread(
                    chains_mod.search_by_rationale,
                    ingestor, query_text, 2, 0.62, None,
                ) if query_text else []
                # Drop the edge we just wrote (same src+tgt claim pair).
                related = [
                    r for r in related
                    if not (r.get("src_claim_id") == a.get("new_claim_id")
                            and r.get("tgt_claim_id") == a.get("old_claim_id"))
                ][:2]
                a["related_rationales"] = related
            except Exception:
                log.exception(
                    f"alert: related-rationale lookup failed for ep "
                    f"{episode_id}; rendering without enrichment"
                )
                a["related_rationales"] = []
            try:
                await msg.channel.send(embed=self._build_alert(a, msg))
            except Exception:
                log.exception(f"alert send failed for ep {episode_id}")
            # Phase 13.5b — fire claim_superseded event per alert.
            # The bot's _fetch_alerts query already extracted the
            # old episode + claim metadata; reshape into the webhook
            # event payload. Fire-and-forget so a slow Loom side
            # doesn't block message processing.
            self._webhook_registry.fire_and_forget(
                project.name,
                webhook_mod.EVENT_CLAIM_SUPERSEDED,
                {
                    "new_claim": {
                        "claim_id": a.get("new_claim_id"),
                        "subject": a.get("new_subject"),
                        "object": a.get("new_object"),
                        "episode_id": episode_id,
                    },
                    "old_claim": {
                        "claim_id": a.get("old_claim_id"),
                        "subject": a.get("old_subject"),
                        "object": a.get("old_object"),
                        "episode_id": a.get("old_episode_id"),
                    },
                    "predicate": a.get("predicate"),
                    "topic": a.get("topic"),
                    "confidence": a.get("confidence"),
                    "rationale": a.get("rationale"),
                },
            )

        # Phase 9 — foundation drift. For each prior claim that just
        # got SUPERSEDED, check whether it was a BECAUSE_OF target
        # from any OTHER claim. If so, those other claims' grounding
        # just moved; surface a separate amber alert per incident.
        if alerts:
            superseded_claim_ids = [
                a["old_episode_id"]  # NB: this is the EPISODE id; we
                                      # actually want the OLD CLAIM id.
                for a in alerts if a.get("old_episode_id")
            ]
            # Re-derive old claim ids from the alert payload — the
            # _fetch_alerts query returns old_episode_id but not the
            # old claim_id directly. Run a small lookup.
            try:
                old_claim_ids = await asyncio.to_thread(
                    self._fetch_old_claim_ids, ingestor, episode_id,
                )
            except Exception:
                log.exception(f"foundation-drift: lookup failed "
                              f"for ep {episode_id}")
                old_claim_ids = []
            if old_claim_ids:
                try:
                    drift = await asyncio.to_thread(
                        chains_mod.find_foundation_drift,
                        ingestor,
                        old_claim_ids,
                    )
                except Exception:
                    log.exception(f"foundation-drift: find failed "
                                  f"for ep {episode_id}")
                    drift = []
                if drift:
                    log.info(
                        f"foundation drift: ep={episode_id} "
                        f"superseded={len(old_claim_ids)} "
                        f"dependents={len(drift)}"
                    )
                    # Phase 15.0 — best-effort related-rationale
                    # lookup for the first affected dependent. Keyed
                    # off the dep's subject+object so we surface
                    # similar reasoning elsewhere in the graph.
                    drift_related: list[dict] = []
                    if drift:
                        first = drift[0]
                        query_text = " ".join(
                            p for p in (first.get("dep_subject"),
                                        first.get("dep_object")) if p
                        )
                        if query_text:
                            try:
                                drift_related = await asyncio.to_thread(
                                    chains_mod.search_by_rationale,
                                    ingestor, query_text, 2, 0.62, None,
                                )
                            except Exception:
                                log.exception(
                                    f"foundation-drift: related-"
                                    f"rationale lookup failed for ep "
                                    f"{episode_id}"
                                )
                                drift_related = []
                    embed = chains_mod.build_foundation_drift_embed(
                        drift, project_name=project.name,
                        related_rationales=drift_related,
                    )
                    if embed:
                        try:
                            await msg.channel.send(embed=embed)
                        except Exception:
                            log.exception(
                                f"foundation-drift: send failed "
                                f"for ep {episode_id}"
                            )
                    # Phase 13.5b — fire foundation_drift_detected
                    # event so Loom can update its cache. One event
                    # per detection batch (not per dependent), with
                    # the full list of affected dependents inline.
                    self._webhook_registry.fire_and_forget(
                        project.name,
                        webhook_mod.EVENT_FOUNDATION_DRIFT,
                        {
                            "triggering_episode_id": episode_id,
                            "superseded_claim_ids": old_claim_ids,
                            "affected_dependents": [
                                {
                                    "claim_id": d.get("dep_claim_id"),
                                    "subject": d.get("dep_subject"),
                                    "predicate": d.get("dep_predicate"),
                                    "object": d.get("dep_object"),
                                    "source": d.get("dep_source"),
                                    "repo_path": d.get("dep_repo_path"),
                                    "url": d.get("dep_url"),
                                    "rationale": d.get("rationale"),
                                    "target_claim_id": d.get(
                                        "target_claim_id"),
                                }
                                for d in drift
                            ],
                            "n_dependents": len(drift),
                        },
                    )

        # Layer 1 — proactive relevance FYI (📚). Suppressed in two
        # cases:
        #   (a) An alert (⚠️) already fired for this message. The
        #       alert is the louder signal; an FYI on top is noise.
        #   (b) The bot was @-mentioned. The answer engine (💬) below
        #       already grabs repo content; the FYI would be redundant.
        # Otherwise: ask the project's RelevanceFinder for a top
        # repo-source match. If we get one, post a 📚 embed.
        is_mentioned = self._is_mentioned(msg)
        rel_finder = self.relevance_finders.get(project.name)
        if (rel_finder is not None
                and not alerts
                and not is_mentioned
                and emb is not None):
            try:
                match = await asyncio.to_thread(
                    rel_finder.find,
                    emb,
                    channel_id=msg.channel.id,
                )
            except Exception:
                log.exception(f"relevance: find failed for ep {episode_id}")
                match = None
            if match:
                log.info(
                    f"  fyi: project={project.name} "
                    f"score={match.get('score', 0):.2f} "
                    f"path={match.get('metadata', {})}".replace(
                        "metadata", "section")
                )
                try:
                    embed = build_fyi_embed(
                        match, project_name=project.name)
                    await msg.channel.send(embed=embed)
                except Exception:
                    log.exception(f"fyi send failed for ep {episode_id}")

        # @mention path: if the bot was @mentioned, also compose and
        # send a reply using the project's AnswerEngine. This runs
        # AFTER ingest so the mention message itself becomes part of
        # the conversation context for any subsequent question. Does
        # not block on alerts above — both paths can produce output
        # for the same message.
        if is_mentioned:
            engine = self.answer_engines.get(project.name)
            if engine is not None:
                question = strip_mention(text, self.user.id)
                log.info(f"  mention: project={project.name} "
                         f"q={question[:80]!r}")
                try:
                    async with msg.channel.typing():
                        reply = await asyncio.to_thread(
                            engine.answer,
                            question,
                            conversation_id=conv_id,
                            exclude_episode_id=episode_id,
                        )
                    await msg.reply(reply, mention_author=False)
                except Exception:
                    log.exception(f"answer failed for ep {episode_id}")

        # Mark this episode_id as seen exactly once after the full
        # pipeline succeeded. If anything above bailed early via
        # log+return, the message is NOT marked seen — a reconnect
        # scan or replay would pick it up.
        self._mark_seen(episode_id)

    async def _handle_sync(
        self, interaction: discord.Interaction
    ) -> None:
        """Slash-command path for ``/sync``: pulls the project's
        GitHub repo, chunks the markdown files, and ingests any new
        / changed sections into the project's Neo4j database. Runs
        in a worker thread so the event loop stays responsive."""
        guild = interaction.guild
        channel = interaction.channel
        guild_id = guild.id if guild else None
        channel_id = channel.id if channel else None
        project = self.registry.lookup(guild_id, channel_id)
        if project is None:
            await interaction.response.send_message(
                "This channel isn't routed to a project — see "
                "projects.yaml.",
                ephemeral=True,
            )
            return
        ingestor = self.ingestors.get(project.name)
        if ingestor is None:
            await interaction.response.send_message(
                f"Project '{project.name}' has no live database — "
                f"see bot logs.",
                ephemeral=True,
            )
            return
        # For now only sparkeye has a hard-coded GitHub manifest. Other
        # projects can /sync once they declare repo + paths in
        # projects.yaml (TODO).
        if project.name != "sparkeye":
            await interaction.response.send_message(
                f"`/sync` for project '{project.name}' is not "
                f"configured yet. Only sparkeye has a GitHub repo "
                f"manifest wired up.",
                ephemeral=True,
            )
            return

        lock = self._sync_locks.setdefault(project.name, asyncio.Lock())
        if lock.locked():
            await interaction.response.send_message(
                f"A sync is already running for {project.name}. "
                f"Wait for it to finish.",
                ephemeral=True,
            )
            return

        # Defer immediately — fetching + chunking is fast (1-3s) but
        # ingest is many minutes. Discord interactions allow followups
        # for 15 minutes after defer; we use that window for progress
        # updates and post the FINAL summary as a fresh channel
        # message so re-ingests of large repos don't get truncated by
        # the interaction expiry.
        await interaction.response.defer(thinking=True)
        async with lock:
            await self._run_sync(interaction, project, ingestor)

    async def _run_sync(
        self,
        interaction: discord.Interaction,
        project: ProjectConfig,
        ingestor: Ingestor,
    ) -> None:
        loop = asyncio.get_running_loop()
        # Fetch + chunk in a thread (gh subprocess + markdown parse).
        try:
            sections = await asyncio.to_thread(
                repo_ingest.prepare_sections,
                repo_ingest.REPO,
                repo_ingest.FILES,
            )
        except Exception:
            log.exception(f"sync: prepare_sections failed for "
                          f"project={project.name}")
            await interaction.followup.send(
                "Failed to fetch repo from GitHub — is `gh` "
                "authenticated and the repo accessible?",
                ephemeral=True,
            )
            return

        log.info(f"sync project={project.name}: "
                 f"prepared {len(sections)} sections")
        await interaction.edit_original_response(
            content=(f"📡 Pulled {repo_ingest.REPO}: "
                     f"{len(sections)} sections to check. "
                     f"Ingesting (~2s/section)…")
        )

        # Throttled progress callback. Fires from the worker thread —
        # we hop back to the event loop with run_coroutine_threadsafe.
        last_edit_t = [0.0]
        last_edit_text = [""]
        # Running counts updated from the callback. Plain dict because
        # we only mutate from the worker thread (single writer).
        running = {"ingested": 0, "skipped": 0, "failed": 0}

        def edit_throttled(text: str) -> None:
            now = time.time()
            if now - last_edit_t[0] < 4.0 or text == last_edit_text[0]:
                return
            last_edit_t[0] = now
            last_edit_text[0] = text
            try:
                fut = asyncio.run_coroutine_threadsafe(
                    interaction.edit_original_response(content=text),
                    loop,
                )
                fut.result(timeout=10)
            except Exception:
                # Interaction may have expired (>15min). The final
                # summary will go as a fresh channel message instead.
                pass

        def progress_cb(stage: str, payload: dict) -> None:
            if stage == "section":
                status = payload["status"]
                if status in running:
                    running[status] += 1
                i, n = payload["i"], payload["n"]
                edit_throttled(
                    f"📥 {project.name} sync: {i}/{n}  "
                    f"(✓ {running['ingested']} new, "
                    f"= {running['skipped']} current, "
                    f"× {running['failed']} failed)"
                )

        try:
            result = await asyncio.to_thread(
                repo_ingest.run_ingest,
                ingestor, project.name, sections,
                repo=repo_ingest.REPO,
                progress_cb=progress_cb,
            )
        except Exception:
            log.exception(f"sync project={project.name}: run_ingest "
                          f"crashed")
            try:
                await interaction.followup.send(
                    "Sync crashed — check the bot logs.",
                    ephemeral=True,
                )
            except Exception:
                pass
            return

        summary = (
            f"✅ **{project.name} sync done** in "
            f"{result['elapsed_s']:.0f}s\n"
            f"• {result['n_ingested']} new sections ingested\n"
            f"• {result['n_skipped']} already current\n"
            f"• {result['n_failed']} failed"
            + (f" — `{', '.join(result['failed_slugs'][:5])}`"
               if result['failed_slugs'] else "")
        )
        # Post the final summary as a regular channel message so it
        # survives the interaction's 15-minute followup window.
        try:
            await interaction.channel.send(summary)
        except Exception:
            log.exception(f"sync project={project.name}: channel "
                          f"send failed")
        # And mark the deferred response complete so Discord doesn't
        # keep showing "Caspar is thinking…" for the user who ran /sync.
        try:
            await interaction.edit_original_response(
                content="✓ done — see message above"
            )
        except Exception:
            pass

    # ────────────────────────────────────────────────────────────
    #  Phase 10 — /quality
    # ────────────────────────────────────────────────────────────

    async def _handle_warrants(
        self, interaction: discord.Interaction,
    ) -> None:
        """Phase 13 — like /quality but scoped to kind="warrant"
        Claims only. Surfaces the Loom-validator-admitted subset's
        health distinctly from the project-wide /quality. Includes
        a per-validator breakdown."""
        guild = interaction.guild
        channel = interaction.channel
        guild_id = guild.id if guild else None
        channel_id = channel.id if channel else None
        project = self.registry.lookup(guild_id, channel_id)
        if project is None:
            await interaction.response.send_message(
                "This channel isn't routed to a project.",
                ephemeral=True,
            )
            return
        ingestor = self.ingestors.get(project.name)
        if ingestor is None:
            await interaction.response.send_message(
                f"Project '{project.name}' has no live database.",
                ephemeral=True,
            )
            return
        await interaction.response.defer(thinking=True)
        try:
            report = await asyncio.to_thread(
                quality_mod.compute_warrant_quality, ingestor,
            )
        except Exception:
            log.exception(f"/warrants crashed for {project.name}")
            await interaction.followup.send(
                "Warrants scan failed — check the bot logs.",
                ephemeral=True,
            )
            return
        embed = quality_mod.build_warrants_embed(
            report, project_name=project.name,
        )
        await interaction.followup.send(embed=embed)

    async def _handle_quality(
        self, interaction: discord.Interaction,
    ) -> None:
        """Score every live claim in the project's database across
        five graph-derivable dimensions and post a project-level
        report. Public — the team should see how grounded their
        spec is over time."""
        guild = interaction.guild
        channel = interaction.channel
        guild_id = guild.id if guild else None
        channel_id = channel.id if channel else None
        project = self.registry.lookup(guild_id, channel_id)
        if project is None:
            await interaction.response.send_message(
                "This channel isn't routed to a project.",
                ephemeral=True,
            )
            return
        ingestor = self.ingestors.get(project.name)
        if ingestor is None:
            await interaction.response.send_message(
                f"Project '{project.name}' has no live database.",
                ephemeral=True,
            )
            return
        await interaction.response.defer(thinking=True)
        try:
            report = await asyncio.to_thread(
                quality_mod.compute_project_quality, ingestor,
            )
        except Exception:
            log.exception(f"/quality crashed for {project.name}")
            await interaction.followup.send(
                "Quality scan failed — check the bot logs.",
                ephemeral=True,
            )
            return
        embed = quality_mod.build_quality_embed(
            report, project_name=project.name,
        )
        await interaction.followup.send(embed=embed)

    # ────────────────────────────────────────────────────────────
    #  Phase 12 — /spec wizard (multi-turn in a thread)
    # ────────────────────────────────────────────────────────────

    async def _handle_spec(
        self, interaction: discord.Interaction, title: str,
    ) -> None:
        """Slash-command path for `/spec start`. Opens a thread under
        the interaction, posts the first wizard prompt, registers
        per-thread state. Subsequent user replies in the thread
        advance the wizard via `_route_wizard_message`."""
        guild = interaction.guild
        channel = interaction.channel
        guild_id = guild.id if guild else None
        channel_id = channel.id if channel else None
        project = self.registry.lookup(guild_id, channel_id)
        if project is None:
            await interaction.response.send_message(
                "This channel isn't routed to a project.",
                ephemeral=True,
            )
            return
        if not project.github_repo:
            await interaction.response.send_message(
                f"Project '{project.name}' has no `github_repo` "
                f"in projects.yaml — `/spec` can't open a PR.",
                ephemeral=True,
            )
            return
        # Same allowlist as /decide — the wizard ends in a PR open.
        author_username = (interaction.user.name or "").strip().lower()
        if not project.decide_authors:
            await interaction.response.send_message(
                f"`/spec` is locked for project '{project.name}' — "
                f"no usernames in `decide_authors`.",
                ephemeral=True,
            )
            return
        if author_username not in project.decide_authors:
            await interaction.response.send_message(
                f"You're not in `decide_authors` for "
                f"'{project.name}'.",
                ephemeral=True,
            )
            return
        title = (title or "").strip()
        if not title or len(title) < 3:
            await interaction.response.send_message(
                "Title is empty or too short.",
                ephemeral=True,
            )
            return

        # Create a thread under the interaction for the multi-turn
        # flow. We create it from a public initial message so the
        # whole channel can see the wizard exists.
        await interaction.response.send_message(
            content=(f"📝 **{interaction.user.display_name}** "
                     f"started a `/spec` wizard for: _{title}_\n"
                     f"Continue in the thread below."),
        )
        # Get the followup message so we can create a thread on it.
        msg = await interaction.original_response()
        try:
            thread = await msg.create_thread(
                name=f"spec: {title[:80]}",
                auto_archive_duration=60,
            )
        except Exception:
            log.exception(f"/spec: thread creation failed for "
                          f"project={project.name}")
            await interaction.followup.send(
                "Couldn't create a thread — see bot logs.",
                ephemeral=True,
            )
            return

        # Register wizard state.
        now = time.time()
        state = wizard_mod.WizardState(
            thread_id=thread.id,
            user_id=interaction.user.id,
            user_name=interaction.user.name,
            project_name=project.name,
            title=title,
            started_at=now,
            last_activity=now,
        )
        self._wizards[thread.id] = state
        log.info(f"/spec: started wizard project={project.name} "
                 f"thread_id={thread.id} user={interaction.user.name} "
                 f"title={title!r}")

        # First prompt.
        try:
            await thread.send(wizard_mod.INTRO_PROMPT)
        except Exception:
            log.exception(f"/spec: intro post failed for "
                          f"thread {thread.id}")
            self._wizards.pop(thread.id, None)

    async def _route_wizard_message(
        self, msg: discord.Message,
    ) -> bool:
        """Called from on_message for messages in threads we have
        wizard state for. Returns True when the message was handled
        by the wizard (should NOT continue down the normal ingest
        path). Returns False otherwise."""
        thread_id = msg.channel.id
        state = self._wizards.get(thread_id)
        if state is None:
            return False
        # Evict expired wizards lazily on next message arrival.
        if state.is_expired():
            self._wizards.pop(thread_id, None)
            try:
                await msg.channel.send(wizard_mod.expired_message())
            except Exception:
                log.exception(f"wizard: expired-msg post failed "
                              f"thread {thread_id}")
            return True
        # Only the wizard's starter can advance the flow.
        if msg.author.id != state.user_id:
            try:
                await msg.channel.send(
                    wizard_mod.wrong_user_message(state.user_name)
                )
            except Exception:
                pass
            return True

        text = (msg.content or "").strip()
        if not text:
            return True

        try:
            reply, next_step = wizard_mod.advance(state, text)
        except Exception:
            log.exception(f"wizard: advance crashed thread {thread_id}")
            await msg.channel.send(
                "Wizard internal error — aborting. Run `/spec` "
                "to try again."
            )
            self._wizards.pop(thread_id, None)
            return True

        # Post the next prompt / summary if there is one.
        if reply:
            try:
                await msg.channel.send(reply)
            except Exception:
                log.exception(f"wizard: prompt-post failed thread "
                              f"{thread_id}")

        # When the wizard hits STEP_DONE, either open the PR or
        # clean up if the user cancelled.
        if next_step == wizard_mod.STEP_DONE:
            if state.cancelled:
                self._wizards.pop(thread_id, None)
                return True
            # Confirm step said yes — open the PR.
            await self._wizard_open_pr(state, msg.channel)
            self._wizards.pop(thread_id, None)
        return True

    async def _wizard_open_pr(
        self,
        state: "wizard_mod.WizardState",
        channel,
    ) -> None:
        """The wizard's final step: open a PR via the same code path
        as `/decide`, with the wizard-collected fields composed into
        the rationale. Conflict gating still applies — if the
        proposed claims conflict with prior live claims, we abort
        with a pointer to `/decide supersede:N`."""
        project = self.registry.by_name(state.project_name)
        ingestor = self.ingestors.get(project.name)
        if ingestor is None:
            await channel.send(
                "Project's database is offline — can't open PR. "
                "See bot logs."
            )
            return
        rationale = wizard_mod.compose_adr_rationale(state)
        # Conflict gate. Wizard is for green-field decisions only;
        # if there's a conflict, abort and tell the user to use
        # explicit supersession.
        try:
            conflicts = await asyncio.to_thread(
                ingestor.preview_conflicts,
                text=f"{state.title}. {rationale}",
                kind="authoritative",
            )
        except Exception:
            log.exception(f"wizard: preview_conflicts crashed for "
                          f"project={project.name}")
            conflicts = []
        if conflicts:
            n = len(conflicts)
            suggested = self._suggest_supersede_number(conflicts)
            hint = (
                f"`/decide supersede:{suggested}` (with the "
                f"wizard-collected text)"
                if suggested > 0
                else "`/decide supersede:<adr_number>`"
            )
            await channel.send(
                f"🚫 **Wizard aborted.** The proposed decision "
                f"conflicts with **{n}** prior live claim(s) in the "
                f"`{project.name}` graph. The wizard is for "
                f"green-field decisions only — for explicit "
                f"supersession, run {hint} directly.\n\n"
                f"_The wizard's collected text is preserved in this "
                f"thread above; copy it into the `/decide` rationale "
                f"field._"
            )
            return

        # Open the PR.
        if channel.guild and state.thread_id:
            jump = (f"https://discord.com/channels/"
                    f"{channel.guild.id}/{state.thread_id}")
        else:
            jump = ""
        try:
            result = await asyncio.to_thread(
                decide_mod.open_decide_pr,
                repo=project.github_repo,
                title=state.title,
                rationale=rationale,
                proposer_username=state.user_name,
                proposer_user_id=state.user_id,
                discord_jump_url=jump,
                channel_name=getattr(channel, "name", "wizard"),
                discussion_summary=(
                    "_(Captured via `/spec` wizard — see thread for "
                    "full Q&A.)_"
                ),
            )
        except decide_mod.DecideError as exc:
            await channel.send(
                f"❌ Couldn't open the PR: {exc}"
            )
            return
        except Exception:
            log.exception(f"wizard: open_decide_pr crashed for "
                          f"project={project.name}")
            await channel.send(
                "❌ Unexpected error opening PR — see bot logs."
            )
            return

        await channel.send(
            f"📌 **Decision proposed via wizard** — `{state.title}`\n"
            f"ADR #{result.adr_number:04d} → "
            f"[PR #{result.pr_number}]({result.pr_url})\n"
            f"_status: `proposed` until merged_"
        )
        log.info(f"wizard: PR opened project={project.name} "
                 f"adr={result.adr_number} pr={result.pr_number}")

    # ────────────────────────────────────────────────────────────
    #  Phase 11 — /gaps + background gap-detection loop
    # ────────────────────────────────────────────────────────────

    async def _handle_gaps(
        self, interaction: discord.Interaction,
    ) -> None:
        """On-demand gap scan. Returns ALL findings (no dedup against
        the surfaced-cache) since the user explicitly asked. Runs
        the same scanner as the background loop."""
        guild = interaction.guild
        channel = interaction.channel
        guild_id = guild.id if guild else None
        channel_id = channel.id if channel else None
        project = self.registry.lookup(guild_id, channel_id)
        if project is None:
            await interaction.response.send_message(
                "This channel isn't routed to a project.",
                ephemeral=True,
            )
            return
        ingestor = self.ingestors.get(project.name)
        if ingestor is None:
            await interaction.response.send_message(
                f"Project '{project.name}' has no live database.",
                ephemeral=True,
            )
            return
        await interaction.response.defer(thinking=True)
        try:
            findings = await asyncio.to_thread(
                gap_mod.scan_all,
                ingestor,
                per_detector_limit=GAP_PER_DETECTOR_LIMIT,
            )
        except Exception:
            log.exception(f"/gaps crashed for {project.name}")
            await interaction.followup.send(
                "Gap scan failed — check the bot logs.",
                ephemeral=True,
            )
            return
        embed = gap_mod.build_gaps_embed(
            findings,
            project_name=project.name,
            on_demand=True,
        )
        await interaction.followup.send(embed=embed)

    async def _gap_detector_loop(self) -> None:
        """Background task: every GAP_SCAN_INTERVAL_MIN, scan each
        routed project for gaps. Surface only NEW findings (those
        not in the per-project surfaced-cache, or aged past
        GAP_SUPPRESS_HOURS). The first iteration sleeps a bit longer
        than later ones so we don't burst-fire at startup."""
        # Initial delay so we don't compete with bot startup work.
        await asyncio.sleep(60)
        while not self.is_closed():
            try:
                await self._gap_scan_all_projects()
            except Exception:
                log.exception("gap detector iteration crashed")
            try:
                await asyncio.sleep(GAP_SCAN_INTERVAL_MIN * 60)
            except asyncio.CancelledError:
                return

    async def _gap_scan_all_projects(self) -> None:
        """One pass: for every routed project, scan + post fresh
        findings as a 🛠 embed in the project's first-listed routed
        channel. Updates the per-project surfaced-cache so we don't
        re-post the same finding within GAP_SUPPRESS_HOURS."""
        now = time.time()
        cutoff = now - (GAP_SUPPRESS_HOURS * 3600)
        for cfg in self.registry.routed():
            ingestor = self.ingestors.get(cfg.name)
            if ingestor is None:
                continue
            target_channel_id: Optional[int] = None
            if cfg.channels:
                target_channel_id = next(iter(sorted(cfg.channels)))
            if not target_channel_id:
                continue
            channel = self.get_channel(target_channel_id)
            if channel is None:
                log.info(f"gap scan: project={cfg.name} channel "
                         f"{target_channel_id} not visible; skip")
                continue
            try:
                findings = await asyncio.to_thread(
                    gap_mod.scan_all,
                    ingestor,
                    per_detector_limit=GAP_PER_DETECTOR_LIMIT,
                )
            except Exception:
                log.exception(f"gap scan: scan_all crashed for "
                              f"project={cfg.name}")
                continue
            # Filter to NEW findings only (per-project cache + age).
            cache = self._gap_surfaced.setdefault(cfg.name, {})
            # Evict expired entries first so the cache doesn't grow
            # unboundedly.
            for k in list(cache.keys()):
                if cache[k] < cutoff:
                    del cache[k]
            fresh: dict[str, list[dict]] = {}
            for det, items in findings.items():
                fresh_items = [
                    f for f in items
                    if cache.get(f["key"], 0) < cutoff
                ]
                fresh[det] = fresh_items
            n_fresh = sum(len(v) for v in fresh.values())
            if n_fresh == 0:
                log.info(f"gap scan: project={cfg.name} no new "
                         f"findings (cache_size={len(cache)})")
                continue
            embed = gap_mod.build_gaps_embed(
                fresh,
                project_name=cfg.name,
                on_demand=False,
            )
            if embed is None:
                continue
            try:
                await channel.send(embed=embed)
                # Mark as surfaced
                for items in fresh.values():
                    for f in items:
                        cache[f["key"]] = now
                log.info(f"gap scan: project={cfg.name} surfaced "
                         f"{n_fresh} new finding(s)")
            except Exception:
                log.exception(f"gap scan: send failed for "
                              f"project={cfg.name}")

    # ────────────────────────────────────────────────────────────
    #  Phase 9 — /why and /depends-on
    # ────────────────────────────────────────────────────────────

    async def _handle_why(
        self, interaction: discord.Interaction, topic: str,
    ) -> None:
        guild = interaction.guild
        channel = interaction.channel
        guild_id = guild.id if guild else None
        channel_id = channel.id if channel else None
        project = self.registry.lookup(guild_id, channel_id)
        if project is None:
            await interaction.response.send_message(
                "This channel isn't routed to a project.",
                ephemeral=True,
            )
            return
        ingestor = self.ingestors.get(project.name)
        if ingestor is None:
            await interaction.response.send_message(
                f"Project '{project.name}' has no live database.",
                ephemeral=True,
            )
            return
        await interaction.response.defer(thinking=True)
        try:
            result = await asyncio.to_thread(
                chains_mod.walk_why, ingestor, topic,
            )
        except Exception:
            log.exception(f"/why crashed for topic={topic!r}")
            await interaction.followup.send(
                "Walk failed — check the bot logs.",
                ephemeral=True,
            )
            return
        embed = chains_mod.build_why_embed(
            result, project_name=project.name,
        )
        await interaction.followup.send(embed=embed)

    async def _handle_rationale_search(
        self, interaction: discord.Interaction, query: str,
    ) -> None:
        """Phase 14 — vector-search across edge rationales. Returns
        a unified list ranked by score across SUPERSEDES, BECAUSE_OF,
        and CONSIDERED edges. Useful for finding existing reasoning
        that matches a concept independent of which claims it
        justifies."""
        guild = interaction.guild
        channel = interaction.channel
        guild_id = guild.id if guild else None
        channel_id = channel.id if channel else None
        project = self.registry.lookup(guild_id, channel_id)
        if project is None:
            await interaction.response.send_message(
                "This channel isn't routed to a project.",
                ephemeral=True,
            )
            return
        ingestor = self.ingestors.get(project.name)
        if ingestor is None:
            await interaction.response.send_message(
                f"Project '{project.name}' has no live database.",
                ephemeral=True,
            )
            return
        await interaction.response.defer(thinking=True)
        try:
            results = await asyncio.to_thread(
                chains_mod.search_by_rationale, ingestor, query, k=10,
            )
        except Exception:
            log.exception(
                f"/rationale-search crashed for query={query!r}"
            )
            await interaction.followup.send(
                "Search failed — check the bot logs.",
                ephemeral=True,
            )
            return
        embed = chains_mod.build_rationale_search_embed(
            results, project_name=project.name, query=query,
        )
        await interaction.followup.send(embed=embed)

    async def _handle_depends_on(
        self, interaction: discord.Interaction, adr: int,
    ) -> None:
        guild = interaction.guild
        channel = interaction.channel
        guild_id = guild.id if guild else None
        channel_id = channel.id if channel else None
        project = self.registry.lookup(guild_id, channel_id)
        if project is None:
            await interaction.response.send_message(
                "This channel isn't routed to a project.",
                ephemeral=True,
            )
            return
        ingestor = self.ingestors.get(project.name)
        if ingestor is None:
            await interaction.response.send_message(
                f"Project '{project.name}' has no live database.",
                ephemeral=True,
            )
            return
        if adr <= 0:
            await interaction.response.send_message(
                "ADR number must be positive.",
                ephemeral=True,
            )
            return
        await interaction.response.defer(thinking=True)
        try:
            result = await asyncio.to_thread(
                chains_mod.walk_depends_on, ingestor, adr,
            )
        except Exception:
            log.exception(f"/depends-on crashed for adr={adr}")
            await interaction.followup.send(
                "Walk failed — check the bot logs.",
                ephemeral=True,
            )
            return
        embed = chains_mod.build_depends_on_embed(
            result, project_name=project.name,
        )
        await interaction.followup.send(embed=embed)

    async def _handle_decide(
        self,
        interaction: discord.Interaction,
        title: str,
        rationale: str,
        supersede: int = 0,
    ) -> None:
        """Slash-command path for ``/decide``: promotes a chat
        decision into an ADR PR against the project's GitHub repo.

        Validation order:
          1. Channel routes to a known project.
          2. Project has `github_repo` configured.
          3. Caller's Discord username is in the project's
             `decide_authors` allowlist.
          4. Title and rationale are both non-empty.

        On success the bot opens a PR via `gh api` (no local clone)
        and replies with the PR URL. Failures get user-friendly
        error messages, never raw tracebacks."""
        guild = interaction.guild
        channel = interaction.channel
        guild_id = guild.id if guild else None
        channel_id = channel.id if channel else None
        project = self.registry.lookup(guild_id, channel_id)
        if project is None:
            await interaction.response.send_message(
                "This channel isn't routed to a project — see "
                "projects.yaml.",
                ephemeral=True,
            )
            return
        if not project.github_repo:
            await interaction.response.send_message(
                f"Project '{project.name}' has no `github_repo` "
                f"configured in projects.yaml. `/decide` opens PRs; "
                f"there's nothing to open one against.",
                ephemeral=True,
            )
            return
        # Permission check by Discord username (the new global
        # username, not display name). discord.py exposes this as
        # interaction.user.name.
        author_username = (interaction.user.name or "").strip().lower()
        if not project.decide_authors:
            await interaction.response.send_message(
                f"`/decide` is locked for project '{project.name}' — "
                f"no usernames are in `decide_authors`. Edit "
                f"projects.yaml to allow contributors.",
                ephemeral=True,
            )
            return
        if author_username not in project.decide_authors:
            await interaction.response.send_message(
                f"You're not in the `decide_authors` list for "
                f"'{project.name}'. Discord username `{author_username}` "
                f"isn't authorized; allowlist is "
                f"`{sorted(project.decide_authors)}`.",
                ephemeral=True,
            )
            return
        title = (title or "").strip()
        rationale = (rationale or "").strip()
        if not title:
            await interaction.response.send_message(
                "Title is empty. The ADR needs a short decision title.",
                ephemeral=True,
            )
            return
        if not rationale:
            await interaction.response.send_message(
                "Rationale is empty. The whole point of `/decide` is to "
                "capture *why*, so this field is required.",
                ephemeral=True,
            )
            return

        lock = self._decide_locks.setdefault(
            project.name, asyncio.Lock()
        )
        if lock.locked():
            await interaction.response.send_message(
                f"Another `/decide` is in flight for {project.name}. "
                f"Wait for the in-flight PR to open.",
                ephemeral=True,
            )
            return

        # Defer — gh api + summarization runs ~5–15 s.
        await interaction.response.defer(thinking=True)
        async with lock:
            await self._run_decide(
                interaction, project, title, rationale, supersede,
            )

    async def _run_decide(
        self,
        interaction: discord.Interaction,
        project: ProjectConfig,
        title: str,
        rationale: str,
        supersede: int,
    ) -> None:
        # Pull the recent conversation tail from this channel for the
        # ADR's discussion log. We use the bot's existing in-memory
        # buffer (populated by on_message), keyed on conversation id.
        # If the channel has no recent buffer (e.g. /decide before
        # any chat), we still proceed — the summary will say so.
        conv_state = self._channel_conv.get(interaction.channel.id)
        conv_id = conv_state["id"] if conv_state else None
        recent_turns = (
            list(self._conv_recent.get(conv_id, ()))
            if conv_id else []
        )
        log.info(
            f"decide: project={project.name} "
            f"author={interaction.user.name} "
            f"title={title!r} "
            f"supersede={supersede} "
            f"recent_turns={len(recent_turns)}"
        )

        # Conflict preview: extract claims from title+rationale, look
        # up prior live authoritative claims about the same canonical
        # subject+predicate, run the conflict judge — read-only, no
        # graph writes. If anything contradicts AND the proposer
        # didn't pass supersede:N, block the PR open.
        ingestor = self.ingestors.get(project.name)
        preview_text = f"{title}. {rationale}"
        try:
            conflicts = await asyncio.to_thread(
                ingestor.preview_conflicts,
                text=preview_text,
                kind="authoritative",
            )
        except Exception:
            log.exception(f"decide: preview_conflicts crashed for "
                          f"project={project.name}")
            await interaction.followup.send(
                "I couldn't run the conflict preview — failing closed "
                "(no PR opened). Check the bot logs and re-run.",
                ephemeral=True,
            )
            return

        if conflicts and supersede == 0:
            # Public block: surface the Driftgraph signal to the
            # whole channel, not just the proposer. The team should
            # see what was proposed and why it was caught — that's
            # the whole point of having drift detection in the
            # shared workspace.
            block_embed = self._build_decide_block_embed(
                conflicts, project=project,
                title=title, rationale=rationale,
                proposer=interaction.user.display_name,
            )
            await interaction.followup.send(embed=block_embed)
            log.info(f"decide: BLOCKED (public) for "
                     f"project={project.name} "
                     f"author={interaction.user.name} "
                     f"({len(conflicts)} conflicts, no supersede)")
            return

        # If we're proceeding because supersede was provided, format
        # the conflicts that the ADR + PR will record under
        # 'Conflicts overridden'. (When there are no conflicts but
        # the user passed supersede anyway — fine, just skip this.)
        conflict_summary = ""
        if conflicts and supersede > 0:
            conflict_summary = self._format_decide_conflict_summary(
                conflicts
            )
            log.info(f"decide: PROCEED-with-override for "
                     f"project={project.name} "
                     f"({len(conflicts)} conflicts overridden by "
                     f"supersede={supersede})")

        try:
            summary = await asyncio.to_thread(
                decide_mod.summarize_turns,
                recent_turns,
                model=EXTRACT_MODEL,
            )
        except Exception:
            log.exception("decide: summarize crashed")
            summary = (
                "_(summarization failed; see bot logs. Verbatim turns "
                "below)_\n"
                + "\n".join(f"- {t.strip()[:280]}" for t in recent_turns)
            )

        # The /decide invocation is itself an interaction, not a chat
        # message — Discord doesn't give it a permanent jump_url.
        # Synthesize one using guild + channel ids; users clicking it
        # land in the channel near the time of the /decide.
        if interaction.guild and interaction.channel:
            jump = (f"https://discord.com/channels/"
                    f"{interaction.guild.id}/"
                    f"{interaction.channel.id}")
        else:
            jump = ""

        try:
            result = await asyncio.to_thread(
                decide_mod.open_decide_pr,
                repo=project.github_repo,
                title=title,
                rationale=rationale,
                proposer_username=interaction.user.name,
                proposer_user_id=interaction.user.id,
                discord_jump_url=jump,
                channel_name=getattr(interaction.channel,
                                     "name", "unknown"),
                discussion_summary=summary,
                supersede_adr_number=supersede,
                conflict_summary=conflict_summary,
            )
        except decide_mod.DecideError as exc:
            log.warning(f"decide: failed for project={project.name}: "
                        f"{exc}")
            await interaction.followup.send(
                f"Couldn't open the PR: {exc}",
                ephemeral=True,
            )
            return
        except Exception:
            log.exception(f"decide: unexpected crash for "
                          f"project={project.name}")
            await interaction.followup.send(
                "Unexpected error opening the PR — check the bot logs.",
                ephemeral=True,
            )
            return

        # Public reply (not ephemeral) — the channel sees the PR link.
        # When supersede was used to override conflicts, surface the
        # count so the team sees not just "a decision happened" but
        # "a decision overrode N specific conflicts."
        tail_parts = ["_status: `proposed`"]
        if supersede > 0:
            tail_parts.append(f"supersedes ADR {supersede:04d}")
        if conflicts:
            n = len(conflicts)
            tail_parts.append(
                f"**{n} conflict{'s' if n != 1 else ''} overridden**"
            )
        if not (supersede > 0 or conflicts):
            tail_parts.append("until merged")
        tail = " · ".join(tail_parts) + "_"
        await interaction.followup.send(
            content=(
                f"📌 **Decision proposed** — `{title}`\n"
                f"ADR #{result.adr_number:04d} → "
                f"[PR #{result.pr_number}]({result.pr_url})\n"
                f"{tail}"
            )
        )

    def _build_decide_block_embed(
        self,
        conflicts: list[dict],
        *,
        project: ProjectConfig,
        title: str,
        rationale: str,
        proposer: str,
    ) -> discord.Embed:
        """Public embed for a blocked `/decide`. Renders the conflict
        details in the channel so the whole team sees what Driftgraph
        caught — not just the proposer. Up to 3 conflicts shown as
        fields; remainder summarized."""
        n = len(conflicts)
        e = discord.Embed(
            title=f"🚫 Decision blocked — conflict with prior live claim",
            description=(
                f"**{proposer}** proposed: _{title}_\n\n"
                f"Driftgraph detected **{n} conflict"
                f"{'s' if n != 1 else ''}** with the `{project.name}` "
                f"source-of-truth graph. The PR was NOT opened."
            ),
            color=0xCF3838,  # red — distinct from orange alert + blue FYI
        )
        for i, conf in enumerate(conflicts[:3], start=1):
            new = conf["new_claim"]
            old = conf["old_claim"]
            confidence = (conf.get("verdict") or {}).get(
                "contradiction_p", 0.0)
            new_obj = (new.get("object") or "").strip() or "(no value)"
            old_obj = (old.get("object_text") or "").strip() or "(no value)"
            subject = (new.get("subject")
                       or old.get("subject_text")
                       or "(unknown subject)").strip()
            citation = self._format_old_claim_citation(old)
            value = (
                f"**Proposal:** _{new_obj}_\n"
                f"**Prior:** _{old_obj}_  ({confidence:.0%} confidence)\n"
                f"**Source:** {citation}"
            )
            e.add_field(
                name=f"Conflict {i}: {subject}",
                value=value,
                inline=False,
            )
        if len(conflicts) > 3:
            e.add_field(
                name="​",
                value=f"_…and {len(conflicts) - 3} more not shown._",
                inline=False,
            )
        # Suggest the supersede ADR number when we can extract one.
        suggested = self._suggest_supersede_number(conflicts)
        if suggested > 0:
            override_hint = (
                f"To override: re-run with **`supersede:{suggested}`** "
                f"to explicitly replace ADR {suggested:04d}."
            )
        else:
            override_hint = (
                "To override: re-run with **`supersede:<adr_number>`**. "
                "If the conflict isn't from an ADR, use any non-zero "
                "value to acknowledge — though consider editing the "
                "source doc directly via PR instead."
            )
        e.add_field(name="Override", value=override_hint, inline=False)
        e.set_footer(
            text=(f"project={project.name}  ·  #decide-blocked  "
                  f"·  rationale: {rationale[:80]}"
                  + ('…' if len(rationale) > 80 else ''))
        )
        return e

    def _format_decide_conflict_summary(
        self, conflicts: list[dict]
    ) -> str:
        """Compact bullet summary of conflicts, intended for the
        ADR's `## Conflicts overridden` body section + PR body."""
        out: list[str] = []
        for conf in conflicts[:6]:
            new = conf["new_claim"]
            old = conf["old_claim"]
            new_obj = (new.get("object") or "").strip() or "(no value)"
            old_obj = (old.get("object_text") or "").strip() or "(no value)"
            subject = (new.get("subject")
                       or old.get("subject_text")
                       or "(unknown)").strip()
            citation = self._format_old_claim_citation(old)
            confidence = (conf.get("verdict") or {}).get(
                "contradiction_p", 0.0)
            out.append(
                f"- **{subject}**: proposal _{new_obj}_ vs prior "
                f"_{old_obj}_ — {citation} ({confidence:.0%})"
            )
        if len(conflicts) > 6:
            out.append(f"- _…and {len(conflicts) - 6} more._")
        return "\n".join(out)

    @staticmethod
    def _format_old_claim_citation(old: dict) -> str:
        """Compact human-readable origin for a conflicting prior
        claim. Prefers the GitHub repo path / section anchor when
        the source is a repo episode; falls back to source tag."""
        meta_raw = old.get("metadata")
        meta: dict = {}
        if isinstance(meta_raw, dict):
            meta = meta_raw
        elif isinstance(meta_raw, str):
            try:
                meta = json.loads(meta_raw)
            except Exception:
                pass
        repo_path = meta.get("repo_path")
        url = meta.get("url")
        if repo_path:
            base = f"`{repo_path}`"
            if url:
                base = f"[{repo_path}]({url})"
            section = (meta.get("parent_section_slug")
                       or meta.get("section_slug"))
            if section:
                base += f" §{section}"
            return base
        # Chat-source fallback (shouldn't happen — preview filters
        # to kind=authoritative — but defensive).
        speaker = meta.get("speaker_display") or meta.get("speaker")
        source = old.get("source") or "(unknown)"
        return f"`{source}`" + (f" — {speaker}" if speaker else "")

    @staticmethod
    def _suggest_supersede_number(conflicts: list[dict]) -> int:
        """If any of the conflicts came from an ADR (path matches
        `docs/decisions/NNNN-…`), return the lowest such N — the
        suggestion to put in the user-facing block message. Returns 0
        if no conflict came from an ADR."""
        adr_numbers: list[int] = []
        for conf in conflicts:
            meta_raw = (conf.get("old_claim") or {}).get("metadata")
            meta: dict = {}
            if isinstance(meta_raw, dict):
                meta = meta_raw
            elif isinstance(meta_raw, str):
                try:
                    meta = json.loads(meta_raw)
                except Exception:
                    pass
            path = meta.get("repo_path") or ""
            m = re.search(r"docs/decisions/(\d{4})-", path)
            if m:
                adr_numbers.append(int(m.group(1)))
        return min(adr_numbers) if adr_numbers else 0

    # ────────────────────────────────────────────────────────────
    #  Phase 5 / Layer 2 — conversation aboutness summary
    # ────────────────────────────────────────────────────────────

    async def _aboutness_loop(self) -> None:
        """Background task: scan tracked conversations every
        ~LAYER2_LOOP_INTERVAL_S seconds, fire 🧭 summaries for those
        that crossed the counter or idle threshold. Each conv fires
        at most once (the `summarized` flag enforces this)."""
        # Tiny initial delay so we don't compete with bot startup
        # work for the loop's first iteration.
        await asyncio.sleep(5)
        while not self.is_closed():
            try:
                await self._aboutness_scan()
            except Exception:
                log.exception("aboutness loop iteration crashed")
            try:
                await asyncio.sleep(LAYER2_LOOP_INTERVAL_S)
            except asyncio.CancelledError:
                return

    async def _aboutness_scan(self) -> None:
        """One pass over `_conv_summary_state`. For each conv that
        crossed a trigger threshold and hasn't already fired, kick
        off `_fire_aboutness(conv_id)`. Spawned as tasks so multiple
        conversations can summarize in parallel."""
        now = time.time()
        candidates: list[tuple[str, str]] = []  # (conv_id, reason)
        for conv_id, state in list(self._conv_summary_state.items()):
            if state.get("summarized"):
                continue
            counter = state.get("counter", 0)
            last_ts = state.get("last_admitted_ts", 0.0)
            idle_s = now - last_ts
            if counter >= LAYER2_TRIGGER_MSGS:
                candidates.append((conv_id, f"{counter}-msg-counter"))
            elif counter >= 3 and idle_s >= LAYER2_TRIGGER_IDLE_S:
                candidates.append(
                    (conv_id, f"{int(idle_s)}s-idle")
                )
        for conv_id, reason in candidates:
            # Mark BEFORE awaiting the fire so a concurrent scan
            # iteration can't double-trigger. A failure inside fire
            # will leave summarized=True; the user just won't see a
            # 🧭 for that conv. Acceptable tradeoff vs duplicate posts.
            state = self._conv_summary_state.get(conv_id)
            if state is None or state.get("summarized"):
                continue
            state["summarized"] = True
            self.loop.create_task(
                self._fire_aboutness(conv_id, reason)
            )

    async def _fire_aboutness(
        self, conv_id: str, trigger_reason: str
    ) -> None:
        """Compose and post one 🧭 Context summary for ``conv_id``.
        Pulls the conversation tail from the bot's existing
        `_conv_recent` ring buffer, asks llama for topics, vector-
        searches each topic against the project's repo, and posts
        one violet embed if any topics matched above τ. If the
        topic extractor returns NONE (just chitchat) or none of
        the topics match the repo, no embed is posted — silence is
        the correct outcome there."""
        state = self._conv_summary_state.get(conv_id)
        if not state:
            return
        channel_id = state.get("channel_id")
        project_name = state.get("project_name")
        ingestor = self.ingestors.get(project_name) if project_name else None
        channel = self.get_channel(channel_id) if channel_id else None
        if ingestor is None or channel is None:
            log.info(f"aboutness: skip conv={conv_id} "
                     f"(channel/project gone)")
            return

        turns = list(self._conv_recent.get(conv_id, ()))
        if len(turns) < 3:
            log.info(f"aboutness: skip conv={conv_id} "
                     f"(only {len(turns)} turns)")
            return

        log.info(f"aboutness: fire conv={conv_id} project={project_name} "
                 f"turns={len(turns)} reason={trigger_reason}")
        try:
            topics = await asyncio.to_thread(
                aboutness_mod.extract_topics,
                turns,
                model=EXTRACT_MODEL,
                endpoint=OLLAMA_URL,
            )
        except Exception:
            log.exception(f"aboutness: extract_topics crashed "
                          f"conv={conv_id}")
            return
        if not topics:
            log.info(f"aboutness: no topics for conv={conv_id} "
                     f"(NONE / chitchat)")
            return

        try:
            matches = await asyncio.to_thread(
                aboutness_mod.find_repo_matches,
                ingestor,
                topics,
                source_prefix=f"{project_name}_repo_",
                tau=LAYER2_TAU,
            )
        except Exception:
            log.exception(f"aboutness: find_repo_matches crashed "
                          f"conv={conv_id}")
            return
        if not matches:
            log.info(f"aboutness: topics={topics} but no repo "
                     f"matches above τ={LAYER2_TAU}; staying silent")
            return

        try:
            embed = aboutness_mod.build_aboutness_embed(
                project_name=project_name,
                matches=matches,
                n_turns=len(turns),
                trigger_reason=trigger_reason,
            )
            if embed is None:
                return
            await channel.send(embed=embed)
            log.info(f"aboutness: 🧭 posted conv={conv_id} "
                     f"matched_topics={list(matches.keys())}")
        except Exception:
            log.exception(f"aboutness: send failed conv={conv_id}")

    # ────────────────────────────────────────────────────────────
    #  Mention helper (unchanged)
    # ────────────────────────────────────────────────────────────

    def _is_mentioned(self, msg: discord.Message) -> bool:
        """True if the bot's user was @-mentioned. We use msg.mentions
        (the parsed list) rather than scanning content because Discord
        already does the parsing and handles edge cases like quoted
        mentions in code blocks."""
        return self.user is not None and self.user in msg.mentions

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

        # Project routing for slash commands too.
        guild = interaction.guild
        channel = interaction.channel
        guild_id = guild.id if guild else None
        channel_id = channel.id if channel else None
        project = self.registry.lookup(guild_id, channel_id)
        if project is None:
            await interaction.response.send_message(
                f"This channel is not configured in projects.yaml — "
                f"no Driftgraph project owns guild={guild_id} "
                f"channel={channel_id}.",
                ephemeral=True,
            )
            return
        ingestor = self.ingestors.get(project.name)
        if ingestor is None:
            await interaction.response.send_message(
                f"Project '{project.name}' has no live database — see "
                f"bot logs.",
                ephemeral=True,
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
        metadata = {
            "project": project.name,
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
                ingestor.ingest_episode,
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
            alerts = await asyncio.to_thread(
                self._fetch_alerts, ingestor, episode_id)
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

    def _fetch_old_claim_ids(
        self, ingestor: Ingestor, episode_id: str,
    ) -> list[str]:
        """Return the claim_ids that this episode's claims just
        superseded. Used by the foundation-drift detector to find
        which dependents (BECAUSE_OF graphs) need notification."""
        with ingestor.session() as s:
            rows = s.run(
                """
                MATCH (ep:Episode {episode_id: $eid})-[:OBSERVED]->(new:Claim)
                       -[:SUPERSEDES]->(old:Claim)
                RETURN DISTINCT old.claim_id AS cid
                """,
                eid=episode_id,
            ).data()
        return [r["cid"] for r in rows if r.get("cid")]

    def _fetch_alerts(
        self, ingestor: Ingestor, episode_id: str
    ) -> list[dict]:
        """Return all SUPERSEDES that this episode's claims wrote into
        prior live claims that came from a different episode (skip
        self-supersession when an episode's own duplicate claims chain).
        Also walks the SUPERSEDES chain backwards from the prior to
        surface any earlier readings of this same fact.

        Runs against the ingestor's per-project database."""
        with ingestor.session() as s:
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
                  old.claim_id AS old_claim_id,
                  new.subject_text AS new_subject,
                  new.object_text AS new_object,
                  new.claim_id AS new_claim_id,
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

        # Phase 15.0 — surface the SUPERSEDES rationale (the conflict
        # judge's gloss on why this is a contradiction). This was
        # previously written to the edge but never rendered, leaving
        # the user without the system's actual reasoning.
        rationale = (a.get("rationale") or "").strip()
        if rationale:
            e.add_field(
                name="Why this drifts",
                value=f"_{rationale[:400]}_",
                inline=False,
            )

        # Earlier readings: walk the supersession chain from the prior
        # backwards. Show up to 4 lines, oldest first.
        earlier = self._format_earlier(a.get("earlier_readings") or [])
        if earlier:
            e.add_field(name="Earlier readings", value=earlier, inline=False)

        # Phase 15.0 — related reasoning, keyed off topic+new_object so
        # we surface "where else in the graph was similar reasoning
        # applied?". Pre-fetched in the call site (best-effort).
        related = a.get("related_rationales") or []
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

        # Phase 15.0 — explicit resolution paths. Without these, the
        # user sees the conflict but doesn't know which lever to
        # pull. Tailored to whether the prior came from a repo ADR
        # (where /decide supersede:N is the deterministic route) or
        # from elsewhere (where /decide title:/rationale: is right).
        old_repo_path = old_meta.get("repo_path") or ""
        adr_number = None
        if old_repo_path:
            m = re.search(r"docs/decisions/(\d{4})-", old_repo_path)
            if m:
                adr_number = int(m.group(1))
        next_steps = ["**To resolve, pick one:**"]
        if adr_number is not None:
            next_steps.append(
                f"• `/decide supersede:{adr_number} title:… rationale:…` — "
                f"formally supersede the prior decision"
            )
        else:
            next_steps.append(
                f"• `/decide title:… rationale:…` — formally record "
                f"the new state (use `supersede:N` if the prior was an ADR)"
            )
        next_steps.append(
            f"• `/why \"{topic[:40]}\"` — walk the full chain "
            f"to see prior reasoning"
        )
        if old_jump:
            next_steps.append(
                f"• Reply in this thread or [jump to the original]({old_jump}) "
                f"to discuss with **{old_speaker}**"
            )
        else:
            next_steps.append(
                f"• Discuss with **{old_speaker}** in this channel"
            )
        e.add_field(
            name="​",
            value="\n".join(next_steps),
            inline=False,
        )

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

def build_ingestor(drv, *, database: str) -> Ingestor:
    # All three Ollama clients point at OLLAMA_URL so the bot can run
    # on a host without a local daemon (the Windows host with SSH tunnel to
    # <linux-host>). The Ingestor's auto-built entity_embedder (mxbai)
    # inherits the same endpoint via embedder.endpoint.
    embedder = (
        Embedder(model=EMBED_MODEL, endpoint=OLLAMA_URL)
        if EMBED_MODEL else Embedder(endpoint=OLLAMA_URL)
    )
    extractor = ClaimExtractor(model=EXTRACT_MODEL, endpoint=OLLAMA_URL)
    judge = StructuralPlusOllama(model=EXTRACT_MODEL, endpoint=OLLAMA_URL)
    return Ingestor(
        drv,
        embedder=embedder,
        extractor=extractor,
        conflict_judge=judge,
        # Episode-level gate disabled: the structured judge prompt is
        # kernel-revert-shaped and refuses meeting/chat content. Drift
        # for chat goes through the claim-level path.
        episode_judge=None,
        database=database,
    )


def _bootstrap_projects(
    drv, registry: ProjectRegistry, *, reset: bool
) -> dict[str, Ingestor]:
    """For each routed project, ensure schema is initialized in its
    database and build an Ingestor pinned to it. If a project's
    database doesn't exist or is offline, log and skip — the bot will
    still start for the projects that do work."""
    ingestors: dict[str, Ingestor] = {}
    for cfg in registry.routed():
        try:
            if reset:
                log.info(f"[reset] dropping data + re-init schema for "
                         f"project={cfg.name} schema={cfg.neo4j_database}")
                drop_all(drv, cfg.neo4j_database)
            init_schema(drv, cfg.neo4j_database)
        except Exception:
            log.exception(
                f"project={cfg.name} schema={cfg.neo4j_database}: "
                f"schema init failed. Substrate is Postgres+AGE; "
                f"confirm DRIFTGRAPH_DB_URL is reachable. "
                f"Skipping this project."
            )
            continue
        ingestors[cfg.name] = build_ingestor(drv, database=cfg.neo4j_database)
        log.info(f"project={cfg.name} schema={cfg.neo4j_database}: ready")
    return ingestors


def main():
    if not DISCORD_TOKEN:
        sys.exit("DISCORD_TOKEN not set in environment / .env")
    if LEGACY_GUILDS or LEGACY_CHANNELS:
        log.warning(
            "DISCORD_GUILD_IDS / DISCORD_CHANNEL_IDS in .env are "
            "ignored. Routing now lives in projects.yaml — see "
            "docs/projects.md. Remove the legacy vars from .env to "
            "silence this warning."
        )
    if not PROJECTS_YAML.exists():
        sys.exit(f"projects.yaml not found at {PROJECTS_YAML} — see "
                 f"docs/projects.md for the schema.")
    registry = ProjectRegistry.from_yaml(PROJECTS_YAML)
    log.info(f"loaded {len(registry)} project(s) from {PROJECTS_YAML}")
    if not registry.routed():
        sys.exit("projects.yaml has no routed projects (every entry has "
                 "empty guilds). Add a guild ID to at least one project "
                 "and restart.")

    if not DRIFTGRAPH_DB_URL:
        sys.exit(
            "DRIFTGRAPH_DB_URL not set. Format: "
            "postgresql://driftgraph:<pw>@<host>:5433/driftgraph "
            "(see sdr-benchmark/experiments/v03/docker/README.md)."
        )
    drv = connect(DRIFTGRAPH_DB_URL)
    ingestors = _bootstrap_projects(drv, registry, reset=RESET_GRAPH)
    if not ingestors:
        sys.exit("No projects bootstrapped successfully. Check "
                 "DRIFTGRAPH_DB_URL reaches the substrate and that "
                 "per-project schemas can be created by the connecting "
                 "Postgres role.")

    # One AnswerEngine per Ingestor — handles @mention questions by
    # vector-searching that project's graph. Same model as extraction
    # so we don't pull a second model.
    answer_engines = {
        name: AnswerEngine(ing, project_name=name, model=EXTRACT_MODEL,
                           endpoint=OLLAMA_URL)
        for name, ing in ingestors.items()
    }
    # One RelevanceFinder per Ingestor for the proactive FYI layer.
    # When RELEVANCE_ENABLED is off we pass an empty dict so the bot
    # silently skips the layer (still ingests + answers as usual).
    if RELEVANCE_ENABLED:
        relevance_finders = {
            name: RelevanceFinder(
                ing,
                project_name=name,
                # Each project's repo source tag has its own prefix —
                # if we add more projects later, generalize this.
                source_prefix=f"{name}_repo_",
                tau=RELEVANCE_TAU,
                cooldown_minutes=RELEVANCE_COOLDOWN_MIN,
            )
            for name, ing in ingestors.items()
        }
        log.info(f"relevance layer enabled (tau={RELEVANCE_TAU}, "
                 f"cooldown={RELEVANCE_COOLDOWN_MIN}m)")
    else:
        relevance_finders = {}
        log.info("relevance layer disabled (RELEVANCE_ENABLED=0)")

    bot = DriftgraphBot(
        ingestors=ingestors,
        answer_engines=answer_engines,
        relevance_finders=relevance_finders,
        registry=registry,
        drv=drv,
    )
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
