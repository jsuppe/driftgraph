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
        # Explicitly set online presence + a status hint. Defaults
        # should be online but make it explicit so the green dot
        # appears reliably.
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

        speaker = f"{msg.author.name}@discord"
        # Pass just the message body to extraction. Speaker is captured
        # in metadata; including it in the text pulls the speaker into
        # subject position ("Alice said X") and produces speaker-said
        # claims that pollute the conflict-detection topic search.
        episode_text = text
        episode_id = f"discord_{msg.id}"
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
            )
        except Exception:
            log.exception(f"ingest failed for msg {msg.id}")
            return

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
