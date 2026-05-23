# Driftgraph Discord demo

A standalone Discord bot that runs Driftgraph drift detection over
chat messages. Posts an alert embed when a new utterance conflicts
with a prior live claim in the graph.

This is the v0.3 MVP scaffold for option 1 of the Discord integration
plan: bot account is borrowed from OpenClaw (`caspar`), but the
runtime is a separate Python process that does NOT touch OpenClaw.

## Multi-project mode (current)

The bot watches multiple project graphs from a single process. Each
Discord channel is mapped to a project, and each project gets its
own Neo4j database so claims don't cross-pollute. The mapping lives
in `projects.yaml`; the per-database design is in
`docs/projects.md`; how to install / start Neo4j Enterprise and
create the per-project databases is in `docs/neo4j-setup.md`.

Read those two `docs/` files first if you're setting up a new
machine — the rest of this README assumes Neo4j is up and the
project databases exist.

## Prerequisites

- Neo4j **Enterprise** 5.26 running at `bolt://localhost:7687` with
  one database per project created (see `docs/neo4j-setup.md`).
  The v0.3 schema is bootstrapped lazily on first ingest by
  `init_schema(drv)` — no manual DDL beyond `CREATE DATABASE`.
- Ollama running locally with `llama3.1:8b` and `mxbai-embed-large`
  pulled.
- Python venv at `sdr-benchmark/` with the v0.3 modules installed,
  plus `discord.py` and `python-dotenv` (added by the bot setup).

## Setup

1. Copy the env template and fill it in:

   ```bash
   cp product/discord_demo/.env.example product/discord_demo/.env
   ```

   - `DISCORD_TOKEN`: paste the value from
     `~/.openclaw/openclaw.json` under
     `channels.discord.accounts.caspar.token` (or use a fresh token
     from the Discord developer portal).
   - `DISCORD_GUILD_IDS`: server ID(s) the bot should listen in.
     Right-click your server in Discord → Copy Server ID (turn on
     Developer Mode in Settings → Advanced).
   - `DISCORD_CHANNEL_IDS` (optional): restrict to specific channels.
     Right-click channel → Copy Channel ID.

2. In the **Discord developer portal**, on the bot's settings page,
   enable the **Message Content Intent** under "Privileged Gateway
   Intents". Without this, the bot can't read message text. Save.

3. (One-time) If reusing the Caspar bot, make sure it's invited to
   the demo guild with the `Send Messages`, `Read Message History`,
   `View Channels`, and `Embed Links` permissions. If it's already
   in the guild from prior OpenClaw use, you're set.

4. (One-time) If OpenClaw is currently running and connected to the
   Caspar bot via its own session, stop it — only one client may
   hold a given bot token at a time. Check with:

   ```bash
   pgrep -af openclaw
   ```

## Run

```bash
sdr-benchmark/Scripts/python.exe product/discord_demo/driftgraph_bot.py
```

Expected first-run logs:

```
[driftgraph] INFO: slash commands synced to guild <id>
[driftgraph] INFO: Logged in as Caspar (id=...)  message_content_intent=on
[driftgraph] INFO:   monitoring guild: <your guild> (...)
[driftgraph] INFO:   no channel allowlist — listening in all channels of allowed guilds
```

Now in any allowed channel, type a few messages that establish a
fact, then a contradicting one. The bot will reply with an embed.

## Two operating modes

The bot supports two parallel paths into the same Driftgraph
pipeline:

1. **Ambient (`DISCORD_USE_MESSAGE_CONTENT=1`)** — bot subscribes
   to the privileged Message Content Intent and runs every
   non-bot message through `Ingestor.ingest_episode`. This is
   the product UX. Requires the portal toggle (see step 2 of
   *Setup*).

2. **Slash-only (`DISCORD_USE_MESSAGE_CONTENT=0`)** — bot does
   NOT request privileged intents. Users invoke `/log <message>`
   to manually feed an utterance to the graph. Useful when the
   intent toggle is stuck, when you need to demo without giving
   the bot read access to a real conversation, or as a CI-style
   manual harness.

Both modes share the same `_handle_log` / `on_message`
implementations — alert format, lineage walk, and provenance
deep-links are identical.

## Troubleshooting privileged intents

The most common first-run problem is `PrivilegedIntentsRequired`
on connect. The bot logs an actionable error explaining what to
toggle, but here's the deeper map:

- **Two privileged intents** matter for chat use: Message Content
  Intent and Server Members Intent. Discord's
  `PrivilegedIntentsRequired` exception is generic — it doesn't
  say which one. Our bot only ever requests Message Content (when
  `DISCORD_USE_MESSAGE_CONTENT=1`) and never Server Members; if
  you still get the error, it's Message Content.
- **The toggle on the page must be Saved.** The slider visually
  flips before the save. Check the orange "Save Changes" bar at
  the bottom of the developer-portal Bot page after toggling. If
  it's not appearing, your account may not own the application —
  see below.
- **The owning Discord account matters.** Run `probe_app.py` to
  print the application's `owner` and the URL to its Bot page;
  log into the developer portal as THAT account before toggling.
- **One gateway connection per token.** If `probe_app.py` is
  running, the main bot will be kicked offline (and vice versa).
  Don't run probes while the bot is up — the bot's presence
  indicator will go away the moment the probe connects.

## How it works

```
discord message
      ↓
on_message handler  (allow-list, skip own/bot messages)
      ↓
Ingestor.ingest_episode(text, source="discord_chat", metadata=...)
      ↓
ClaimExtractor (llama3.1:8b)  →  triple subject/predicate/object
      ↓
Entity + predicate canonicalization (mxbai-embed-large, tau=0.92,
                                     relaxed-tau=0.65 fallback for
                                     short subjects)
      ↓
FIND_PRIOR_CLAIMS — same subject_entity_id + predicate_id, live only
      ↓
StructuralPlusOllama judge — substring pre-check + structural rule +
                             llama3.1:8b for paraphrase-y cases
      ↓
SUPERSEDES edge written if judge says yes
      ↓
Alert embed posted in the same channel with prior-message jump link
```

The episode-level structured judge is intentionally OFF — its prompt
is kernel-revert-flavored and refuses meeting/chat content (5,331
candidates → 0 yeses on the synthetic photon corpus). Drift on chat
flows through the claim-level path.

## Knobs

In `.env`:

- `RESET_GRAPH_ON_START=1` — wipe all prior Driftgraph data on bot
  start. Useful when iterating; otherwise prior demos accumulate.
- `DISCORD_USE_MESSAGE_CONTENT=0` — fall back to slash-command
  mode. Bot connects without the privileged intent. Use `/log
  <message>` instead of typing freely. See *Two operating modes*.
- `EXTRACT_MODEL` / `EMBED_MODEL` — swap the local Ollama models.

## Side-channel inspection

Run from another terminal while the bot is up to see what the
graph believes (read-only — won't kick the bot offline):

```bash
sdr-benchmark/Scripts/python.exe product/discord_demo/inspect_graph.py
sdr-benchmark/Scripts/python.exe product/discord_demo/inspect_graph.py --since-min 30 --source discord_chat
```

Prints summary counts, recent episodes (newest first, with
speakers), live claims grouped by topic, and recent SUPERSEDES
edges with their before/after values.

## Limitations / known gaps

This is the v0.3 MVP. Things that work:

- Direct contradictions on the same topic + predicate fire alerts.
- Provenance includes prior speaker name and a Discord deep link
  back to the original message.
- The synthetic eval (`experiments/v03/synthetic/eval_planted.py`) is
  the standing measurement; it currently sits at 9/10 on planted
  contradictions, 7/7 on adversarial paraphrases, both fp-baits
  silent.

Things that don't work yet:

- **No Opus follow-up button.** The "ask Opus" path from
  `MEETING_AGENT_PLAN.md` Phase F is not implemented.
- **No alert dismissal feedback.** Clicking through alerts is
  cosmetic right now; we don't record it.
- **No multi-turn lineage in the embed.** Just the single most
  recent prior reading. The Cypher to walk the SUPERSEDES chain is
  in the v0.3 module but not surfaced in the embed yet.
- **No latency optimization.** Each message fires a synchronous
  ingest path that takes 2-5s on this machine. For a demo this is
  fine; for a real meeting it needs Phase D's pre-fetch loop.

## Troubleshooting

- "Logged in as None" or "401 Unauthorized": token is wrong.
- Bot doesn't react to any message but logs are otherwise normal:
  the Message Content Intent isn't toggled in the portal.
- Bot reacts but never alerts: Driftgraph is ingesting fine but no
  SUPERSEDES is firing. Check Neo4j for live claims under the topic
  you expect via `experiments/v03/queries.py` or the cypher-shell.
- Bot drops messages: check `DISCORD_GUILD_IDS` matches the guild
  you're typing in. The bot logs "monitoring guild: ..." on start.
