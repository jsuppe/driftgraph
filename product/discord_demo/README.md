# Driftgraph Discord demo

A standalone Discord bot that runs Driftgraph drift detection over
chat messages. Posts an alert embed when a new utterance conflicts
with a prior live claim in the graph.

This is the v0.3 MVP scaffold for option 1 of the Discord integration
plan: bot account is borrowed from OpenClaw (`caspar`), but the
runtime is a separate Python process that does NOT touch OpenClaw.

## Prerequisites

- Neo4j 5 running at `bolt://localhost:7687` with the v0.3 schema
  bootstrapped (see `sdr-benchmark/experiments/v03/`).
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
[driftgraph] INFO: Logged in as Caspar (id=...)
[driftgraph] INFO:   monitoring guild: <your guild> (...)
[driftgraph] INFO:   no channel allowlist — listening in all channels of allowed guilds
```

Now in any allowed channel, type a few messages that establish a
fact, then a contradicting one. The bot will reply with an embed.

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
- `EXTRACT_MODEL` / `EMBED_MODEL` — swap the local Ollama models.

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
