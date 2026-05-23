# Multi-project routing for the Discord demo

The Driftgraph Discord bot is a **single process**, runs under **one
Discord bot account** (Caspar), and watches **multiple project
graphs** that are kept isolated from each other in Neo4j Enterprise.
This doc explains how a Discord message is routed to the right graph,
and how to add a new project.

## The model

```
Discord message
  └─ guild_id, channel_id
       └─ projects.yaml lookup
            └─ project_name + neo4j_database
                 └─ Ingestor.ingest_episode(database=project_database)
```

Every message the bot sees is matched against `projects.yaml`. If
`(guild_id, channel_id)` matches an explicit entry, that project owns
the message. If the channel matches no entry, the message is
**dropped** (logged as `unrouted`) — there is no fallback project,
because cross-project pollution is the whole thing we're protecting
against.

Routing is by `(guild, channel)` pair, not by guild alone, so the same
Discord server can host multiple projects in different channels.

## Why one process and not many

Discord allows exactly one gateway connection per bot token. Caspar is
one bot, so the bot is one process. Multi-project isolation has to
happen *inside* the process — it can't be solved by spinning up more
bots. (The alternative is creating one bot account per project in the
Discord developer portal, and we explicitly chose not to.)

The graph-side isolation comes from Neo4j Enterprise multi-database
(see `docs/neo4j-setup.md`). Each project's claims, episodes,
entities, and SUPERSEDES edges live in their own database — a single
malformed cypher query can't accidentally read or write across
projects.

## projects.yaml

Lives at `product/discord_demo/projects.yaml`. Checked in. Channel
and guild IDs aren't secret (any guild member can see them with
Developer Mode on); only the bot token is, and that lives in `.env`.

Schema:

```yaml
projects:
  <project_name>:
    neo4j_database: <db_name>          # must exist in Neo4j (CREATE DATABASE)
    guilds: [ "<guild_id>", ... ]      # strings — Discord IDs are 64-bit
    channels: [ "<channel_id>", ... ]  # strings; empty list = all channels in the guilds
    repo_manifest: <path or null>      # source-of-truth ingest manifest
    notes: <free-form>
```

Constraints enforced by the loader (to be implemented in the bot
refactor):

1. Every `(guild, channel)` pair maps to **at most one** project.
   Overlapping entries fail loudly at startup — fix the yaml, don't
   pick "first match."
2. Every `neo4j_database` must already exist in Neo4j. The bot
   doesn't auto-create databases — that's an explicit cypher-shell
   step (see `docs/neo4j-setup.md`).
3. `repo_manifest` is optional. When set, the GitHub Action in the
   project's repo posts to a webhook that ingests the listed files
   under `source="<project>_repo"`.

## Adding a new project

1. **Create the database** in Neo4j Enterprise:

   ```cypher
   :use system
   CREATE DATABASE <project_name> IF NOT EXISTS;
   ```

2. **Get the Discord IDs.** In Discord with Developer Mode on:
   - Right-click the server → Copy Server ID.
   - Right-click each channel the bot should listen in → Copy
     Channel ID.

3. **Invite Caspar to the server** with at least these channel
   permissions: `View Channel`, `Read Message History`, `Send
   Messages`, `Embed Links`. If ambient mode is desired, enable the
   Message Content Intent in the Discord developer portal (it's a
   global toggle, not per-server).

4. **Add an entry to `projects.yaml`** under `projects:`. Don't
   duplicate `(guild, channel)` pairs that exist elsewhere.

5. **Restart the bot.** It reads `projects.yaml` once at startup; no
   hot reload yet.

6. (Optional) **Add a `source-of-truth` repo manifest.** See the
   sparkeye repo's `ingest/manifest.yaml` for the format.

## Inspection

`inspect_graph.py --project <name>` opens a session against that
project's database and prints summaries. With no `--project`, it
errors — there is no implicit default. (Refactor pending; current
script reads the default `neo4j` database.)

## Trust tiers and source tags

All chat episodes ingest with `source="discord_chat"`. Source-of-truth
repo episodes ingest with `source="<project>_repo"` (e.g.
`source="sparkeye_repo"`). The bot's alert path is **alert-only** in
both directions:

- Chat says X, repo claim says not-X → alert in the chat channel,
  embed cites the repo file + commit.
- Chat says X, prior chat said not-X → alert as today (the existing
  behaviour).

Hard-block, where repo claims would refuse to be superseded by chat,
is not implemented and is out of scope for the prototype. We can
revisit by giving repo claims a higher prior weight in the structural
rule once we have alert-rate data.

## What lives where

| File | Role |
|------|------|
| `product/discord_demo/projects.yaml` | Routing table. Checked in. |
| `product/discord_demo/.env` | Bot token, Neo4j creds. **Not** checked in. |
| `product/discord_demo/.env.example` | Template for `.env`. |
| `product/discord_demo/docs/neo4j-setup.md` | Server install + database creation. |
| `product/discord_demo/docs/projects.md` | This doc. |

## Why this doc instead of putting it all in README.md

The demo's `README.md` is for "I just cloned this — how do I run
it?" The setup decisions (which Neo4j edition, the developer-license
note, multi-project routing semantics) are heavier and rarely
re-read; they live in `docs/` so the README stays a checklist. This
mirrors how the sparkeye repo splits `README.md` from `PLAN.md`.
