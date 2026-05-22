# Neo4j Setup — Discord Demo (Driftgraph chat-overlay prototype)

This document records the Neo4j installation used by the local discord demo prototype.

## Current state

- **Version:** Neo4j Enterprise 5.x (local Windows install under `v03_local/`)
- **License status:** 30-day evaluation trial accepted 2026-05-02; expires ~2026-06-01
- **Databases in use:** `driftgraph` (conversation memory graph), `sparkeye` (project graph)
- **Bolt port:** 7687 (single process, multi-database)

## Decision required by ~2026-06-01

The 30-day evaluation trial for Neo4j Enterprise was accepted on 2026-05-02 and expires around 2026-06-01. Neo4j Enterprise refuses to start once the trial lapses, which would take down the whole demo (sparkeye-demo bot, `sparkeye` and `driftgraph` databases). A permanent license path must be chosen and executed before that date.

Options:

- **(a) Apply for Neo4j Developer Edition** (https://neo4j.com/developer/dev-edition/) — free for non-commercial use, retains multi-database. **Recommended for the prototype.**
- **(b) Buy a commercial Enterprise license** — only if the demo becomes a paid product.
- **(c) Fall back to per-project Community containers** — separate Neo4j processes on different ports per project. Heavier infra, no multi-database, but free for any use. This is path B from the original design.

### Steps to apply Developer Edition

1. Apply at https://neo4j.com/developer/dev-edition/
2. Download the license file when received.
3. Run `bin/neo4j-admin.bat server license --accept-commercial --license-path <file>` against the existing install.
4. Restart Neo4j.
5. Run `SHOW DATABASES` in cypher-shell and confirm `driftgraph` and `sparkeye` are still online.

## Why Enterprise (and the license)

The discord demo uses two named databases (`driftgraph` and `sparkeye`) simultaneously in a single Neo4j process. Named/multi-database support requires Enterprise (or Developer Edition). Community Edition only supports a single `neo4j` database, which would require either merging both graphs into one namespace (messy) or running two separate Neo4j processes on different ports (path C above).

The 30-day evaluation trial was the fastest way to validate the multi-database architecture before committing to a permanent license model.

## Installation notes

- Neo4j is installed locally under `v03_local/` (gitignored — ~150 MB binary).
- The `neo4j.conf` sets `dbms.default_listen_address=0.0.0.0` so the Discord bot can reach Bolt from inside a local Docker container (or directly from Python).
- Authentication: `neo4j` / local dev password (not committed).

## Changelog

- 2026-05-02 — Neo4j Enterprise 30-day evaluation trial accepted.
- 2026-05-22 — Neo4j license-decision reminder PR opened by scheduled agent.
