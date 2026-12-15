# Driftgraph substrate — Postgres + AGE + pgvector

This directory contains the Docker setup for the Driftgraph runtime
substrate (replacing the Neo4j Enterprise installation used through
2026-05).

- **Postgres 16** as the storage engine
- **Apache AGE 1.5** as the openCypher graph layer
- **pgvector** for HNSW vector similarity search

Multi-tenant model: each Driftgraph project gets its own Postgres
schema (e.g. `sparkeye`, `driftgraph`), replacing the Neo4j Enterprise
multi-database feature. The substrate runs as a single Postgres
instance; the router (`product/discord_demo/projects.py`) sets
`search_path` per project per request.

## Deploy on <linux-host>

```bash
# from the Windows host
scp -r sdr-benchmark/experiments/v03/docker/ <linux-host>:~/driftgraph-substrate/
ssh <linux-host>
cd ~/driftgraph-substrate
cp .env.example .env
$EDITOR .env          # set POSTGRES_PASSWORD
docker compose up -d --build
docker compose logs -f postgres   # watch first-boot
```

First build compiles AGE from source (5-10 min). Subsequent builds
are cached.

## Verify from the Windows host

```bash
# install psql if not present
psql 'postgresql://driftgraph:<password>@<linux-host>:5433/driftgraph' <<'SQL'
SET search_path TO ag_catalog, public;
SELECT extname, extversion FROM pg_extension WHERE extname IN ('age', 'vector');
SELECT create_graph('test_graph');
SELECT * FROM cypher('test_graph', $$ CREATE (n:Node {name: 'hello'}) RETURN n $$) AS (n agtype);
SELECT * FROM cypher('test_graph', $$ MATCH (n) RETURN n $$) AS (n agtype);
SELECT drop_graph('test_graph', true);
SQL
```

If all three return rows, the substrate is functioning.

## Connection string

The Driftgraph Python client reads from the `DRIFTGRAPH_DB_URL` env
var. Default for the Windows host → <linux-host>:

```
DRIFTGRAPH_DB_URL=postgresql://driftgraph:<password>@<linux-host>:5433/driftgraph
```

Set this in `product/discord_demo/.env` once the substrate is up.

## Operations

- **Persistent data:** docker named volume `driftgraph-data`. Backup
  with `docker compose exec postgres pg_dumpall -U driftgraph > backup.sql`.
- **Restart:** `docker compose restart postgres` — AGE preload survives.
- **Upgrade AGE:** bump `AGE_REF` in `Dockerfile`, `docker compose
  build --no-cache postgres`, then a pg_dumpall→restore cycle for
  major version jumps.
- **Reset:** `docker compose down -v` (destroys the volume; sparkeye
  can be rebuilt via the Discord bot's `/sync` command, by design).

## Security perimeter

This setup binds Postgres to `0.0.0.0:5432` inside the container, mapped
to host port 5432. The substrate host should only be reachable on the **tailnet**
(`100.x.x.x` Tailscale IP); do not expose port 5432 to the public
internet. The `POSTGRES_PASSWORD` provides authentication once a
connection is established.

For stronger security, add Postgres TLS (server cert + `sslmode=verify-full`
on the client) or wrap the connection in `socat`/`stunnel`. Not done
by default since Tailscale already provides authenticated transport.
