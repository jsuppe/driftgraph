# Neo4j setup for the Driftgraph Discord demo

This is the source-of-truth doc for how Neo4j is run for the
prototype. The bot (`driftgraph_bot.py`) and its sibling tools assume
the layout described here. If you change the install location, port,
edition, or password, update this doc and `.env.example` together.

## Current state (as of 2026-05-02, installed and running)

- **Edition:** Neo4j **Enterprise 5.26.25** (latest 5.26 LTS patch).
  Required because multi-database support is Enterprise-only, and
  we want one database per project (sparkeye, future projects, …)
  inside a single server. See `docs/projects.md`.
- **Install path:**
  `<win-home>\Downloads\grag\v03_local\neo4j-enterprise-5.26.25\`.
  Installed via the steps below — keep this path stable; the bot's
  setup scripts assume it.
- **Old Community install:**
  `<win-home>\Downloads\grag\v03_local\neo4j-community-5.26.0\`
  is still on disk but has never been started and has no data. It's
  ignored. Delete the directory if you want the disk back.
- **Bolt URI:** `bolt://localhost:7687`.
- **HTTP / Browser URI:** `http://localhost:7474`.
- **Initial password:** `v1daypw_local`. Set via
  `bin\neo4j-admin.bat dbms set-initial-password v1daypw_local`.
- **Databases provisioned:** `system` (built-in), `neo4j` (default,
  unused by the demo), `driftgraph` (catch-all project), `sparkeye`
  (the SparkEye project). Schema is bootstrapped lazily on first
  ingest via `init_schema(drv, database=<name>)`.
- **Process model:** run in a foreground PowerShell window during
  development (`bin\neo4j.bat console`). No Windows service install
  yet — see *Running as a Windows service* if you want one.
- **License status:** 30-day Enterprise evaluation trial, accepted
  via `neo4j-admin server license --accept-evaluation`. The
  `licenses\ACCEPT_LICENSE_AGREEMENT` file records this. **The trial
  expires 30 days from install** (so by ~2026-06-01 from this
  install). Before that runs out, either: (a) get a Neo4j Developer
  Edition license at <https://neo4j.com/developer/dev-edition/> for
  free non-commercial use and re-accept; (b) buy a commercial
  license; or (c) export the data and fall back to per-project
  Community containers (path B from the original design — extra
  ports, separate processes). This is the one calendar item to put
  on the radar.
- **Backups:** none yet. The data lives at
  `<install>\data\` and disappears if you delete the install
  directory. Don't put production data here.

## Why Enterprise (and the license)

Neo4j Community supports exactly one user database called `neo4j`.
Enterprise supports many. The Discord bot routes incoming messages
to a per-project database (see `docs/projects.md`), so we need
Enterprise.

Neo4j ships under a dual license. The relevant option for this
project is the **Neo4j Developer License**: free for personal use,
non-commercial development, evaluation, and education. Read it at
<https://neo4j.com/terms/developer/> before installing — if you
plan to use this for paid commercial work later, you'll need to
upgrade to the commercial license. For the chat-demo prototype, the
Developer License covers it.

## Install — Neo4j Enterprise 5.26 on Windows

These steps assume PowerShell. Java 21 is bundled with the Neo4j zip,
so no separate JDK install is needed.

1. **Download.** Open
   <https://neo4j.com/deployment-center/?serverPath=true> in a
   browser, pick *Neo4j Enterprise* and version *5.26 LTS*, accept
   the Developer License when prompted, and download the
   `neo4j-enterprise-5.26.x-windows.zip`. (Direct deep links break
   when Neo4j updates the patch version, so use the deployment
   center.)

2. **Extract.** Unzip the archive into
   `<win-home>\Downloads\grag\v03_local\` so the result is
   `v03_local\neo4j-enterprise-5.26.x\bin\neo4j.bat`. Replace `5.26.x`
   below with the actual patch version you downloaded.

3. **Set initial password.** From the extracted directory:

   ```powershell
   cd <win-home>\Downloads\grag\v03_local\neo4j-enterprise-5.26.x
   .\bin\neo4j-admin.bat dbms set-initial-password v1daypw_local
   ```

   This must be done before the first start, or the password is
   randomized.

4. **Accept the license at the CLI.** Enterprise requires explicit
   per-install acceptance even if you accepted the click-through on
   the download page:

   ```powershell
   .\bin\neo4j-admin.bat server license --accept-evaluation
   ```

   The `--accept-evaluation` flag is correct for the Developer
   License path. If you have a real Enterprise license file, use
   `--accept-commercial` and `--license-path <file>` per Neo4j's
   docs.

5. **Edit `conf\neo4j.conf` if you want to change defaults.** The
   demo works with stock config. Two settings worth knowing about:

   - `server.bolt.listen_address=:7687` — Bolt port. Leave as default.
   - `server.memory.heap.max_size=2g` — uncomment if you have <16 GB
     RAM. Default tries to grab a lot.

6. **First start (foreground).**

   ```powershell
   .\bin\neo4j.bat console
   ```

   Wait for `Started.` Then in another terminal:

   ```powershell
   Test-NetConnection localhost -Port 7687
   ```

   should succeed. Open <http://localhost:7474> in a browser and log
   in as `neo4j` / `v1daypw_local`.

7. **Stop.** `Ctrl-C` in the console window. (`bin\neo4j.bat stop`
   also works.)

## Create the per-project databases

Once the server is running, open a cypher-shell in another terminal:

```powershell
cd <win-home>\Downloads\grag\v03_local\neo4j-enterprise-5.26.x
.\bin\cypher-shell.bat -u neo4j -p v1daypw_local
```

Then create one database per project:

```cypher
:use system

CREATE DATABASE driftgraph IF NOT EXISTS;
CREATE DATABASE sparkeye   IF NOT EXISTS;

SHOW DATABASES;
```

`SHOW DATABASES` should list `system`, `neo4j`, `driftgraph`, and
`sparkeye` with status `online`. The default `neo4j` database is
unused by the demo but Enterprise always provisions it; leave it
alone.

The demo's per-project schema (constraints, indexes, vector indexes)
gets created on first ingest by `init_schema(drv)` in
`experiments/v03/schema.py` — no manual DDL needed beyond
`CREATE DATABASE`.

## Plugins

The bot itself doesn't need any plugins. The demo path uses only
stock Neo4j vector indexes (`CREATE VECTOR INDEX …`) which are core
since 5.13.

The v0.3 retrieval / HippoRAG code path *does* need the **Graph Data
Science** (GDS) plugin for Personalized PageRank. If you plan to run
`smoke_retrieve.py` or anything in `experiments/v03/retrieve.py`
against the Enterprise install:

1. Download the GDS Enterprise jar matching Neo4j 5.26 from
   <https://neo4j.com/deployment-center/?gds=true>.
2. Drop the jar into `<install>\plugins\`.
3. Append to `conf\neo4j.conf`:

   ```
   dbms.security.procedures.unrestricted=gds.*
   dbms.security.procedures.allowlist=gds.*
   ```

4. Restart Neo4j.

Skip GDS for the chat-demo path; it isn't on the bot's hot path.

## Bot connection

The bot reads `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` from its
local `.env` (see `.env.example`). The **database name** is *not* in
`.env` — it's per-project, defined in `projects.yaml` (see
`docs/projects.md`). Each `Ingestor` opens sessions with
`drv.session(database=<project_db>)`.

This means:

- One `bolt://` connection (one driver, one TLS handshake).
- One bot process, one Discord token.
- Multiple isolated graphs.

If a project's database is missing or offline, the bot logs
`project=<name> database=<db> not online` on first message in that
channel and skips ingest.

## Running as a Windows service (optional)

For unattended runs, install Neo4j as a service so it auto-starts on
boot:

```powershell
.\bin\neo4j.bat windows-service install
.\bin\neo4j.bat windows-service start
```

`Get-Service neo4j` should now show `Running`. Uninstall with
`windows-service uninstall`.

For the chat demo, `bin\neo4j.bat console` in a foreground window is
fine and easier to inspect.

## Troubleshooting

- **Port 7687 already in use.** Another Neo4j is running (likely the
  Community install at
  `v03_local\neo4j-community-5.26.0\`). Stop it first
  (`Ctrl-C` in its console, or `bin\neo4j.bat stop`).
- **`Authentication failed`.** You started Neo4j before running
  `set-initial-password`. Stop it, delete `data\dbms\auth`, run
  `set-initial-password v1daypw_local`, restart.
- **`No such database <name>`.** Run the `CREATE DATABASE …`
  cypher-shell step above.
- **Driver hangs on connect.** Check Windows Defender / firewall —
  loopback Bolt usually works fine but corporate AV sometimes
  blocks `:7687`. Test with
  `Test-NetConnection localhost -Port 7687`.
- **Out of heap on first big ingest.** Set
  `server.memory.heap.max_size=4g` in `conf\neo4j.conf` and restart.
