# Neo4j → AGE migration audit

Recorded 2026-05-25 against AGE 1.5.0 / Postgres 16.14 (live on <linux-host>:5433).
Probed via the AGE feature script in
`sdr-benchmark/experiments/v03/docker/init/` companion smoke SQL.

## What works in AGE without changes

| Cypher feature | Status | Notes |
|---|---|---|
| `MATCH` / `OPTIONAL MATCH` / `MERGE` / `CREATE` | ✓ | Plus `SET`, `REMOVE`, `DELETE` |
| `WITH ... WHERE` chaining | ✓ | Standard reduce/filter |
| `RETURN` with aliasing | ✓ | Must declare column types `(x agtype, ...)` in wrapper |
| `UNWIND` | ✓ | |
| `ORDER BY` / `LIMIT` / `SKIP` | ✓ | |
| `coalesce()` | ✓ | |
| String fns: `toLower`, `size`, `substring` | ✓ | |
| Path fns: `length(path)`, `nodes(path)` | ✓ | |
| `timestamp()` | ✓ | |
| Single-rel variable-length: `[:LINK*0..10]` | ✓ | Critical for `chains.py` walk_why / walk_depends_on |
| Constraints: `CREATE CONSTRAINT ... UNIQUE` | ✓ | Translates to UNIQUE index on AGE's JSONB property column |
| Range indexes on properties | ✓ | Via Postgres B-tree on JSONB expression |

## What doesn't work in AGE — confirmed gaps

| Feature | Status | Production use | Workaround |
|---|---|---|---|
| `db.index.vector.queryNodes('idx', k, $emb)` | ✗ | 9 call sites across ingest.py, retrieve.py, chains.py, aboutness.py, answer.py, relevance.py | **pgvector side table.** For each `:Label.embedding`-style index, create a Postgres table `<schema>.<label>_emb (vertex_id BIGINT PRIMARY KEY, emb vector(1024))` with HNSW index. Adapter joins back to AGE vertex on `vertex_id`. |
| `db.index.vector.queryRelationships('idx', k, $emb)` | ✗ | 3 call sites in `chains.py` (Phase 14 rationale embeddings on SUPERSEDES/BECAUSE_OF/CONSIDERED) | Same pattern, edge variant: `<schema>.<rel>_emb (edge_id BIGINT PRIMARY KEY, emb vector(1024))`. AGE exposes edge id via the `_ag_label_edge` table. |
| `gds.pageRank.stream(graph, {sourceNodes: ...})` | ✗ | 1 call site in `retrieve.py` HippoRAG 2 retrieval | **Client-side networkx PPR.** Pull the candidate subgraph (vector recall + 1-hop expansion) via AGE Cypher; build `networkx.DiGraph`; `nx.pagerank(g, personalization={node: 1.0 for node in seeds})`. <10ms for Driftgraph-scale subgraphs. |
| `gds.graph.project.cypher` / `gds.graph.drop` / `gds.util.asNode` | ✗ | retrieve.py — disappear with the PR move | Removed entirely; networkx works in-memory. |
| `CREATE VECTOR INDEX` | ✗ | 7 in schema.py + 1 in smoke_neo4j.py + Phase-14 edge-property indexes | Replaced by pgvector HNSW on side tables (above). |
| **Alternation in variable-length paths**: `[:A\|B*1..5]` | ✗ | **1 call site** in `chains.py:66` (`walk_why` — the `/why` slash command) | Run two queries (one per rel-type), merge in Python. Adds ~10 lines. |
| **Pattern comprehensions** `[(n)-[:R]->(m) \| m.prop]` | ✗ | 4 call sites in `warrants_endpoint.py` (lines 599-600, 663-664 — `because_of_targets`, `n_invalidated_parents`) | Rewrite as a subquery using `collect()` after a MATCH, or compute client-side after pulling rows. ~20 lines diff. |
| **Map projections** `n {.prop1, .prop2}` | ✗ | **none found** | not needed |
| **Subqueries** `CALL { ... }` | ✗ | **none found** | not needed |

## What's used but doesn't have a single-call equivalent

| Pattern | Use | Approach |
|---|---|---|
| Multi-database isolation (`USE driftgraph`, `USE sparkeye`) | Phase 8 routing in `product/discord_demo/projects.py` | **Postgres schemas.** One schema per project: `CREATE SCHEMA sparkeye`. Router sets `search_path` per request: `SET search_path TO sparkeye, ag_catalog, public`. AGE's `create_graph('sparkeye')` puts the graph's underlying tables inside that schema. |
| `bolt://localhost:7687` connection string | All Driftgraph clients | `postgresql://driftgraph:<pw>@<linux-host>:5433/driftgraph` via psycopg. |
| Bolt parameter binding `$param` | Every call site | AGE: `cypher('graph', $$ MATCH ... WHERE p = $name $$, $1) AS (...)` with `$1` being a JSONB parameter map. Adapter hides this. |

## Porting strategy

Two layers of work:

1. **`age_session.py` adapter module** (~150 lines, new file in `experiments/v03/`):
   - `AGESession.run(cypher, **params)` — wraps each query in
     `SELECT * FROM cypher('<graph>', $$ {cypher} $$, $1) AS (...)`,
     binds params via JSONB, parses agtype results.
   - `AGESession.vec_query(label, emb, k)` — runs the pgvector side-table query and returns vertex IDs.
   - `AGESession.pagerank(node_query, edge_query, sources)` — extracts subgraph, runs `networkx.pagerank`, returns ranked node IDs.
   - Mimics `neo4j.Session`'s API so most call sites need only `from age_session import GraphDatabase` instead of `from neo4j import GraphDatabase`.

2. **Per-file Cypher updates** — once the adapter exists, most files
   need only signature changes + wrapping query strings in `cypher(...)`.
   Files in order of effort:

   - **schema.py** (37 Cypher refs) — biggest restructure. Replace `CREATE VECTOR INDEX` with pgvector side tables. ~200 LOC rewrite.
   - **ingest.py** (92 Cypher refs) — huge file but most queries are straight `MERGE`/`MATCH`/`CREATE`. Bulk-mechanical. ~150 LOC diff.
   - **retrieve.py** (34 Cypher refs) — the only real algorithmic change (PPR → networkx). ~100 LOC diff.
   - **queries.py** (40 Cypher refs) — read-only utility queries, mostly mechanical. ~80 LOC diff.
   - **chains.py** (23 Cypher refs, lives in product/discord_demo/) — the **alternation gap** lives here. Two queries instead of one for walk_why; ~30 LOC diff.
   - **warrants_endpoint.py** (19 Cypher refs) — the **pattern-comprehension gap** lives here. ~40 LOC diff.
   - **kernel_adapter.py**, **structured_judge.py**, **sdr_gate.py**, **conflict.py** — minor.
   - **gap_detector.py**, **quality.py**, **aboutness.py**, **answer.py**, **relevance.py**, **decide.py**, **wizard.py** — mostly mechanical.

## Updated effort estimate

| Task | Original est. | Refined est. |
|---|---|---|
| #16 schema.py + ingest.py | half-day | **1 day** (schema rewrite is bigger than I thought) |
| #17 retrieve.py | half-day | half-day (still right) |
| #18 queries + kernel_adapter + judge + gate | half-day | half-day |
| #20 Discord-demo consumer | full day | **1.5 days** (chains.py + warrants_endpoint.py have the two gap workarounds + 9k LOC bot to thread search_path through) |
| New: write `age_session.py` adapter | — | half-day |
| #19 validation against V1 kernel eval | half-day | half-day |
| #21 cleanup + merge | half-day | half-day |

**Revised total: 4.5-5 days** focused work (was 3-4 in the original plan).

## Decisions worth surfacing

- **`/why` workaround:** two queries + Python merge is cleanest. Alternative would be to add a generic `:CHAIN_LINK` shadow label to every SUPERSEDES/BECAUSE_OF/CONSIDERED edge at ingest time, then walk by that single label. Adds storage and a write-path complication; not worth it for one call site.
- **Pattern-comprehension workaround:** rewriting the warrant lookup as a CTE-with-COLLECT is straightforward but verbose. An adapter helper `collect_neighbors(claim_id, rel_type)` returning a list could keep call sites readable.
- **Multi-tenant schema-per-project:** the cleanest semantic match for Neo4j Enterprise multi-database. Question is whether we want one Postgres user per schema (stronger isolation) or one shared `driftgraph` user with `search_path`. Recommendation: one shared user for now, revisit if tenant isolation requirements harden.
