"""
v0.3 substrate schema, AGE port.

Bitemporal event-sourced knowledge graph (same shape as the original
Neo4j model):

  (:Episode)-[:OBSERVED]->(:Claim)-[:ABOUT]->(:Entity)
                                    -[:HAS_PREDICATE]->(:Predicate)
                                    -[:HAS_OBJECT]->(:Entity)
  (:Claim)-[:SUPERSEDES {p, why, rationale_emb}]->(:Claim)
  (:Claim)-[:BECAUSE_OF {rationale_emb}]->(:Claim)
  (:Claim)-[:CONSIDERED {rationale_emb}]->(:Claim)
  (:Claim)-[:CHAIN_LINK]->(:Claim)   # shadow edge of the above three,
                                     # written at ingest so /why can walk
                                     # them as a single rel-type (AGE
                                     # doesn't support [:A|B*..] alternation)

Bitemporal columns on Claim:
  valid_from, valid_to        — world time (when the fact is/was true)
  observed_at, invalidated_at — transaction time (when WE saw it)

Multi-tenancy maps onto **Postgres schemas + AGE graphs** rather than
Neo4j Enterprise multi-database. One ``create_graph('sparkeye')`` call
creates schema ``sparkeye`` and AGE registers it as a graph; all
vertex/edge tables for that graph live inside the schema. The
application sets ``search_path`` per request to route a transaction
to a project's schema; ROLE-per-project isolation can be layered on
via ``create_project_role()`` (called once during onboarding).

Vector recall (HippoRAG, predicate/entity canonicalization, edge
rationale search) was provided by Neo4j's vector indexes on node and
relationship properties. AGE 1.5 has no equivalent, so we keep
embeddings in **pgvector side tables** — one per (label, property)
pair. Each side table holds ``(id BIGINT PRIMARY KEY, emb vector(N))``
where ``id`` is the AGE vertex_id or edge_id; ingestion writes both
the graph and the side table in the same transaction.

Constraints (uniqueness on ``episode_id``, ``claim_id``, etc.) were
provided by Neo4j's CREATE CONSTRAINT. AGE has no constraint primitive,
so we either:
  (a) enforce uniqueness at the application layer via MERGE patterns
      (already the case for Entity / Predicate / Claim today), or
  (b) add a Postgres UNIQUE INDEX on the JSONB property of the label
      table — done in ``add_uniqueness_indexes()`` once the label
      tables exist (label tables are created lazily on first insert).
"""
from __future__ import annotations

import logging
import os
from typing import Optional

from .age_session import Driver, GraphDatabase

log = logging.getLogger("v03.schema")

# Hybrid embedder dims (2026-05-26). See embed.py for the rationale:
# short text (entities, predicates, claim subjects) goes through
# mxbai-embed-large (1024-d); long text (episode bodies, rationales)
# through nomic-embed-text (768-d). EMB_DIM stays as the episode dim
# for back-compat with sdr_gate and tests that don't distinguish.
ENTITY_EMB_DIM = 1024   # mxbai-embed-large — entity/predicate/claim-subject
EPISODE_EMB_DIM = 768   # nomic-embed-text — episode text + rationales
EMB_DIM = EPISODE_EMB_DIM

# ────────────────────────────────────────────────────────────────────
#  pgvector side tables (replaces Neo4j VECTOR INDEX)
# ────────────────────────────────────────────────────────────────────
#
# One entry per (label_or_rel, prop) pair. ``side_table`` is the
# physical Postgres table name inside the project's schema;
# ``key_col`` is BIGINT and links to AGE's vertex_id / edge_id.
#
# Naming matches the original Neo4j index names so the mental model
# is preserved across the migration.

SIDE_TABLES: list[dict] = [
    # Claim subject embedding — HippoRAG recall + ER candidate gen.
    # Short text → mxbai 1024-d.
    {"name": "claim_subject_emb",  "key": "vertex_id", "dims": ENTITY_EMB_DIM,
     "comment": "Claim.subject_emb — HippoRAG vector recall stage."},
    # Episode full-text — episode-level conflict gate / supersession
    # detection across paraphrased descriptions. Long text → nomic 768-d.
    {"name": "episode_text_emb",   "key": "vertex_id", "dims": EPISODE_EMB_DIM,
     "comment": "Episode.text_emb — full-episode similarity gate."},
    # Predicate canonical — online predicate canonicalization on ingest.
    # Short text → mxbai 1024-d.
    {"name": "predicate_canon_emb", "key": "vertex_id", "dims": ENTITY_EMB_DIM,
     "comment": "Predicate.emb — online canonicalization at ingest."},
    # Entity canonical — online entity resolution on ingest.
    # Short text → mxbai 1024-d.
    {"name": "entity_canon_emb",   "key": "vertex_id", "dims": ENTITY_EMB_DIM,
     "comment": "Entity.emb — online ER at ingest."},

    # Phase 14 — edge rationale embeddings, one side table per
    # rel-type. Powers /rationale-search and alert enrichment.
    # Mid-length text → nomic 768-d (consistent with episode_text_emb,
    # which the rationale-search UI cross-references).
    {"name": "supersedes_rationale_emb", "key": "edge_id", "dims": EPISODE_EMB_DIM,
     "comment": "SUPERSEDES.rationale_emb — /rationale-search + alert enrich."},
    {"name": "because_of_rationale_emb", "key": "edge_id", "dims": EPISODE_EMB_DIM,
     "comment": "BECAUSE_OF.rationale_emb — /rationale-search."},
    {"name": "considered_rationale_emb", "key": "edge_id", "dims": EPISODE_EMB_DIM,
     "comment": "CONSIDERED.rationale_emb — /rationale-search."},
]


def _side_table_ddl(schema: str, entry: dict) -> list[str]:
    name = entry["name"]
    key = entry["key"]
    dims = entry["dims"]
    return [
        f'CREATE TABLE IF NOT EXISTS "{schema}".{name} (\n'
        f"    {key} BIGINT PRIMARY KEY,\n"
        f"    emb vector({dims}) NOT NULL\n"
        f")",
        # HNSW with cosine ops; m + ef_construction are defaults.
        # We index by cosine distance (<=>) so retrieval uses
        # ``ORDER BY emb <=> query_vec LIMIT k``.
        f"CREATE INDEX IF NOT EXISTS {name}_hnsw "
        f'ON "{schema}".{name} USING hnsw (emb vector_cosine_ops)',
    ]


# ────────────────────────────────────────────────────────────────────
#  Conventions for speaker entities and meeting nodes (unchanged from
#  the Neo4j model — these are application-layer conventions, not DDL)
# ────────────────────────────────────────────────────────────────────

SPEAKER_SOURCE = "speaker"
STATED_PREDICATE = "stated"


# Meeting upsert. AGE has no MERGE ... ON CREATE SET, so callers use
# CREATE_MEETING_PROBE to check first, then CREATE_MEETING_INSERT to
# write when absent. The meeting-listener prototype owns the wiring
# (not eval-critical, kept here so the data model stays one file).
CREATE_MEETING_PROBE = """
MATCH (m:Meeting {meeting_id: $meeting_id})
RETURN m AS meeting
"""

CREATE_MEETING_INSERT = """
CREATE (m:Meeting {
    meeting_id: $meeting_id,
    title: $title,
    kind: $kind,
    started_at: $started_at,
    ended_at: $ended_at,
    participants: $participants,
    metadata: $metadata
})
RETURN m AS meeting
"""

LINK_EPISODE_TO_MEETING = """
MATCH (m:Meeting {meeting_id: $meeting_id})
MATCH (ep:Episode {episode_id: $episode_id})
MERGE (ep)-[:IN_MEETING]->(m)
"""


# ────────────────────────────────────────────────────────────────────
#  Public connection helper
# ────────────────────────────────────────────────────────────────────

# Back-compat shims so the older discord_demo / backfill scripts that
# imported `DEFAULT_URI` / `DEFAULT_AUTH` keep loading. They are no
# longer used to derive a DSN — DRIFTGRAPH_DB_URL is. New code should
# not import these.
DEFAULT_URI = "postgresql://driftgraph@localhost:5433/driftgraph"
DEFAULT_AUTH = ("driftgraph", "")


def connect(
    dsn: Optional[str] = None,
    *,
    uri: Optional[str] = None,
    auth: Optional[tuple[str, str]] = None,
) -> Driver:
    """Return an age_session.Driver. ``dsn`` defaults to the
    ``DRIFTGRAPH_DB_URL`` env var (see docker/README.md).

    The legacy ``uri=`` and ``auth=`` kwargs are accepted but ignored
    so old call sites in product/discord_demo/ keep working until they
    can be migrated explicitly.
    """
    if uri is not None or auth is not None:
        log.warning(
            "connect() called with legacy uri=/auth= kwargs — ignored. "
            "Set DRIFTGRAPH_DB_URL to point at the AGE substrate."
        )
    url = dsn or os.environ.get("DRIFTGRAPH_DB_URL")
    if not url:
        raise RuntimeError(
            "Set DRIFTGRAPH_DB_URL=postgresql://driftgraph:<pw>@host:5433/driftgraph "
            "or pass dsn= explicitly."
        )
    drv = GraphDatabase.driver(url)
    drv.verify_connectivity()
    return drv


# ────────────────────────────────────────────────────────────────────
#  Project lifecycle (AGE graph + schema + side tables)
# ────────────────────────────────────────────────────────────────────

def graph_exists(drv: Driver, project: str) -> bool:
    """True if AGE knows about a graph by that name."""
    with drv.session(graph=project) as s:
        with s._conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM ag_catalog.ag_graph WHERE name = %s", (project,)
            )
            return cur.fetchone() is not None


def init_schema(drv: Driver, project: str = None, *, database: str = None) -> None:  # type: ignore[assignment]
    """Create the AGE graph (Postgres schema by the same name) + all
    pgvector side tables for that project. Idempotent.

    The legacy keyword ``database=`` is accepted for back-compat with
    older Discord-demo call sites; new code should use the positional
    ``project`` arg.
    """
    project = project or database
    if not project:
        raise TypeError("init_schema requires a project name")
    with drv.session(graph=project) as s:
        with s._conn.cursor() as cur:
            # 1. AGE graph (creates a same-named Postgres schema). The
            #    create_graph proc errors if the graph already exists,
            #    so check first.
            cur.execute(
                "SELECT 1 FROM ag_catalog.ag_graph WHERE name = %s", (project,)
            )
            if cur.fetchone() is None:
                cur.execute("SELECT ag_catalog.create_graph(%s)", (project,))
                log.info("created AGE graph %s", project)
            # 2. pgvector side tables inside that schema.
            for entry in SIDE_TABLES:
                for stmt in _side_table_ddl(project, entry):
                    cur.execute(stmt)
            s._conn.commit()


def drop_all(drv: Driver, project: str = None, *, database: str = None) -> None:  # type: ignore[assignment]
    """Drop the AGE graph (and its schema) for a project.

    Cascades to: every label table, every edge table, every side table,
    every index. After this, ``init_schema(drv, project)`` will recreate
    a clean substrate.

    Accepts legacy ``database=`` kwarg for back-compat.
    """
    project = project or database
    if not project:
        raise TypeError("drop_all requires a project name")
    with drv.session(graph=project) as s:
        with s._conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM ag_catalog.ag_graph WHERE name = %s", (project,)
            )
            if cur.fetchone() is not None:
                cur.execute(
                    "SELECT ag_catalog.drop_graph(%s, true)", (project,)
                )
                log.info("dropped AGE graph %s", project)
            # Belt-and-braces: if schema lingers (e.g. user added their
            # own tables), drop it too.
            cur.execute(f'DROP SCHEMA IF EXISTS "{project}" CASCADE')
            s._conn.commit()


def reset_schema(drv: Driver, project: str) -> None:
    """Drop + recreate from scratch. Eval-harness convenience; never
    call in prod."""
    drop_all(drv, project)
    init_schema(drv, project)


# ────────────────────────────────────────────────────────────────────
#  ROLE-per-project isolation (called once during project onboarding)
# ────────────────────────────────────────────────────────────────────

def create_project_role(
    drv: Driver,
    project: str,
    *,
    granted_to: str = "driftgraph",
) -> None:
    """Create a Postgres role for the project and grant ownership of
    its schema. The application connects as ``granted_to`` (a master
    role with the project role granted to it) and issues
    ``SET ROLE <project>_role`` to act as the tenant.

    Idempotent — checks pg_roles first.
    """
    role = f"{project}_role"
    with drv.session(graph=project) as s:
        with s._conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)
            )
            if cur.fetchone() is None:
                cur.execute(f'CREATE ROLE "{role}" NOLOGIN')
                log.info("created role %s", role)
            cur.execute(f'GRANT "{role}" TO "{granted_to}"')
            # Owns the schema; pgvector side tables created inside
            # will inherit ownership.
            cur.execute(
                f'ALTER SCHEMA "{project}" OWNER TO "{role}"'
            )
            cur.execute(
                f'GRANT USAGE, CREATE ON SCHEMA "{project}" '
                f'TO "{role}"'
            )
            s._conn.commit()
