"""
v0.3 Neo4j schema (V1-day slice).

Bitemporal event-sourced knowledge graph:

  (:Episode)-[:OBSERVED]->(:Claim)-[:ABOUT]->(:Entity)
                                    -[:HAS_PREDICATE]->(:Predicate)
                                    -[:HAS_OBJECT]->(:Entity)
  (:Claim)-[:SUPERSEDES {p, why}]->(:Claim)

Bitemporal columns on Claim:
  valid_from, valid_to        — world time (when the fact is/was true)
  observed_at, invalidated_at — transaction time (when WE saw it)

Confidence + provenance fields keep the audit trail.

Vector indexes on Claim.subject_emb / predicate_emb / object_emb give us
the recall stage of HippoRAG 2 (claim-level retrieval) without any extra
infra.
"""
from __future__ import annotations

from neo4j import Driver

EMB_DIM = 1024  # mxbai-embed-large (was nomic-embed-text 768; nomic
                # collapsed all single-token inputs to one vector on
                # this Ollama build, merging object-side entities)


# ────────────────────────────────────────────────────────────────────
#  DDL
# ────────────────────────────────────────────────────────────────────

CONSTRAINTS = [
    # Episode is the immutable observation record.
    "CREATE CONSTRAINT ep_id IF NOT EXISTS "
    "FOR (e:Episode) REQUIRE e.episode_id IS UNIQUE",

    # Claim is the bitemporal fact record (immutable: never updated, only
    # superseded).
    "CREATE CONSTRAINT claim_id IF NOT EXISTS "
    "FOR (c:Claim) REQUIRE c.claim_id IS UNIQUE",

    # Entity is canonicalized (one node per resolved entity).
    "CREATE CONSTRAINT entity_id IF NOT EXISTS "
    "FOR (n:Entity) REQUIRE n.entity_id IS UNIQUE",

    # Predicate is canonicalized — online via cosine threshold (V1-day),
    # offline via HDBSCAN (deferred to V1-full).
    "CREATE CONSTRAINT predicate_id IF NOT EXISTS "
    "FOR (p:Predicate) REQUIRE p.predicate_id IS UNIQUE",

    # Meeting is a grouping node — episodes from the same conversation
    # link via :IN_MEETING. Used by the meeting-listener prototype to
    # bound recall to "current meeting only" or "this meeting series."
    "CREATE CONSTRAINT meeting_id IF NOT EXISTS "
    "FOR (m:Meeting) REQUIRE m.meeting_id IS UNIQUE",
]

# Plain-text BTREE-style range/text indexes for fast lookups.
INDEXES = [
    "CREATE INDEX entity_canonical IF NOT EXISTS "
    "FOR (n:Entity) ON (n.canonical)",
    "CREATE INDEX predicate_canonical IF NOT EXISTS "
    "FOR (p:Predicate) ON (p.canonical)",
    "CREATE INDEX claim_observed_at IF NOT EXISTS "
    "FOR (c:Claim) ON (c.observed_at)",
    "CREATE INDEX claim_invalidated IF NOT EXISTS "
    "FOR (c:Claim) ON (c.invalidated_at)",
    # Externally-meaningful per-source identifier (commit SHA, PR
    # number, ticket id). Prefix-match-friendly for domain adapters.
    "CREATE INDEX episode_source_id IF NOT EXISTS "
    "FOR (e:Episode) ON (e.source_id)",
    # Source label (kernel_commit, teams_meeting, github_commit, ...)
    # — used for cross-source contradiction queries and per-source stats.
    "CREATE INDEX episode_source IF NOT EXISTS "
    "FOR (e:Episode) ON (e.source)",
    # Meeting metadata indexes for the meeting-listener prototype.
    "CREATE INDEX meeting_started_at IF NOT EXISTS "
    "FOR (m:Meeting) ON (m.started_at)",
    "CREATE INDEX meeting_kind IF NOT EXISTS "
    "FOR (m:Meeting) ON (m.kind)",
]

VECTOR_INDEXES = [
    # Claim subject embedding — used by HippoRAG recall.
    f"""CREATE VECTOR INDEX claim_subject_vec IF NOT EXISTS
        FOR (c:Claim) ON c.subject_emb
        OPTIONS {{ indexConfig: {{
            `vector.dimensions`: {EMB_DIM},
            `vector.similarity_function`: 'cosine'
        }} }}""",

    # Episode full-text embedding — used by episode-level conflict gate
    # (revert/supersession detection across paraphrased descriptions).
    f"""CREATE VECTOR INDEX episode_text_vec IF NOT EXISTS
        FOR (e:Episode) ON e.text_emb
        OPTIONS {{ indexConfig: {{
            `vector.dimensions`: {EMB_DIM},
            `vector.similarity_function`: 'cosine'
        }} }}""",

    # Predicate canonical embedding — used by online predicate
    # canonicalization on ingest.
    f"""CREATE VECTOR INDEX predicate_canon_vec IF NOT EXISTS
        FOR (p:Predicate) ON p.emb
        OPTIONS {{ indexConfig: {{
            `vector.dimensions`: {EMB_DIM},
            `vector.similarity_function`: 'cosine'
        }} }}""",

    # Entity canonical embedding — used by online ER on ingest.
    f"""CREATE VECTOR INDEX entity_canon_vec IF NOT EXISTS
        FOR (n:Entity) ON n.emb
        OPTIONS {{ indexConfig: {{
            `vector.dimensions`: {EMB_DIM},
            `vector.similarity_function`: 'cosine'
        }} }}""",

    # Phase 14 — edge rationale embeddings. Each :SUPERSEDES,
    # :BECAUSE_OF, and :CONSIDERED edge can carry a `rationale_emb`
    # vector property; these indexes power /rationale-search and
    # the chain-of-thought enrichment in alert embeds.
    f"""CREATE VECTOR INDEX supersedes_rationale_vec IF NOT EXISTS
        FOR ()-[r:SUPERSEDES]-() ON r.rationale_emb
        OPTIONS {{ indexConfig: {{
            `vector.dimensions`: {EMB_DIM},
            `vector.similarity_function`: 'cosine'
        }} }}""",

    f"""CREATE VECTOR INDEX because_of_rationale_vec IF NOT EXISTS
        FOR ()-[r:BECAUSE_OF]-() ON r.rationale_emb
        OPTIONS {{ indexConfig: {{
            `vector.dimensions`: {EMB_DIM},
            `vector.similarity_function`: 'cosine'
        }} }}""",

    f"""CREATE VECTOR INDEX considered_rationale_vec IF NOT EXISTS
        FOR ()-[r:CONSIDERED]-() ON r.rationale_emb
        OPTIONS {{ indexConfig: {{
            `vector.dimensions`: {EMB_DIM},
            `vector.similarity_function`: 'cosine'
        }} }}""",
]


def init_schema(drv: Driver, database: str | None = None) -> None:
    """Apply all DDL idempotently. ``database`` selects which Neo4j
    database (Enterprise multi-DB) to apply DDL into; None uses the
    driver's home database (Community-compatible)."""
    with drv.session(database=database) as s:
        for stmt in CONSTRAINTS + INDEXES + VECTOR_INDEXES:
            s.run(stmt)


# ────────────────────────────────────────────────────────────────────
#  Conventions for speaker entities and meeting nodes
# ────────────────────────────────────────────────────────────────────
#
# Speakers (people contributing to conversations) are first-class
# Entity nodes with `source = "speaker"` so they're queryable as a
# distinct class. Speaker entity_id should be the stable email /
# SSO id (e.g. "alice@lumen") so cross-meeting and cross-source
# claims attributed to the same person canonicalize.
#
# When a speaker makes an utterance / posts a chat / writes a doc /
# commits, the resulting Claim's subject is the speaker entity, and
# the claim's predicate is "stated" (canonical). The OBJECT of the
# claim is the assertion content (e.g. "p99 < 250ms").
#
# Meetings are grouping nodes. Every Episode produced by ingesting
# a meeting utterance carries `metadata.meeting_id` AND has an
# IN_MEETING relationship to its parent :Meeting node, so:
#
#   MATCH (m:Meeting {meeting_id: $id})<-[:IN_MEETING]-(ep:Episode)
#         -[:OBSERVED]->(c:Claim)-[:ABOUT]->(speaker:Entity)
#   ...
#
# returns every utterance + claim + speaker for that meeting in one
# query.

SPEAKER_SOURCE = "speaker"
STATED_PREDICATE = "stated"


CREATE_MEETING = """
MERGE (m:Meeting {meeting_id: $meeting_id})
ON CREATE SET m.title = $title,
              m.kind = $kind,
              m.started_at = $started_at,
              m.ended_at = $ended_at,
              m.participants = $participants,
              m.metadata = $metadata
"""

LINK_EPISODE_TO_MEETING = """
MATCH (m:Meeting {meeting_id: $meeting_id})
MATCH (ep:Episode {episode_id: $episode_id})
MERGE (ep)-[:IN_MEETING]->(m)
"""


def reset_schema(drv: Driver, database: str | None = None) -> None:
    """Wipe ALL data (nodes + relationships) but keep DDL.

    For eval harness use only — never call in prod."""
    with drv.session(database=database) as s:
        s.run("MATCH (n) DETACH DELETE n")


def drop_all(drv: Driver, database: str | None = None) -> None:
    """Wipe data AND drop all indexes/constraints. Used at start of a
    fresh eval run."""
    with drv.session(database=database) as s:
        s.run("MATCH (n) DETACH DELETE n")
        for row in s.run("SHOW INDEXES YIELD name").data():
            try:
                s.run(f"DROP INDEX {row['name']} IF EXISTS")
            except Exception:
                pass
        for row in s.run("SHOW CONSTRAINTS YIELD name").data():
            try:
                s.run(f"DROP CONSTRAINT {row['name']} IF EXISTS")
            except Exception:
                pass


# ────────────────────────────────────────────────────────────────────
#  Public connection helper
# ────────────────────────────────────────────────────────────────────

DEFAULT_URI = "bolt://localhost:7687"
DEFAULT_AUTH = ("neo4j", "v1daypw_local")


def connect(uri: str = DEFAULT_URI, auth=DEFAULT_AUTH) -> Driver:
    from neo4j import GraphDatabase
    drv = GraphDatabase.driver(uri, auth=auth)
    drv.verify_connectivity()
    return drv
