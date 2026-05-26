"""
Drift query helpers (AGE port).

Surfaces the bitemporal supersession topology to callers as plain
Python dicts. Each helper takes an ``age_session.Driver`` and an
optional ``database`` argument that selects the AGE graph / Postgres
schema for the project.
"""
from __future__ import annotations

from typing import Optional

from .age_session import Driver


def _session(drv: Driver, database: Optional[str]):
    if database:
        return drv.session(graph=database)
    return drv.session()


def claim_history_for_subject(drv: Driver, *,
                              subject_text: Optional[str] = None,
                              entity_id: Optional[str] = None,
                              include_superseded: bool = True,
                              database: Optional[str] = None,
                              ) -> list[dict]:
    """All claims about a given subject across time, ordered by
    observed_at. If both ``subject_text`` and ``entity_id`` are None,
    raises.
    """
    if not (subject_text or entity_id):
        raise ValueError("subject_text or entity_id required")

    if entity_id is None:
        cypher_resolve = (
            "MATCH (e:Entity {canonical: $canonical}) "
            "RETURN e.entity_id AS entity_id LIMIT 1"
        )
        with _session(drv, database) as s:
            row = s.run(cypher_resolve, canonical=subject_text).single()
        if not row:
            return []
        entity_id = row["entity_id"]

    where_active = (
        "" if include_superseded else "AND c.invalidated_at IS NULL"
    )

    q = f"""
    MATCH (e:Entity {{entity_id: $entity_id}})<-[:ABOUT {{role: 'subject'}}]-(c:Claim)
    OPTIONAL MATCH (ep:Episode)-[:OBSERVED]->(c)
    WHERE 1 = 1 {where_active}
    RETURN c.claim_id AS claim_id,
           c.subject_text AS subject_text,
           c.predicate_text AS predicate_text,
           c.object_text AS object_text,
           c.polarity AS polarity,
           c.confidence AS confidence,
           c.observed_at AS observed_at,
           c.valid_from AS valid_from,
           c.valid_to AS valid_to,
           c.invalidated_at AS invalidated_at,
           ep.episode_id AS episode_id,
           ep.source AS source
    ORDER BY observed_at ASC
    """
    with _session(drv, database) as s:
        return s.run(q, entity_id=entity_id).data()


def supersession_lineage(drv: Driver, claim_id: str, *,
                         max_hops: int = 50,
                         database: Optional[str] = None,
                         ) -> list[dict]:
    """Walk back the SUPERSEDES chain from ``claim_id`` to the
    original. ``max_hops`` caps the walk depth (AGE requires a
    bounded upper limit on variable-length paths)."""
    q = f"""
    MATCH path = (head:Claim {{claim_id: $claim_id}})
                 -[:SUPERSEDES*0..{max_hops}]->(c:Claim)
    WITH c, length(path) AS depth
    OPTIONAL MATCH (ep:Episode)-[:OBSERVED]->(c)
    RETURN c.claim_id AS claim_id,
           c.subject_text AS subject_text,
           c.predicate_text AS predicate_text,
           c.object_text AS object_text,
           c.polarity AS polarity,
           c.confidence AS confidence,
           c.observed_at AS observed_at,
           c.invalidated_at AS invalidated_at,
           ep.episode_id AS episode_id,
           depth AS depth
    ORDER BY depth ASC
    """
    with _session(drv, database) as s:
        return s.run(q, claim_id=claim_id).data()


def active_claims_for_entity(drv: Driver, entity_id: str, *,
                             database: Optional[str] = None,
                             ) -> list[dict]:
    """Currently-true claims about the entity (invalidated_at IS NULL)."""
    q = """
    MATCH (e:Entity {entity_id: $entity_id})<-[:ABOUT {role: 'subject'}]-(c:Claim)
    WHERE c.invalidated_at IS NULL
    OPTIONAL MATCH (ep:Episode)-[:OBSERVED]->(c)
    RETURN c.claim_id AS claim_id,
           c.subject_text AS subject_text,
           c.predicate_text AS predicate_text,
           c.object_text AS object_text,
           c.polarity AS polarity,
           c.confidence AS confidence,
           c.observed_at AS observed_at,
           ep.episode_id AS episode_id
    ORDER BY confidence DESC, observed_at DESC
    """
    with _session(drv, database) as s:
        return s.run(q, entity_id=entity_id).data()


def episode_supersessions(drv: Driver, episode_id: str, *,
                          database: Optional[str] = None,
                          ) -> dict:
    """For an episode, return claims it superseded (as the new head)
    and claims it was superseded by (when later episodes overrode it)."""
    q_winner = """
    MATCH (ep:Episode {episode_id: $episode_id})-[:OBSERVED]->(newc:Claim)
          -[:SUPERSEDES]->(oldc:Claim)
    RETURN newc.claim_id AS new, oldc.claim_id AS old
    """
    q_loser = """
    MATCH (ep:Episode {episode_id: $episode_id})-[:OBSERVED]->(myc:Claim)
    MATCH (laterc:Claim)-[:SUPERSEDES]->(myc)
    RETURN laterc.claim_id AS new, myc.claim_id AS old
    """
    with _session(drv, database) as s:
        winners = s.run(q_winner, episode_id=episode_id).data()
        losers = s.run(q_loser, episode_id=episode_id).data()
    return {
        "as_winner": [e for e in winners if e.get("new") and e.get("old")],
        "as_loser": [e for e in losers if e.get("new") and e.get("old")],
    }


def graph_stats(drv: Driver, *,
                database: Optional[str] = None,
                ) -> dict:
    """Quick summary numbers for the eval report. Multiple small
    queries (rather than one big OPTIONAL MATCH chain) because
    AGE's optimizer is less forgiving of count() chains."""
    queries = {
        "n_ep":  "MATCH (e:Episode) RETURN count(e) AS n",
        "n_cl":  "MATCH (c:Claim) RETURN count(c) AS n",
        "n_ent": "MATCH (e:Entity) RETURN count(e) AS n",
        "n_pred": "MATCH (p:Predicate) RETURN count(p) AS n",
        "n_sup": "MATCH ()-[s:SUPERSEDES]->() RETURN count(s) AS n",
        "n_sup_ep": "MATCH ()-[s:SUPERSEDES_EP]->() RETURN count(s) AS n",
        "n_invalidated": (
            "MATCH (c:Claim) WHERE c.invalidated_at IS NOT NULL "
            "RETURN count(c) AS n"
        ),
    }
    out: dict = {}
    with _session(drv, database) as s:
        for key, q in queries.items():
            rec = s.run(q).single()
            out[key] = int(rec["n"]) if rec else 0
    return out
