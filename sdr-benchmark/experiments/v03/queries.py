"""
Drift query helpers (V1-day slice).

Surfaces the bitemporal supersession topology to callers as plain
Python dicts. All queries take a Neo4j Driver.
"""
from __future__ import annotations

from typing import Optional

from neo4j import Driver


# ────────────────────────────────────────────────────────────────────
#  Queries
# ────────────────────────────────────────────────────────────────────

def claim_history_for_subject(drv: Driver, *,
                              subject_text: Optional[str] = None,
                              entity_id: Optional[str] = None,
                              include_superseded: bool = True
                              ) -> list[dict]:
    """All claims about a given subject across time, ordered by
    observed_at. If both subject_text and entity_id are None, raises.
    """
    if not (subject_text or entity_id):
        raise ValueError("subject_text or entity_id required")

    if entity_id is None:
        # Resolve canonical via direct text match (best-effort —
        # canonicalization would be the proper path).
        cypher_resolve = (
            "MATCH (e:Entity {canonical: $canonical}) "
            "RETURN e.entity_id AS entity_id LIMIT 1"
        )
        with drv.session() as s:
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
    ORDER BY c.observed_at ASC
    """
    with drv.session() as s:
        return s.run(q, entity_id=entity_id).data()


def supersession_lineage(drv: Driver, claim_id: str) -> list[dict]:
    """Walk back the SUPERSEDES chain from `claim_id` (the most-recent
    head) all the way to the original. Returns newest -> oldest.
    """
    q = """
    MATCH path = (head:Claim {claim_id: $claim_id})
                 -[:SUPERSEDES*0..]->(c:Claim)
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
           depth
    ORDER BY depth ASC
    """
    with drv.session() as s:
        return s.run(q, claim_id=claim_id).data()


def active_claims_for_entity(drv: Driver, entity_id: str) -> list[dict]:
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
    ORDER BY c.confidence DESC, c.observed_at DESC
    """
    with drv.session() as s:
        return s.run(q, entity_id=entity_id).data()


def episode_supersessions(drv: Driver, episode_id: str) -> dict:
    """For an episode, return claims it superseded (as the new head)
    and claims it was superseded by (when later episodes overrode it)."""
    q = """
    MATCH (ep:Episode {episode_id: $episode_id})
    OPTIONAL MATCH (ep)-[:OBSERVED]->(newc:Claim)-[:SUPERSEDES]->(oldc:Claim)
    WITH ep, collect(DISTINCT {new: newc.claim_id,
                               old: oldc.claim_id}) AS as_winner
    OPTIONAL MATCH (laterc:Claim)-[:SUPERSEDES]->(myc:Claim)<-[:OBSERVED]-(ep)
    RETURN as_winner,
           collect(DISTINCT {new: laterc.claim_id,
                             old: myc.claim_id}) AS as_loser
    """
    with drv.session() as s:
        row = s.run(q, episode_id=episode_id).single()
    return {
        "as_winner": [e for e in (row["as_winner"] or [])
                      if e.get("new") and e.get("old")],
        "as_loser": [e for e in (row["as_loser"] or [])
                     if e.get("new") and e.get("old")],
    }


def graph_stats(drv: Driver) -> dict:
    """Quick summary numbers for the eval report."""
    q = """
    OPTIONAL MATCH (ep:Episode) WITH count(ep) AS n_ep
    OPTIONAL MATCH (c:Claim) WITH n_ep, count(c) AS n_cl
    OPTIONAL MATCH (e:Entity) WITH n_ep, n_cl, count(e) AS n_ent
    OPTIONAL MATCH (p:Predicate) WITH n_ep, n_cl, n_ent, count(p) AS n_pred
    OPTIONAL MATCH ()-[s:SUPERSEDES]->() WITH n_ep, n_cl, n_ent, n_pred, count(s) AS n_sup
    OPTIONAL MATCH ()-[se:SUPERSEDES_EP]->() WITH n_ep, n_cl, n_ent, n_pred, n_sup, count(se) AS n_sup_ep
    OPTIONAL MATCH (c2:Claim) WHERE c2.invalidated_at IS NOT NULL
    RETURN n_ep, n_cl, n_ent, n_pred, n_sup, n_sup_ep,
           count(c2) AS n_invalidated
    """
    with drv.session() as s:
        return dict(s.run(q).single())
