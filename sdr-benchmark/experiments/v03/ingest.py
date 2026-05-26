"""
Ingest hot path for v0.3 (AGE/Postgres port).

Same shape as the Neo4j original:
    Episode → claim extraction → embedding → online entity resolution →
    online predicate canonicalization → conflict detection → write claim
    node + supersedes edge.

What changed in the AGE port:

  * The neo4j driver became ``age_session.Driver``. Sessions still
    look like ``with self.session() as sess: sess.run(...)``.
  * Vector lookups (formerly ``CALL db.index.vector.queryNodes``) moved
    to ``sess.vec_query(table, emb, k, min_score=tau)`` which hits the
    pgvector side table (HNSW + cosine). Helpers below thread the
    vertex_id back into Cypher follow-up reads.
  * CREATE statements no longer store the embedding inside the vertex
    JSON. After a CREATE returns the new vertex, we write the
    embedding to its side table via ``sess.upsert_vertex_emb(...)``.
  * SUPERSEDES, BECAUSE_OF, CONSIDERED edges now also create a
    ``:CHAIN_LINK`` shadow edge between the same endpoints at write
    time. ``chains.walk_why`` uses ``[:CHAIN_LINK*0..N]`` to traverse
    the chain in one go — AGE doesn't support alternation in
    variable-length paths (``[:A|B*..]``).
  * Rationale-embedding writes go to ``supersedes_rationale_emb``,
    ``because_of_rationale_emb``, or ``considered_rationale_emb`` via
    ``sess.upsert_edge_emb(...)``.
  * ``database=`` is now an AGE graph name (= Postgres schema name =
    project name). One project = one AGE graph + one schema +
    matching side tables (see schema.init_schema).

Bitemporal semantics, online ER/canonicalization thresholds, and
conflict-detection logic are unchanged.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Optional

from .age_session import Driver

from .embed import (
    Embedder,
    ENTITY_EMBED_MODEL,
    ENTITY_EMB_DIM,
)
from .extract import ClaimExtractor


ENTITY_MERGE_TAU = 0.72   # online ER threshold (cosine).
# 2026-05-26: lowered from 0.92 after a V1-kernel-eval calibration
# sweep (tau ∈ {0.92, 0.85, 0.78, 0.72, 0.65}). 0.72 peaks
# edge_precision (67.7%, TP=88, FP=42); 0.65 starts to over-merge
# (FP 42→44). Reuse rate at 0.72 is 59.6%, matching the Apr-29
# reference (56%) for the current extractor's surface diversity.
# per_pair_precision was constant across all taus (entity-tier
# changes don't propagate to V1 eval's gate tier), so the win is
# in production graph cleanliness — fewer fragmented entities,
# more correct cross-claim edges. See sdr-docs/16-ROADMAP.md
# "Substrate migration" for the sweep results.
ENTITY_RELAXED_TAU = 0.65 # fallback ER threshold for short subjects
PRED_MERGE_TAU = 0.85     # online predicate canonicalization threshold

log = logging.getLogger("driftgraph.ingest")


# ────────────────────────────────────────────────────────────────────
#  Bitemporal helpers
# ────────────────────────────────────────────────────────────────────

def now_ms() -> int:
    return int(time.time() * 1000)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


@dataclass
class IngestResult:
    episode_id: str
    n_claims: int
    n_supersedes: int
    claim_ids: list[str]
    superseded: list[tuple[str, str]]  # (new_claim_id, prior_claim_id)
    elapsed_ms: int
    gate_candidates: list[dict] = None  # type: ignore[assignment]

    def __post_init__(self):
        if self.gate_candidates is None:
            self.gate_candidates = []


# ────────────────────────────────────────────────────────────────────
#  Cypher (AGE port — no `db.index.vector.*` calls; embeddings live in
#  pgvector side tables and reads are split into vec_query + MATCH-by-id)
# ────────────────────────────────────────────────────────────────────

# Episode insert. No more text_emb in the vertex JSON — that goes to
# episode_text_emb side table after CREATE.
CREATE_EPISODE = """
CREATE (e:Episode {
    episode_id: $episode_id,
    source_id: $source_id,
    text: $text,
    source: $source,
    kind: $kind,
    conversation_id: $conversation_id,
    metadata: $metadata,
    observed_at: $observed_at
})
RETURN e AS episode
"""

# Entity insert. emb removed from vertex; written to entity_canon_emb
# side table.
CREATE_ENTITY = """
CREATE (e:Entity {
    entity_id: $entity_id,
    canonical: $canonical,
    created_at: $observed_at
})
RETURN e AS entity
"""

# Predicate insert. emb removed from vertex.
CREATE_PRED = """
CREATE (p:Predicate {
    predicate_id: $predicate_id,
    canonical: $canonical,
    created_at: $observed_at
})
RETURN p AS predicate
"""

# Claim insert. AGE doesn't support FOREACH so we split: this query
# always creates the Claim + OBSERVED + subject + predicate edges; the
# caller follows with CREATE_CLAIM_OBJECT_EDGE when an object exists.
CREATE_CLAIM = """
MATCH (ep:Episode {episode_id: $episode_id})
MATCH (subj:Entity {entity_id: $subject_entity_id})
MATCH (pred:Predicate {predicate_id: $predicate_id})
CREATE (c:Claim {
    claim_id: $claim_id,
    subject_text: $subject_text,
    predicate_text: $predicate_text,
    object_text: $object_text,
    confidence: $confidence,
    polarity: $polarity,
    valid_from: $valid_from,
    valid_to: NULL,
    observed_at: $observed_at,
    invalidated_at: NULL,
    supersedes_count: 0
})
CREATE (ep)-[:OBSERVED]->(c)
CREATE (c)-[:ABOUT {role: 'subject'}]->(subj)
CREATE (c)-[:HAS_PREDICATE]->(pred)
RETURN c AS claim
"""

# Follow-up: link a Claim to its object Entity. Only called when the
# claim has a non-null object.
CREATE_CLAIM_OBJECT_EDGE = """
MATCH (c:Claim {claim_id: $claim_id})
MATCH (obj:Entity {entity_id: $object_entity_id})
CREATE (c)-[:ABOUT {role: 'object'}]->(obj)
RETURN c AS claim
"""

# Lookup entity by AGE vertex id (returned by sess.vec_query).
GET_ENTITY_BY_VID = """
MATCH (e:Entity)
WHERE id(e) = $vid
RETURN e.entity_id AS entity_id
"""

GET_PREDICATE_BY_VID = """
MATCH (p:Predicate)
WHERE id(p) = $vid
RETURN p.predicate_id AS predicate_id, p.canonical AS canonical
"""

GET_EPISODE_BY_VID = """
MATCH (e:Episode)
WHERE id(e) = $vid
RETURN e.episode_id AS episode_id, e.text AS text,
       e.observed_at AS observed_at
"""

# Domain-adapter trailer lookup: find prior episodes by source_id
# prefix match.
LOOKUP_BY_SOURCE_ID_PREFIX = """
MATCH (e:Episode)
WHERE e.source_id IS NOT NULL
  AND e.source_id STARTS WITH $prefix
  AND e.episode_id <> $exclude_episode_id
RETURN e.episode_id AS episode_id, e.source_id AS source_id,
       e.text AS text
LIMIT $limit
"""

# Find still-live claims authored by a given episode.
FIND_LIVE_CLAIMS_FROM_EPISODE = """
MATCH (e:Episode {episode_id: $episode_id})-[:OBSERVED]->(c:Claim)
WHERE c.invalidated_at IS NULL
RETURN c.claim_id AS claim_id, c.subject_text AS subject_text,
       c.predicate_text AS predicate_text, c.object_text AS object_text,
       c.polarity AS polarity, c.confidence AS confidence
"""

# Find candidate prior claims about the same entity with same predicate
# that are still active. ORDER BY uses the RETURN alias (`observed_at`)
# because AGE moves the clause to the outer SQL.
FIND_PRIOR_CLAIMS = """
MATCH (n:Entity {entity_id: $subject_entity_id})<-[:ABOUT {role: 'subject'}]-(c:Claim)
WHERE c.invalidated_at IS NULL
  AND c.claim_id <> $exclude_claim_id
WITH c
MATCH (c)-[:HAS_PREDICATE]->(p:Predicate {predicate_id: $predicate_id})
MATCH (ep:Episode)-[:OBSERVED]->(c)
WHERE coalesce(ep.kind, 'authoritative') = $kind
  AND ($kind <> 'chat' OR ep.conversation_id = $conversation_id)
RETURN c.claim_id AS claim_id, c.subject_text AS subject_text,
       c.predicate_text AS predicate_text, c.object_text AS object_text,
       c.observed_at AS observed_at, c.confidence AS confidence,
       c.polarity AS polarity
ORDER BY observed_at ASC
LIMIT $k
"""

# Same as above but for a set of candidate subject entity_ids (used by
# the relaxed-tau fallback after vec_query returns near entities).
FIND_PRIOR_CLAIMS_BY_ENTITY_IDS = """
MATCH (n:Entity)<-[:ABOUT {role: 'subject'}]-(c:Claim)
WHERE n.entity_id IN $entity_ids
  AND c.invalidated_at IS NULL
  AND c.claim_id <> $exclude_claim_id
WITH c
MATCH (c)-[:HAS_PREDICATE]->(p:Predicate {predicate_id: $predicate_id})
MATCH (ep:Episode)-[:OBSERVED]->(c)
WHERE coalesce(ep.kind, 'authoritative') = $kind
  AND ($kind <> 'chat' OR ep.conversation_id = $conversation_id)
RETURN c.claim_id AS claim_id, c.subject_text AS subject_text,
       c.predicate_text AS predicate_text, c.object_text AS object_text,
       c.observed_at AS observed_at, c.confidence AS confidence,
       c.polarity AS polarity
ORDER BY observed_at ASC
LIMIT $k
"""

# Mark prior claim superseded; create the SUPERSEDES edge AND the
# :CHAIN_LINK shadow edge (so chains.walk_why can do single-rel-type
# variable-length traversal).
SUPERSEDE = """
MATCH (newc:Claim {claim_id: $new_claim_id})
MATCH (oldc:Claim {claim_id: $old_claim_id})
SET oldc.invalidated_at = $observed_at,
    oldc.valid_to = $observed_at,
    newc.supersedes_count = newc.supersedes_count + 1
CREATE (newc)-[r:SUPERSEDES {
    contradiction_p: $contradiction_p,
    rationale: $rationale,
    detected_at: $observed_at
}]->(oldc)
CREATE (newc)-[:CHAIN_LINK]->(oldc)
RETURN r AS rel
"""

# Episode-level SUPERSEDES probe: returns the edge if it already
# exists. Used to keep _supersede_episode idempotent (AGE doesn't
# support MERGE ... ON CREATE SET).
SUPERSEDE_EPISODE_PROBE = """
MATCH (newep:Episode {episode_id: $new_episode_id})
      -[r:SUPERSEDES_EP]->
      (oldep:Episode {episode_id: $old_episode_id})
RETURN r AS rel
"""

# Episode-level SUPERSEDES insert (only call when the probe shows no
# existing edge). Direct edge between Episodes when the gate fires;
# always created, regardless of claim-extraction success.
SUPERSEDE_EPISODE_INSERT = """
MATCH (newep:Episode {episode_id: $new_episode_id})
MATCH (oldep:Episode {episode_id: $old_episode_id})
CREATE (newep)-[r:SUPERSEDES_EP {
    contradiction_p: $contradiction_p,
    rationale: $rationale,
    detected_at: $observed_at,
    cosine_score: $cosine_score
}]->(oldep)
RETURN newep.episode_id AS new_id, oldep.episode_id AS old_id
"""


def _supersede_episode(sess, *, new_episode_id, old_episode_id,
                       contradiction_p, rationale, observed_at,
                       cosine_score):
    """Idempotent episode-level supersession write. Probe first
    (AGE has no MERGE ... ON CREATE SET), insert only on absence."""
    existing = sess.run(
        SUPERSEDE_EPISODE_PROBE,
        new_episode_id=new_episode_id,
        old_episode_id=old_episode_id,
    ).single()
    if existing:
        return existing
    return sess.run(
        SUPERSEDE_EPISODE_INSERT,
        new_episode_id=new_episode_id,
        old_episode_id=old_episode_id,
        contradiction_p=contradiction_p,
        rationale=rationale,
        observed_at=observed_at,
        cosine_score=cosine_score,
    ).single()


# ────────────────────────────────────────────────────────────────────
#  Ingest
# ────────────────────────────────────────────────────────────────────

class Ingestor:
    def __init__(self, driver: Driver, embedder: Embedder,
                 extractor: ClaimExtractor,
                 conflict_judge=None,
                 episode_judge=None,
                 sdr_gate=None,
                 domain_adapter=None,
                 entity_embedder: Embedder | None = None,
                 entity_tau: float = ENTITY_MERGE_TAU,
                 entity_relaxed_tau: float = ENTITY_RELAXED_TAU,
                 pred_tau: float = PRED_MERGE_TAU,
                 prior_lookback_k: int = 5,
                 episode_gate_min_score: float = 0.70,
                 episode_gate_topk: int = 3,
                 episode_gate_winner_takes_all: bool = True,
                 database: str | None = None):
        self.driver = driver
        # Per-instance project name. Maps to the AGE graph name + the
        # owning Postgres schema. Replaces Neo4j Enterprise multi-DB.
        self.database = database
        # ``embedder`` is the long-text embedder (nomic-embed-text);
        # used for episode bodies and edge rationales.
        # ``entity_embedder`` is the short-text embedder
        # (mxbai-embed-large); used for entity / predicate / claim-subject
        # canonicalization where same/different separation matters.
        # If callers don't pass one we build a default — keeps
        # back-compat with the older one-embedder construction.
        self.embedder = embedder
        if entity_embedder is None:
            entity_embedder = Embedder(
                model=ENTITY_EMBED_MODEL,
                endpoint=embedder.endpoint,
                expected_dim=ENTITY_EMB_DIM,
            )
        self.entity_embedder = entity_embedder
        self.extractor = extractor
        self.conflict_judge = conflict_judge
        self.episode_judge = episode_judge
        self.sdr_gate = sdr_gate
        self.domain_adapter = domain_adapter
        self.entity_tau = entity_tau
        self.entity_relaxed_tau = entity_relaxed_tau
        self.pred_tau = pred_tau
        self.prior_lookback_k = prior_lookback_k
        self.episode_gate_min_score = episode_gate_min_score
        self.episode_gate_topk = episode_gate_topk
        self.episode_gate_winner_takes_all = episode_gate_winner_takes_all
        self.stats = {
            "episodes": 0,
            "claims": 0,
            "entities_created": 0,
            "entities_reused": 0,
            "predicates_created": 0,
            "predicates_reused": 0,
            "supersedes_edges": 0,
            "conflict_checks": 0,
            "episode_gate_candidates": 0,
            "episode_gate_judgments": 0,
            "episode_gate_yeses": 0,
            "trailer_targets_parsed": 0,
            "trailer_targets_resolved": 0,
            "trailer_edges_written": 0,
            "extract_seconds": 0.0,
            "embed_seconds": 0.0,
            # neo4j_seconds retained as a name for back-compat; it now
            # measures total DB time (Postgres + AGE).
            "neo4j_seconds": 0.0,
            "judge_seconds": 0.0,
        }

    def session(self):
        """Open a session against this Ingestor's configured project.
        Maps the old neo4j ``database=`` semantics onto AGE's
        ``graph=`` (which is also the Postgres schema name)."""
        if self.database:
            return self.driver.session(graph=self.database)
        return self.driver.session()

    def _embed_rationale(self, text: str) -> Optional[list[float]]:
        """Phase 14 — embed an edge rationale string for vector search.
        Best-effort; returns None on empty input or embedding failure
        so the back-fill script can fill it in later."""
        text = (text or "").strip()
        if not text:
            return None
        try:
            return self.embedder.embed(text)
        except Exception:
            log.exception(
                "rationale embed failed; storing NULL — back-fill "
                "will recover"
            )
            return None

    # ────────────────────────────────────────────────────────────
    #  Online ER / canonicalization helpers — vec_query + MATCH-by-id
    # ────────────────────────────────────────────────────────────

    def _resolve_entity(self, sess, *, emb, tau: float) -> Optional[str]:
        """Return the entity_id of the closest existing Entity if its
        cosine to ``emb`` is ≥ ``tau``, else None."""
        hits = sess.vec_query("entity_canon_emb", emb, k=1, min_score=tau)
        if not hits:
            return None
        vid, _score = hits[0]
        rec = sess.run(GET_ENTITY_BY_VID, vid=vid).single()
        return rec["entity_id"] if rec else None

    def _resolve_predicate(self, sess, *, emb, tau: float) -> Optional[dict]:
        """Return ``{"predicate_id", "canonical"}`` for the closest
        existing Predicate within ``tau``, else None."""
        hits = sess.vec_query("predicate_canon_emb", emb, k=1, min_score=tau)
        if not hits:
            return None
        vid, _score = hits[0]
        rec = sess.run(GET_PREDICATE_BY_VID, vid=vid).single()
        if rec is None:
            return None
        return {"predicate_id": rec["predicate_id"], "canonical": rec["canonical"]}

    def _resolve_or_create_entity(self, sess, *, text: str, emb: list[float],
                                  observed_at: int) -> tuple[str, bool]:
        """Returns (entity_id, was_reused)."""
        eid = self._resolve_entity(sess, emb=emb, tau=self.entity_tau)
        if eid is not None:
            return eid, True
        new_eid = new_id("ent")
        rec = sess.run(CREATE_ENTITY, entity_id=new_eid, canonical=text,
                       observed_at=observed_at).single()
        sess.upsert_vertex_emb("entity_canon_emb", rec["entity"].id, emb)
        return new_eid, False

    def _resolve_or_create_predicate(self, sess, *, text: str,
                                     emb: list[float],
                                     observed_at: int) -> tuple[str, bool]:
        rec = self._resolve_predicate(sess, emb=emb, tau=self.pred_tau)
        if rec is not None:
            return rec["predicate_id"], True
        new_pid = new_id("pred")
        out = sess.run(CREATE_PRED, predicate_id=new_pid, canonical=text,
                       observed_at=observed_at).single()
        sess.upsert_vertex_emb("predicate_canon_emb", out["predicate"].id, emb)
        return new_pid, False

    def _find_similar_episodes(self, sess, *, emb, exclude_episode_id: str,
                               k: int, min_score: float) -> list[dict]:
        """Replacement for the old FIND_SIMILAR_EPISODES Cypher.
        Returns list of {episode_id, text, observed_at, score}."""
        hits = sess.vec_query("episode_text_emb", emb, k=k, min_score=min_score)
        if not hits:
            return []
        out = []
        for vid, score in hits:
            rec = sess.run(GET_EPISODE_BY_VID, vid=vid).single()
            if rec is None or rec["episode_id"] == exclude_episode_id:
                continue
            out.append({
                "episode_id": rec["episode_id"],
                "text": rec["text"],
                "observed_at": rec["observed_at"],
                "score": score,
            })
        return out

    # ────────────────────────────────────────────────────────────
    #  Read-only conflict preview (used by /decide gate)
    # ────────────────────────────────────────────────────────────

    def preview_conflicts(
        self,
        *,
        text: str,
        kind: str = "authoritative",
        conversation_id: Optional[str] = None,
    ) -> list[dict]:
        """Read-only conflict preview. Identical semantics to the
        Neo4j version; only the vector-recall call sites changed."""
        if self.conflict_judge is None:
            return []
        text = (text or "").strip()
        if not text:
            return []
        claims = self.extractor.extract(text)
        if not claims:
            return []

        for c in claims:
            c["subject_emb"] = self.entity_embedder.embed(c["subject"])
            c["predicate_emb"] = self.entity_embedder.embed(c["predicate"])
            c["object_emb"] = (self.entity_embedder.embed(c["object"])
                               if c.get("object") else None)

        conflicts: list[dict] = []
        with self.session() as sess:
            for c in claims:
                subj_id = self._resolve_entity(
                    sess, emb=c["subject_emb"], tau=self.entity_tau)
                pred_rec = self._resolve_predicate(
                    sess, emb=c["predicate_emb"], tau=self.pred_tau)
                if subj_id is None or pred_rec is None:
                    continue
                pred_id = pred_rec["predicate_id"]

                priors = sess.run(
                    FIND_PRIOR_CLAIMS,
                    subject_entity_id=subj_id,
                    predicate_id=pred_id,
                    exclude_claim_id="__preview__",
                    k=self.prior_lookback_k,
                    kind=kind,
                    conversation_id=conversation_id,
                ).data()
                if priors:
                    decorated = sess.run(
                        """
                        UNWIND $cids AS cid
                        MATCH (ep:Episode)-[:OBSERVED]->(c:Claim {claim_id: cid})
                        RETURN c.claim_id AS claim_id,
                               ep.episode_id AS episode_id,
                               ep.source AS source,
                               ep.metadata AS metadata
                        """,
                        cids=[p["claim_id"] for p in priors],
                    ).data()
                    by_cid = {d["claim_id"]: d for d in decorated}
                    for p in priors:
                        d = by_cid.get(p["claim_id"], {})
                        p["_episode_id"] = d.get("episode_id")
                        p["_source"] = d.get("source")
                        p["_metadata"] = d.get("metadata")

                for p in priors:
                    new_obj = (c.get("object") or "").strip().lower()
                    old_obj = (p.get("object_text") or "").strip().lower()
                    if (new_obj and old_obj
                            and (new_obj in old_obj or old_obj in new_obj)
                            and c["polarity"] == p.get("polarity",
                                                       "positive")):
                        continue
                    verdict = self.conflict_judge.judge(
                        premise_subject=p["subject_text"],
                        premise_predicate=p["predicate_text"],
                        premise_object=p["object_text"],
                        premise_polarity=p.get("polarity", "positive"),
                        hypothesis_subject=c["subject"],
                        hypothesis_predicate=c["predicate"],
                        hypothesis_object=c.get("object", ""),
                        hypothesis_polarity=c["polarity"],
                        premise_text=None,
                        hypothesis_text=text,
                    )
                    if verdict.get("supersedes"):
                        conflicts.append({
                            "new_claim": {
                                "subject": c["subject"],
                                "predicate": c["predicate"],
                                "object": c.get("object", ""),
                                "polarity": c["polarity"],
                            },
                            "old_claim": {
                                "subject_text": p["subject_text"],
                                "predicate_text": p["predicate_text"],
                                "object_text": p["object_text"],
                                "polarity": p.get("polarity"),
                                "observed_at": p.get("observed_at"),
                                "claim_id": p.get("claim_id"),
                                "episode_id": p.get("_episode_id"),
                                "source": p.get("_source"),
                                "metadata": p.get("_metadata"),
                            },
                            "verdict": {
                                "supersedes": True,
                                "contradiction_p": verdict.get(
                                    "contradiction_p", 1.0),
                                "rationale": verdict.get("rationale", ""),
                            },
                        })
        return conflicts

    # ────────────────────────────────────────────────────────────
    #  Phase 9 — write justification edges (BECAUSE_OF / CONSIDERED)
    # ────────────────────────────────────────────────────────────

    def write_justifications(
        self,
        *,
        claims_with_ids: list[tuple[str, dict]],
        justifications: list[dict],
        source_episode_id: str,
        observed_at: int,
        kind: str = "authoritative",
    ) -> dict:
        """For each justification, MERGE a BECAUSE_OF/CONSIDERED edge.
        Also writes a :CHAIN_LINK shadow edge so chains.walk_why can
        traverse without alternation. AGE port: rationale_emb goes to
        the pgvector side table (because_of_rationale_emb or
        considered_rationale_emb), keyed by the new edge's id."""
        if not justifications:
            return {"resolved": 0, "dropped_unresolved": 0,
                    "edges_written": 0}
        for j in justifications:
            j["_target_subj_emb"] = self.entity_embedder.embed(
                j["target_subject"]
            )
            j["_target_pred_emb"] = self.entity_embedder.embed(
                j["target_predicate"]
            )
        n_resolved = 0
        n_dropped = 0
        n_edges = 0
        with self.session() as sess:
            for j in justifications:
                idx = j["from_claim_idx"]
                if not (0 <= idx < len(claims_with_ids)):
                    n_dropped += 1
                    continue
                source_claim_id, _src = claims_with_ids[idx]

                tgt_subj_id = self._resolve_entity(
                    sess, emb=j["_target_subj_emb"], tau=self.entity_tau)
                tgt_pred_rec = self._resolve_predicate(
                    sess, emb=j["_target_pred_emb"], tau=self.pred_tau)
                if tgt_subj_id is None or tgt_pred_rec is None:
                    n_dropped += 1
                    continue
                tgt_pred_id = tgt_pred_rec["predicate_id"]

                priors = sess.run(
                    FIND_PRIOR_CLAIMS,
                    subject_entity_id=tgt_subj_id,
                    predicate_id=tgt_pred_id,
                    exclude_claim_id=source_claim_id,
                    k=3,
                    kind=kind,
                    conversation_id=None,
                ).data()
                if not priors:
                    n_dropped += 1
                    continue
                tgt_obj = (j["target_object"] or "").strip().lower()
                target_claim = priors[0]
                if tgt_obj:
                    for p in priors:
                        if (p.get("object_text") or "").strip().lower() == tgt_obj:
                            target_claim = p
                            break
                target_claim_id = target_claim["claim_id"]
                if target_claim_id == source_claim_id:
                    n_dropped += 1
                    continue
                n_resolved += 1

                rel_type = ("BECAUSE_OF" if j["kind"] == "because_of"
                            else "CONSIDERED")
                rationale_table = (
                    "because_of_rationale_emb"
                    if rel_type == "BECAUSE_OF"
                    else "considered_rationale_emb"
                )
                _rj = j["rationale"][:500]
                rationale_emb = self._embed_rationale(_rj)
                # AGE doesn't support MERGE ... ON CREATE SET, so we
                # do existence check + conditional CREATE in Python.
                # (Idempotency matters because the back-fill script
                # may replay the same justifications.)
                existing = sess.run(
                    f"""
                    MATCH (src:Claim {{claim_id: $src_id}})
                          -[r:{rel_type}]->
                          (tgt:Claim {{claim_id: $tgt_id}})
                    RETURN r AS rel
                    """,
                    src_id=source_claim_id,
                    tgt_id=target_claim_id,
                ).single()
                if existing:
                    rec = existing
                else:
                    rec = sess.run(
                        f"""
                        MATCH (src:Claim {{claim_id: $src_id}})
                        MATCH (tgt:Claim {{claim_id: $tgt_id}})
                        CREATE (src)-[r:{rel_type} {{
                            rationale: $rationale,
                            confidence: $confidence,
                            extracted_from_episode_id: $episode_id,
                            detected_at: $observed_at
                        }}]->(tgt)
                        CREATE (src)-[:CHAIN_LINK]->(tgt)
                        RETURN r AS rel
                        """,
                        src_id=source_claim_id,
                        tgt_id=target_claim_id,
                        rationale=_rj,
                        confidence=j["confidence"],
                        episode_id=source_episode_id,
                        observed_at=observed_at,
                    ).single()
                if rec and rationale_emb is not None:
                    sess.upsert_edge_emb(
                        rationale_table, rec["rel"].id, rationale_emb
                    )
                n_edges += 1
        return {
            "resolved": n_resolved,
            "dropped_unresolved": n_dropped,
            "edges_written": n_edges,
        }

    # ────────────────────────────────────────────────────────────
    #  ingest_episode — the main hot path
    # ────────────────────────────────────────────────────────────

    def ingest_episode(self, *, text: str, source: str = "unknown",
                       metadata: Optional[dict] = None,
                       observed_at: Optional[int] = None,
                       episode_id: Optional[str] = None,
                       source_id: Optional[str] = None,
                       kind: Optional[str] = None,
                       conversation_id: Optional[str] = None,
                       conversation_context: Optional[list[str]] = None,
                       validator_metadata: Optional[dict] = None,
                       ) -> IngestResult:
        """
        Ingest a single observation as an Episode. Same semantics as
        the Neo4j original; only the underlying storage changed.
        """
        t0 = time.time()
        observed_at = observed_at or now_ms()
        episode_id = episode_id or new_id("ep")
        metadata = metadata or {}
        kind = kind or "authoritative"
        if source_id is None:
            source_id = (metadata.get("sha") or "")

        # 0. Episode-level text embedding.
        t = time.time()
        text_emb = self.embedder.embed(text or "")
        self.stats["embed_seconds"] += time.time() - t

        # 1. Extract.
        t = time.time()
        justifications: list[dict] = []
        if hasattr(self.extractor, "extract_with_grounding"):
            claims, justifications = self.extractor.extract_with_grounding(
                text, prior=(conversation_context or None),
            )
        elif conversation_context and hasattr(self.extractor, "extract_with_context"):
            claims = self.extractor.extract_with_context(
                text, prior=conversation_context)
        else:
            claims = self.extractor.extract(text)
        self.stats["extract_seconds"] += time.time() - t

        # 2. Embed all triples.
        t = time.time()
        for c in claims:
            c["subject_emb"] = self.entity_embedder.embed(c["subject"])
            c["predicate_emb"] = self.entity_embedder.embed(c["predicate"])
            c["object_emb"] = (self.entity_embedder.embed(c["object"])
                               if c.get("object") else None)
        self.stats["embed_seconds"] += time.time() - t

        new_subject_ids: list[str] = []
        claim_ids: list[str] = []
        superseded: list[tuple[str, str]] = []

        # 3. Resolve / create entities + predicates, write episode + claim.
        t_neo = time.time()
        with self.session() as sess:
            ep_rec = sess.run(
                CREATE_EPISODE, episode_id=episode_id,
                source_id=source_id,
                text=text,
                source=source,
                kind=kind,
                conversation_id=conversation_id,
                metadata=json.dumps(metadata, default=str),
                observed_at=observed_at,
            ).single()
            sess.upsert_vertex_emb(
                "episode_text_emb", ep_rec["episode"].id, text_emb
            )
            if self.sdr_gate is not None:
                self.sdr_gate.add(episode_id, text)

            for c in claims:
                subj_id, subj_reused = self._resolve_or_create_entity(
                    sess, text=c["subject"], emb=c["subject_emb"],
                    observed_at=observed_at)
                self.stats["entities_reused" if subj_reused
                           else "entities_created"] += 1
                new_subject_ids.append(subj_id)

                obj_id = None
                if c.get("object"):
                    obj_id, obj_reused = self._resolve_or_create_entity(
                        sess, text=c["object"], emb=c["object_emb"],
                        observed_at=observed_at)
                    self.stats["entities_reused" if obj_reused
                               else "entities_created"] += 1

                pred_id, pred_reused = self._resolve_or_create_predicate(
                    sess, text=c["predicate"], emb=c["predicate_emb"],
                    observed_at=observed_at)
                self.stats["predicates_reused" if pred_reused
                           else "predicates_created"] += 1

                claim_id = new_id("clm")
                claim_rec = sess.run(
                    CREATE_CLAIM,
                    claim_id=claim_id,
                    episode_id=episode_id,
                    subject_entity_id=subj_id,
                    predicate_id=pred_id,
                    subject_text=c["subject"],
                    predicate_text=c["predicate"],
                    object_text=c.get("object", ""),
                    confidence=c["confidence"],
                    polarity=c["polarity"],
                    valid_from=observed_at,
                    observed_at=observed_at,
                ).single()
                sess.upsert_vertex_emb(
                    "claim_subject_emb",
                    claim_rec["claim"].id,
                    c["subject_emb"],
                )
                # Optional object edge — AGE doesn't have FOREACH, so
                # this is a separate call when obj_id is set.
                if obj_id is not None:
                    sess.run(
                        CREATE_CLAIM_OBJECT_EDGE,
                        claim_id=claim_id,
                        object_entity_id=obj_id,
                    )

                claim_ids.append(claim_id)
                self.stats["claims"] += 1

                if validator_metadata:
                    sess.run(
                        """
                        MATCH (c:Claim {claim_id: $cid})
                        SET c.validator_id = $vid,
                            c.validator_score = $vscore,
                            c.validation_metadata = $vmeta
                        """,
                        cid=claim_id,
                        vid=validator_metadata.get("validator_id", ""),
                        vscore=float(validator_metadata.get(
                            "validator_score", 0.0)),
                        vmeta=json.dumps(
                            validator_metadata.get(
                                "validator_metadata", {}),
                            default=str,
                        ),
                    )

                # 4. Conflict detection.
                if self.conflict_judge is not None:
                    priors = sess.run(
                        FIND_PRIOR_CLAIMS,
                        subject_entity_id=subj_id,
                        predicate_id=pred_id,
                        exclude_claim_id=claim_id,
                        k=self.prior_lookback_k,
                        kind=kind,
                        conversation_id=conversation_id,
                    ).data()
                    # Relaxed fallback for short subjects: find Entities
                    # cosine-near via vec_query, then MATCH by entity_id.
                    subj_token_count = (
                        len(c["subject"].split())
                        if c.get("subject") else 0
                    )
                    if not priors and 0 < subj_token_count <= 3:
                        hits = sess.vec_query(
                            "entity_canon_emb",
                            c["subject_emb"],
                            k=10,
                            min_score=self.entity_relaxed_tau,
                        )
                        if hits:
                            near_eids = []
                            for vid, _s in hits:
                                er = sess.run(
                                    GET_ENTITY_BY_VID, vid=vid
                                ).single()
                                if er:
                                    near_eids.append(er["entity_id"])
                            if near_eids:
                                priors = sess.run(
                                    FIND_PRIOR_CLAIMS_BY_ENTITY_IDS,
                                    entity_ids=near_eids,
                                    predicate_id=pred_id,
                                    exclude_claim_id=claim_id,
                                    k=self.prior_lookback_k,
                                    kind=kind,
                                    conversation_id=conversation_id,
                                ).data()
                    for p in priors:
                        new_obj = (c.get("object") or "").strip().lower()
                        old_obj = (p.get("object_text") or "").strip().lower()
                        if (new_obj and old_obj and
                                (new_obj in old_obj or old_obj in new_obj)
                                and c["polarity"] == p.get("polarity", "positive")):
                            continue
                        self.stats["conflict_checks"] += 1
                        t_j = time.time()
                        verdict = self.conflict_judge.judge(
                            premise_subject=p["subject_text"],
                            premise_predicate=p["predicate_text"],
                            premise_object=p["object_text"],
                            premise_polarity=p.get("polarity", "positive"),
                            hypothesis_subject=c["subject"],
                            hypothesis_predicate=c["predicate"],
                            hypothesis_object=c.get("object", ""),
                            hypothesis_polarity=c["polarity"],
                            premise_text=c.get("_premise_text"),
                            hypothesis_text=text,
                        )
                        self.stats["judge_seconds"] += time.time() - t_j
                        if verdict.get("supersedes"):
                            _r = verdict.get("rationale", "")[:500]
                            rationale_emb = self._embed_rationale(_r)
                            rel_rec = sess.run(
                                SUPERSEDE,
                                new_claim_id=claim_id,
                                old_claim_id=p["claim_id"],
                                contradiction_p=verdict.get(
                                    "contradiction_p", 1.0),
                                rationale=_r,
                                observed_at=observed_at,
                            ).single()
                            if rel_rec and rationale_emb is not None:
                                sess.upsert_edge_emb(
                                    "supersedes_rationale_emb",
                                    rel_rec["rel"].id,
                                    rationale_emb,
                                )
                            superseded.append((claim_id, p["claim_id"]))
                            self.stats["supersedes_edges"] += 1

        # 4.4 Phase 9 — write justification edges.
        if justifications:
            try:
                pairs = list(zip(claim_ids, claims))
                jstats = self.write_justifications(
                    claims_with_ids=pairs,
                    justifications=justifications,
                    source_episode_id=episode_id,
                    observed_at=observed_at,
                    kind=kind,
                )
                self.stats.setdefault("justifications_extracted", 0)
                self.stats.setdefault("justifications_resolved", 0)
                self.stats.setdefault("justifications_dropped", 0)
                self.stats.setdefault("justification_edges_written", 0)
                self.stats["justifications_extracted"] += len(justifications)
                self.stats["justifications_resolved"] += jstats["resolved"]
                self.stats["justifications_dropped"] += jstats["dropped_unresolved"]
                self.stats["justification_edges_written"] += jstats["edges_written"]
            except Exception:
                log.exception("write_justifications failed; skipping")

        # 4.5 Domain adapter — trailer-resolved SUPERSEDES_EP.
        trailer_resolved_episode_ids: set[str] = set()
        if self.domain_adapter is not None:
            adapter_meta = {**(metadata or {}), "source": source}
            try:
                prefixes = self.domain_adapter.parse_revert_targets(
                    text or "", metadata=adapter_meta)
            except TypeError:
                prefixes = self.domain_adapter.parse_revert_targets(text or "")
            self.stats["trailer_targets_parsed"] += len(prefixes)
            if prefixes:
                with self.session() as sess:
                    for prefix in prefixes:
                        rows = sess.run(
                            LOOKUP_BY_SOURCE_ID_PREFIX,
                            prefix=prefix,
                            exclude_episode_id=episode_id,
                            limit=getattr(self.domain_adapter,
                                          "lookup_limit", 20),
                        ).data()
                        for r in rows:
                            cand_eid = r["episode_id"]
                            if cand_eid in trailer_resolved_episode_ids:
                                continue
                            self.stats["trailer_targets_resolved"] += 1
                            _supersede_episode(
                                sess,
                                new_episode_id=episode_id,
                                old_episode_id=cand_eid,
                                contradiction_p=1.0,
                                rationale=(f"trailer_resolved: "
                                           f"{prefix} -> "
                                           f"{r['source_id'][:12]}")[:500],
                                observed_at=observed_at,
                                cosine_score=1.0,
                            )
                            trailer_resolved_episode_ids.add(cand_eid)
                            self.stats["trailer_edges_written"] += 1
                            self.stats["supersedes_edges"] += 1

        # 5. Episode-level conflict gate.
        gate_candidates_log: list[dict] = []
        if self.episode_judge is not None:
            with self.session() as sess:
                if self.sdr_gate is not None:
                    sdr_cands = self.sdr_gate.find_similar(
                        text=text,
                        k=self.episode_gate_topk,
                        min_overlap=self.episode_gate_min_score,
                        exclude_episode_id=episode_id,
                    )
                    if sdr_cands:
                        cand_ids = [eid for eid, _ in sdr_cands]
                        text_rows = sess.run(
                            "MATCH (e:Episode) WHERE e.episode_id IN $ids "
                            "RETURN e.episode_id AS episode_id, e.text AS text",
                            ids=cand_ids,
                        ).data()
                        text_by_id = {r["episode_id"]: r["text"]
                                      for r in text_rows}
                        cands = [
                            {"episode_id": eid,
                             "text": text_by_id.get(eid, ""),
                             "score": float(overlap)}
                            for eid, overlap in sdr_cands
                            if eid in text_by_id
                        ]
                    else:
                        cands = []
                else:
                    cands = self._find_similar_episodes(
                        sess,
                        emb=text_emb,
                        exclude_episode_id=episode_id,
                        k=self.episode_gate_topk,
                        min_score=self.episode_gate_min_score,
                    )
                self.stats["episode_gate_candidates"] += len(cands)

                yes_candidates: list[tuple[dict, dict]] = []
                for cand in cands:
                    if cand["episode_id"] in trailer_resolved_episode_ids:
                        continue
                    self.stats["episode_gate_judgments"] += 1
                    t_j = time.time()
                    verdict = self.episode_judge.judge_episode_pair(
                        premise_text=cand["text"],
                        hypothesis_text=text,
                    )
                    self.stats["judge_seconds"] += time.time() - t_j
                    gate_candidates_log.append({
                        "episode_id": cand["episode_id"],
                        "cosine": float(cand.get("score", 0.0)),
                        "verdict_supersedes": bool(verdict.get(
                            "supersedes", False)),
                        "rationale": (verdict.get("rationale", "") or "")[:200],
                    })
                    if verdict.get("supersedes"):
                        yes_candidates.append((cand, verdict))

                if (self.episode_gate_winner_takes_all
                        and yes_candidates):
                    yes_candidates.sort(
                        key=lambda cv: cv[0].get("score", 0.0),
                        reverse=True,
                    )
                    yes_candidates = yes_candidates[:1]

                for cand, verdict in yes_candidates:
                    self.stats["episode_gate_yeses"] += 1
                    _supersede_episode(
                        sess,
                        new_episode_id=episode_id,
                        old_episode_id=cand["episode_id"],
                        contradiction_p=verdict.get(
                            "contradiction_p", 1.0),
                        rationale=verdict.get("rationale", "")[:500],
                        observed_at=observed_at,
                        cosine_score=cand.get("score", 0.0),
                    )
                    if not new_subject_ids:
                        continue
                    new_subject_set = set(new_subject_ids)
                    prior_claims = sess.run(
                        FIND_LIVE_CLAIMS_FROM_EPISODE,
                        episode_id=cand["episode_id"],
                    ).data()
                    if not prior_claims:
                        continue
                    prior_entity_overlap = sess.run(
                        """
                        MATCH (e:Episode {episode_id: $ep_id})-[:OBSERVED]->(c:Claim)
                              -[:ABOUT {role: 'subject'}]->(n:Entity)
                        WHERE c.invalidated_at IS NULL
                          AND n.entity_id IN $new_ids
                        RETURN c.claim_id AS claim_id
                        """,
                        ep_id=cand["episode_id"],
                        new_ids=list(new_subject_set),
                    ).data()
                    for pc in prior_entity_overlap:
                        for new_idx, new_subj in enumerate(new_subject_ids):
                            if new_subj is None:
                                continue
                            new_cid = claim_ids[new_idx]
                            _r2 = ("episode_gate: " + verdict.get(
                                "rationale", ""))[:500]
                            rationale_emb = self._embed_rationale(_r2)
                            rel_rec = sess.run(
                                SUPERSEDE,
                                new_claim_id=new_cid,
                                old_claim_id=pc["claim_id"],
                                contradiction_p=verdict.get(
                                    "contradiction_p", 1.0),
                                rationale=_r2,
                                observed_at=observed_at,
                            ).single()
                            if rel_rec and rationale_emb is not None:
                                sess.upsert_edge_emb(
                                    "supersedes_rationale_emb",
                                    rel_rec["rel"].id,
                                    rationale_emb,
                                )
                            superseded.append((new_cid, pc["claim_id"]))
                            self.stats["supersedes_edges"] += 1
                            break

        self.stats["neo4j_seconds"] += time.time() - t_neo
        self.stats["episodes"] += 1

        return IngestResult(
            episode_id=episode_id,
            n_claims=len(claim_ids),
            n_supersedes=len(superseded),
            gate_candidates=gate_candidates_log,
            claim_ids=claim_ids,
            superseded=superseded,
            elapsed_ms=int((time.time() - t0) * 1000),
        )
