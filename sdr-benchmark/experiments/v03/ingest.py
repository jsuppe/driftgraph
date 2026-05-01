"""
Ingest hot path for v0.3 (V1-day slice).

Episode → claim extraction → embedding → online entity resolution →
online predicate canonicalization → conflict detection → write claim
node + supersedes edge.

Bitemporal semantics:
  * Each `ingest_episode()` call gets a single ``observed_at`` (now).
  * Claim ``valid_from`` defaults to ``observed_at`` unless the
    extractor (V1-full) supplies one; ``valid_to`` is null while live.
  * Supersession sets the prior claim's ``invalidated_at`` (transaction
    time) and ``valid_to`` (world time) to ``observed_at`` of the new
    claim.

Online ER (V1-day): subject embedding cosine ≥ ENTITY_MERGE_TAU against
existing entity centroid. Above-threshold → merge; otherwise → spawn.
ENTITY_MERGE_TAU=0.92 is conservative (favours splits). V1-full adds
soft-link Phase 2 + offline merge Phase 3.

Online predicate canonicalization: same logic but with
PRED_MERGE_TAU=0.85.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Optional

from neo4j import Driver

from .embed import Embedder
from .extract import ClaimExtractor


ENTITY_MERGE_TAU = 0.92   # online ER threshold (cosine)
ENTITY_RELAXED_TAU = 0.65 # fallback ER threshold for short subjects
                          # (<=3 tokens) where casual phrasing like
                          # "DB" / "deployments" needs to merge with
                          # formal corpus topics like "Primary metric
                          # storage" / "deployment tool"
PRED_MERGE_TAU = 0.85     # online predicate canonicalization threshold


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
    # Diagnostic: every gate candidate considered while ingesting this
    # episode, with its cosine score and the judge's verdict. Used by
    # the eval harness to triage recall-vs-judge failure modes.
    gate_candidates: list[dict] = None  # type: ignore[assignment]

    def __post_init__(self):
        if self.gate_candidates is None:
            self.gate_candidates = []


# ────────────────────────────────────────────────────────────────────
#  Cypher
# ────────────────────────────────────────────────────────────────────

# Resolve-or-create entity by closest existing centroid; falls back to
# spawning a new entity. Returns the entity_id.
RESOLVE_ENTITY = """
CALL db.index.vector.queryNodes('entity_canon_vec', 1, $emb)
YIELD node, score
WITH node, score WHERE score >= $tau
RETURN node.entity_id AS entity_id, score
"""

CREATE_ENTITY = """
CREATE (e:Entity {
    entity_id: $entity_id,
    canonical: $canonical,
    emb: $emb,
    created_at: $observed_at
})
RETURN e.entity_id AS entity_id
"""

RESOLVE_PRED = """
CALL db.index.vector.queryNodes('predicate_canon_vec', 1, $emb)
YIELD node, score
WITH node, score WHERE score >= $tau
RETURN node.predicate_id AS predicate_id, node.canonical AS canonical, score
"""

CREATE_PRED = """
CREATE (p:Predicate {
    predicate_id: $predicate_id,
    canonical: $canonical,
    emb: $emb,
    created_at: $observed_at
})
RETURN p.predicate_id AS predicate_id
"""

# Episode insert (immutable). Stores full-text embedding so we can
# do episode-level conflict gating (revert detection across paraphrased
# wording where individual triples don't canonicalize).
#
# `source_id` is the externally-meaningful per-source identifier (commit
# SHA, PR number, ticket id). Indexed for prefix-match domain adapters
# (e.g. kernel `Reverts: <SHA>` trailer resolution).
CREATE_EPISODE = """
CREATE (e:Episode {
    episode_id: $episode_id,
    source_id: $source_id,
    text: $text,
    text_emb: $text_emb,
    source: $source,
    kind: $kind,
    conversation_id: $conversation_id,
    metadata: $metadata,
    observed_at: $observed_at
})
RETURN e.episode_id AS episode_id
"""

# Domain-adapter trailer lookup: find prior episodes by source_id
# prefix match (kernel SHAs are 40 chars; revert trailers usually
# cite a 12+ char prefix).
LOOKUP_BY_SOURCE_ID_PREFIX = """
MATCH (e:Episode)
WHERE e.source_id IS NOT NULL
  AND e.source_id STARTS WITH $prefix
  AND e.episode_id <> $exclude_episode_id
RETURN e.episode_id AS episode_id, e.source_id AS source_id,
       e.text AS text
LIMIT $limit
"""

# Episode-level conflict gate: find recent episodes whose full text is
# semantically similar enough to be a candidate "supersession partner."
# Excludes the current episode by id.
FIND_SIMILAR_EPISODES = """
CALL db.index.vector.queryNodes('episode_text_vec', $k, $emb)
YIELD node, score
WITH node, score
WHERE node.episode_id <> $exclude_episode_id
  AND score >= $min_score
RETURN node.episode_id AS episode_id, node.text AS text,
       node.observed_at AS observed_at, score
"""

# Find still-live claims authored by a given episode.
FIND_LIVE_CLAIMS_FROM_EPISODE = """
MATCH (e:Episode {episode_id: $episode_id})-[:OBSERVED]->(c:Claim)
WHERE c.invalidated_at IS NULL
RETURN c.claim_id AS claim_id, c.subject_text AS subject_text,
       c.predicate_text AS predicate_text, c.object_text AS object_text,
       c.polarity AS polarity, c.confidence AS confidence
"""

# Claim insert with bitemporal markers + provenance edges.
CREATE_CLAIM = """
MATCH (ep:Episode {episode_id: $episode_id})
MATCH (subj:Entity {entity_id: $subject_entity_id})
MATCH (pred:Predicate {predicate_id: $predicate_id})
OPTIONAL MATCH (obj:Entity {entity_id: $object_entity_id})
CREATE (c:Claim {
    claim_id: $claim_id,
    subject_text: $subject_text,
    predicate_text: $predicate_text,
    object_text: $object_text,
    subject_emb: $subject_emb,
    predicate_emb: $predicate_emb,
    object_emb: $object_emb,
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
FOREACH (_ IN CASE WHEN obj IS NOT NULL THEN [1] ELSE [] END |
    CREATE (c)-[:ABOUT {role: 'object'}]->(obj)
)
RETURN c.claim_id AS claim_id
"""

# Find candidate prior claims about the same entity with same predicate
# that are still active (not invalidated). Returns up to k candidates by
# subject embedding similarity.
FIND_PRIOR_CLAIMS = """
MATCH (n:Entity {entity_id: $subject_entity_id})<-[:ABOUT {role: 'subject'}]-(c:Claim)
WHERE c.invalidated_at IS NULL
  AND c.claim_id <> $exclude_claim_id
WITH c
MATCH (c)-[:HAS_PREDICATE]->(p:Predicate {predicate_id: $predicate_id})
MATCH (ep:Episode)-[:OBSERVED]->(c)
// Tier isolation: chat-kind only matches prior chat in the same
// conversation; authoritative-kind only matches prior authoritative
// (kind null = legacy authoritative path; treat as authoritative).
WHERE coalesce(ep.kind, 'authoritative') = $kind
  AND ($kind <> 'chat' OR ep.conversation_id = $conversation_id)
RETURN c.claim_id AS claim_id, c.subject_text AS subject_text,
       c.predicate_text AS predicate_text, c.object_text AS object_text,
       c.observed_at AS observed_at, c.confidence AS confidence,
       c.polarity AS polarity
ORDER BY c.observed_at ASC
LIMIT $k
"""

# Relaxed prior-claim search: when no priors found via strict
# entity_id match, look for live claims whose subject Entity has
# cosine >= relaxed_tau against this subject's embedding AND same
# predicate_id. Catches casual subject phrasings ("Our DB" matched
# against entity "Primary metric storage") without merging entity
# nodes during ingest.
FIND_PRIOR_CLAIMS_RELAXED = """
CALL db.index.vector.queryNodes('entity_canon_vec', $candidate_n, $subject_emb)
YIELD node, score
WITH node, score WHERE score >= $relaxed_tau
WITH collect(node.entity_id) AS eids
MATCH (n:Entity)<-[:ABOUT {role: 'subject'}]-(c:Claim)
WHERE n.entity_id IN eids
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
ORDER BY c.observed_at ASC
LIMIT $k
"""

# Mark prior claim superseded; create the SUPERSEDES edge.
SUPERSEDE = """
MATCH (newc:Claim {claim_id: $new_claim_id})
MATCH (oldc:Claim {claim_id: $old_claim_id})
SET oldc.invalidated_at = $observed_at,
    oldc.valid_to = $observed_at,
    newc.supersedes_count = newc.supersedes_count + 1
CREATE (newc)-[:SUPERSEDES {
    contradiction_p: $contradiction_p,
    rationale: $rationale,
    detected_at: $observed_at
}]->(oldc)
RETURN newc.claim_id AS claim_id
"""

# Episode-level SUPERSEDES — a direct edge between episode nodes when
# the gate says yes. Survives even when claim extraction failed on
# either side (so the supersession relationship is preserved in the
# graph regardless of triple-extraction quality).
SUPERSEDE_EPISODE = """
MATCH (newep:Episode {episode_id: $new_episode_id})
MATCH (oldep:Episode {episode_id: $old_episode_id})
MERGE (newep)-[r:SUPERSEDES_EP]->(oldep)
ON CREATE SET r.contradiction_p = $contradiction_p,
              r.rationale = $rationale,
              r.detected_at = $observed_at,
              r.cosine_score = $cosine_score
RETURN newep.episode_id AS new_id, oldep.episode_id AS old_id
"""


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
                 entity_tau: float = ENTITY_MERGE_TAU,
                 entity_relaxed_tau: float = ENTITY_RELAXED_TAU,
                 pred_tau: float = PRED_MERGE_TAU,
                 prior_lookback_k: int = 5,
                 episode_gate_min_score: float = 0.70,
                 episode_gate_topk: int = 3,
                 episode_gate_winner_takes_all: bool = True):
        self.driver = driver
        self.embedder = embedder
        self.extractor = extractor
        self.conflict_judge = conflict_judge
        self.episode_judge = episode_judge
        # Optional SDR-overlap gate. When set, used instead of the
        # cosine-on-text-emb gate for the episode-level conflict path.
        self.sdr_gate = sdr_gate
        # Optional domain adapter (e.g. KernelTrailerAdapter). Runs
        # BEFORE the LLM gate; if it resolves a trailer reference,
        # we fire SUPERSEDES_EP directly with decided_by="trailer"
        # and skip the LLM judge for that target.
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
            "neo4j_seconds": 0.0,
            "judge_seconds": 0.0,
        }

    def _resolve_or_create_entity(self, sess, *, text: str, emb: list[float],
                                  observed_at: int) -> tuple[str, bool]:
        """Returns (entity_id, was_reused). Strict cosine match
        only — relaxed-tau lookups happen at conflict-search time
        (not entity-create time) to avoid over-merging during
        corpus ingest."""
        rec = sess.run(RESOLVE_ENTITY, emb=emb, tau=self.entity_tau).single()
        if rec is not None:
            return rec["entity_id"], True
        eid = new_id("ent")
        sess.run(CREATE_ENTITY, entity_id=eid, canonical=text,
                 emb=emb, observed_at=observed_at).single()
        return eid, False

    def _resolve_or_create_predicate(self, sess, *, text: str,
                                     emb: list[float],
                                     observed_at: int) -> tuple[str, bool]:
        rec = sess.run(RESOLVE_PRED, emb=emb, tau=self.pred_tau).single()
        if rec is not None:
            return rec["predicate_id"], True
        pid = new_id("pred")
        sess.run(CREATE_PRED, predicate_id=pid, canonical=text,
                 emb=emb, observed_at=observed_at).single()
        return pid, False

    def ingest_episode(self, *, text: str, source: str = "unknown",
                       metadata: Optional[dict] = None,
                       observed_at: Optional[int] = None,
                       episode_id: Optional[str] = None,
                       source_id: Optional[str] = None,
                       kind: Optional[str] = None,
                       conversation_id: Optional[str] = None,
                       conversation_context: Optional[list[str]] = None
                       ) -> IngestResult:
        """
        Ingest a single observation as an Episode.

        Phase-0 additions:
          ``kind``: "authoritative" (Jira/Confluence/Github commit/spec doc)
              or "chat" (Discord/Teams ambient conversation). When None,
              defaults to "authoritative" for back-compat with the
              kernel + synthetic-photon ingest paths that don't pass it.
          ``conversation_id``: groups chat episodes that belong to the
              same thread (channel + idle-window). Authoritative episodes
              don't have one. Used to scope Tier-1 conflict-search.
          ``conversation_context``: prior message texts from the same
              conversation, oldest first, for cross-utterance reference
              resolution at extraction time. Passed verbatim to the
              extractor; pronoun resolution happens in the LLM.

        Conflict-search gating:
          - chat-kind claims only check against other chat claims in
            the same conversation_id (the conversation graph).
          - authoritative-kind claims check against other authoritative
            claims (the global knowledge graph).
          The two tiers don't auto-merge here; cross-tier classification
          (Phase 2) is a separate step.
        """
        t0 = time.time()
        observed_at = observed_at or now_ms()
        episode_id = episode_id or new_id("ep")
        metadata = metadata or {}
        kind = kind or "authoritative"
        # source_id falls back to metadata.sha (legacy), so existing
        # callers still work without a code change.
        if source_id is None:
            source_id = (metadata.get("sha") or "")

        # 0. Episode-level text embedding (used by both the conflict gate
        # and HippoRAG retrieval).
        t = time.time()
        text_emb = self.embedder.embed(text or "")
        self.stats["embed_seconds"] += time.time() - t

        # 1. Extract. For chat-kind episodes, supply the conversation
        # context (prior messages in the same thread) so the LLM can
        # resolve pronouns and accumulate multi-turn claims.
        t = time.time()
        if conversation_context and hasattr(self.extractor, "extract_with_context"):
            claims = self.extractor.extract_with_context(
                text, prior=conversation_context)
        else:
            claims = self.extractor.extract(text)
        self.stats["extract_seconds"] += time.time() - t

        # We DO NOT early-return when claims is empty. The episode-level
        # gate operates purely on the episode text embedding and must run
        # for every observation — even those where triple extraction
        # failed (e.g. revert messages where the LLM declined to extract).

        # 2. Embed all triples
        t = time.time()
        for c in claims:
            c["subject_emb"] = self.embedder.embed(c["subject"])
            c["predicate_emb"] = self.embedder.embed(c["predicate"])
            c["object_emb"] = (self.embedder.embed(c["object"])
                               if c.get("object") else None)
        self.stats["embed_seconds"] += time.time() - t
        new_subject_ids: list[str] = []  # populated below; used by gate
        claim_ids: list[str] = []
        superseded: list[tuple[str, str]] = []

        # 3. Resolve / create entities + predicates, write episode + claim
        # nodes. Done in a single session (one tx per claim for clarity).
        t_neo = time.time()
        with self.driver.session() as sess:
            sess.run(CREATE_EPISODE, episode_id=episode_id,
                     source_id=source_id,
                     text=text,
                     text_emb=text_emb,
                     source=source,
                     kind=kind,
                     conversation_id=conversation_id,
                     metadata=json.dumps(metadata, default=str),
                     observed_at=observed_at)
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
                sess.run(CREATE_CLAIM,
                         claim_id=claim_id,
                         episode_id=episode_id,
                         subject_entity_id=subj_id,
                         object_entity_id=obj_id,
                         predicate_id=pred_id,
                         subject_text=c["subject"],
                         predicate_text=c["predicate"],
                         object_text=c.get("object", ""),
                         subject_emb=c["subject_emb"],
                         predicate_emb=c["predicate_emb"],
                         object_emb=c.get("object_emb"),
                         confidence=c["confidence"],
                         polarity=c["polarity"],
                         valid_from=observed_at,
                         observed_at=observed_at)

                claim_ids.append(claim_id)
                self.stats["claims"] += 1

                # 4. Conflict detection: find prior live claims about the
                # same entity with same canonical predicate; if judge
                # marks any as superseded, write SUPERSEDES + invalidate.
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
                    # Relaxed fallback for short subjects: when no
                    # exact-entity priors exist (typical for casual
                    # phrasings like "Our DB"), search for live claims
                    # whose subject-entity is cosine-near the new
                    # subject. Keeps entity nodes distinct (precision)
                    # while letting conflict-search match wider topic
                    # paraphrases. Only applies for short subjects
                    # since multi-word descriptive subjects already
                    # canonicalize at strict tau.
                    subj_token_count = len(c["subject"].split()) if c.get("subject") else 0
                    if not priors and 0 < subj_token_count <= 3:
                        priors = sess.run(
                            FIND_PRIOR_CLAIMS_RELAXED,
                            subject_emb=c["subject_emb"],
                            predicate_id=pred_id,
                            exclude_claim_id=claim_id,
                            relaxed_tau=self.entity_relaxed_tau,
                            candidate_n=10,
                            k=self.prior_lookback_k,
                            kind=kind,
                            conversation_id=conversation_id,
                        ).data()
                    for p in priors:
                        # Cheap pre-check: if the new object_text is a
                        # trivial paraphrase of the prior — case-insensitive
                        # substring match in either direction — skip the
                        # supersession path entirely. Catches "React" vs
                        # "React + Tanstack Query" and "pagerduty" vs
                        # "PagerDuty primary, Teams webhook secondary"
                        # where the new claim is a less-specific subset of
                        # the prior, not a contradiction.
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
                            sess.run(SUPERSEDE,
                                     new_claim_id=claim_id,
                                     old_claim_id=p["claim_id"],
                                     contradiction_p=verdict.get(
                                         "contradiction_p", 1.0),
                                     rationale=verdict.get(
                                         "rationale", "")[:500],
                                     observed_at=observed_at)
                            superseded.append((claim_id, p["claim_id"]))
                            self.stats["supersedes_edges"] += 1

        # 4.5 Domain adapter (optional). Parse explicit revert
        # references from the episode text and resolve them to existing
        # episodes by source_id prefix. These get a SUPERSEDES_EP edge
        # with decided_by="trailer" — bypassing the LLM gate entirely.
        # Trailer-resolved targets are tracked so the LLM gate can
        # skip them.
        trailer_resolved_episode_ids: set[str] = set()
        trailer_edges_log: list[dict] = []
        if self.domain_adapter is not None:
            # Adapters may use metadata fields (chat reply_to_id,
            # Confluence parent_revision_id, etc.) that aren't in the
            # text body. We merge `source` into the metadata view so
            # multi-source adapters can dispatch to the right
            # per-source adapter without callers having to remember.
            adapter_meta = {**(metadata or {}), "source": source}
            try:
                prefixes = self.domain_adapter.parse_revert_targets(
                    text or "", metadata=adapter_meta)
            except TypeError:
                # Backward-compat: kernel_adapter etc. expect just text.
                prefixes = self.domain_adapter.parse_revert_targets(text or "")
            self.stats["trailer_targets_parsed"] += len(prefixes)
            if prefixes:
                with self.driver.session() as sess:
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
                            sess.run(
                                SUPERSEDE_EPISODE,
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
                            trailer_edges_log.append({
                                "target_episode_id": cand_eid,
                                "target_source_id": r["source_id"],
                                "trailer_prefix": prefix,
                            })
                            self.stats["trailer_edges_written"] += 1
                            self.stats["supersedes_edges"] += 1

        # 5. Episode-level conflict gate. Find prior episodes whose
        # full text is semantically close to the new episode; for each,
        # ask the judge whether the new episode supersedes it.
        # On positive verdicts:
        #   (a) write a SUPERSEDES_EP edge between episodes (always),
        #   (b) invalidate prior live claims that share a subject
        #       entity with new claims, write claim-level SUPERSEDES.
        # The episode-level edge survives even when claim extraction
        # was empty on either side. Targets already resolved via the
        # domain-adapter trailer step above are skipped here so we
        # don't double-write or waste LLM calls on them.
        gate_candidates_log: list[dict] = []
        if self.episode_judge is not None:
            with self.driver.session() as sess:
                if self.sdr_gate is not None:
                    # SDR-overlap path. Returns (episode_id, overlap)
                    # tuples; we re-fetch the text from Neo4j by id
                    # to feed the judge.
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
                    cands = sess.run(
                        FIND_SIMILAR_EPISODES,
                        emb=text_emb,
                        exclude_episode_id=episode_id,
                        k=self.episode_gate_topk,
                        min_score=self.episode_gate_min_score,
                    ).data()
                self.stats["episode_gate_candidates"] += len(cands)

                # Phase 1: ask the judge about every candidate; collect
                # yeses with their cosine scores.
                yes_candidates: list[tuple[dict, dict]] = []  # (cand, verdict)
                for cand in cands:
                    if cand["episode_id"] in trailer_resolved_episode_ids:
                        # Already wrote an authoritative trailer edge to
                        # this candidate; skip the LLM call.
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

                # Phase 2: pick which yeses become real edges.
                # winner_takes_all → only the highest-cosine yes wins
                # (one revert is expected to point at one original).
                # Off → write an edge for every yes.
                if (self.episode_gate_winner_takes_all
                        and yes_candidates):
                    yes_candidates.sort(
                        key=lambda cv: cv[0].get("score", 0.0),
                        reverse=True,
                    )
                    yes_candidates = yes_candidates[:1]

                for cand, verdict in yes_candidates:
                    self.stats["episode_gate_yeses"] += 1
                    # Always write the episode-level edge.
                    sess.run(SUPERSEDE_EPISODE,
                             new_episode_id=episode_id,
                             old_episode_id=cand["episode_id"],
                             contradiction_p=verdict.get(
                                 "contradiction_p", 1.0),
                             rationale=verdict.get("rationale", "")[:500],
                             observed_at=observed_at,
                             cosine_score=cand.get("score", 0.0))
                    # Now try to also lift it to claim level when
                    # there's subject overlap.
                    if not new_subject_ids:
                        continue
                    new_subject_set = set(new_subject_ids)
                    prior_claims = sess.run(
                        FIND_LIVE_CLAIMS_FROM_EPISODE,
                        episode_id=cand["episode_id"],
                    ).data()
                    if not prior_claims:
                        continue
                    # We need entity_ids for prior claims to overlap
                    # with new_subject_set; fetch via separate query.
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
                        # Find the most-recent new claim sharing this
                        # claim's subject; mark it as the superseder.
                        # For simplicity, we use the first new claim
                        # whose subject entity matches.
                        for new_idx, new_subj in enumerate(new_subject_ids):
                            if new_subj is None:
                                continue
                            # We need this new claim's id; claim_ids
                            # is parallel to new_subject_ids by index.
                            new_cid = claim_ids[new_idx]
                            sess.run(SUPERSEDE,
                                     new_claim_id=new_cid,
                                     old_claim_id=pc["claim_id"],
                                     contradiction_p=verdict.get(
                                         "contradiction_p", 1.0),
                                     rationale=("episode_gate: "
                                                + verdict.get(
                                                    "rationale", ""))[:500],
                                     observed_at=observed_at)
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
