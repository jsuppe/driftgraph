"""
HippoRAG 2 retrieval pipeline (V1-day slice).

Stages:
  1. Recall          — vector search on Claim.subject_emb returns top-K
                       candidate claims by cosine similarity.
  2. Recognition     — local LLM reranks the K candidates against the
                       query, returning ranks/scores. (V1-day: a simple
                       relevance score per candidate.)
  3. Seed extraction — pick the top-N reranked claims; their subject
                       entities become PPR seeds.
  4. PPR             — Personalized PageRank via GDS over a Cypher
                       projection of the entity-claim graph; seed
                       weights are normalized recognition scores.
  5. Final ranking   — combine PPR score over claims (lifted from
                       entities) with recall score.

The "active" filter (claims with NULL invalidated_at) is applied in
Stage 1, so retrieval defaults to the current world state.
``include_superseded=True`` keeps the historical view.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Optional

import requests

from neo4j import Driver

from .embed import Embedder


OLLAMA_URL = "http://localhost:11434"
RECOGNITION_MODEL = "llama3.1:8b"


# ────────────────────────────────────────────────────────────────────
#  Stage 1 — Recall
# ────────────────────────────────────────────────────────────────────

RECALL_ACTIVE = """
CALL db.index.vector.queryNodes('claim_subject_vec', $k, $emb)
YIELD node, score
WHERE node.invalidated_at IS NULL
WITH node AS c, score
MATCH (c)-[:ABOUT {role: 'subject'}]->(subj:Entity)
MATCH (c)-[:HAS_PREDICATE]->(pred:Predicate)
OPTIONAL MATCH (c)-[:ABOUT {role: 'object'}]->(obj:Entity)
OPTIONAL MATCH (ep:Episode)-[:OBSERVED]->(c)
RETURN c.claim_id AS claim_id,
       c.subject_text AS subject_text,
       c.predicate_text AS predicate_text,
       c.object_text AS object_text,
       c.confidence AS confidence,
       c.polarity AS polarity,
       c.observed_at AS observed_at,
       subj.entity_id AS subject_entity_id,
       obj.entity_id AS object_entity_id,
       ep.episode_id AS episode_id,
       score AS recall_score
ORDER BY score DESC
"""

RECALL_ALL = """
CALL db.index.vector.queryNodes('claim_subject_vec', $k, $emb)
YIELD node, score
WITH node AS c, score
MATCH (c)-[:ABOUT {role: 'subject'}]->(subj:Entity)
MATCH (c)-[:HAS_PREDICATE]->(pred:Predicate)
OPTIONAL MATCH (c)-[:ABOUT {role: 'object'}]->(obj:Entity)
OPTIONAL MATCH (ep:Episode)-[:OBSERVED]->(c)
RETURN c.claim_id AS claim_id,
       c.subject_text AS subject_text,
       c.predicate_text AS predicate_text,
       c.object_text AS object_text,
       c.confidence AS confidence,
       c.polarity AS polarity,
       c.observed_at AS observed_at,
       c.invalidated_at AS invalidated_at,
       subj.entity_id AS subject_entity_id,
       obj.entity_id AS object_entity_id,
       ep.episode_id AS episode_id,
       score AS recall_score
ORDER BY score DESC
"""


# ────────────────────────────────────────────────────────────────────
#  Stage 2 — Recognition (LLM-based relevance)
# ────────────────────────────────────────────────────────────────────

RECOGNITION_PROMPT = """You are filtering retrieved facts for relevance to a user's question.

QUESTION: {question}

For each FACT below, decide a relevance score 0–10 (0 = unrelated,
10 = directly answers the question). Reply ONLY with a JSON array of
integers in the same order as the facts.

FACTS:
{fact_list}

JSON:"""


def _format_facts(claims: list[dict]) -> str:
    lines = []
    for i, c in enumerate(claims):
        polarity = "" if c["polarity"] == "positive" else " (NEGATED)"
        lines.append(
            f"{i+1}. {c['subject_text']} -[{c['predicate_text']}]-> "
            f"{c['object_text']}{polarity}"
        )
    return "\n".join(lines)


# ────────────────────────────────────────────────────────────────────
#  Stage 4 — PPR via GDS
# ────────────────────────────────────────────────────────────────────

# Project the entity-claim graph for PPR. Cypher projection so we can
# tune node/edge filters without restarting Neo4j.
# We make the graph undirected for Entity<->Claim by emitting both
# directions; SUPERSEDES is kept directional with a lower weight.
_NODE_CYPHER = (
    "MATCH (n) WHERE n:Entity OR n:Claim "
    "RETURN id(n) AS id, labels(n) AS labels"
)
_REL_CYPHER = (
    "MATCH (c:Claim)-[:ABOUT]->(e:Entity) "
    "RETURN id(c) AS source, id(e) AS target, 1.0 AS weight "
    "UNION "
    "MATCH (e:Entity)<-[:ABOUT]-(c:Claim) "
    "RETURN id(e) AS source, id(c) AS target, 1.0 AS weight "
    "UNION "
    "MATCH (c1:Claim)-[:SUPERSEDES]->(c2:Claim) "
    "RETURN id(c1) AS source, id(c2) AS target, 0.5 AS weight"
)
PROJECT_GRAPH = (
    "CALL gds.graph.project.cypher($name, $node_q, $rel_q) "
    "YIELD graphName, nodeCount, relationshipCount"
)

DROP_GRAPH = """
CALL gds.graph.drop($name, false) YIELD graphName
"""

# Run PPR with seed weights and stream results.
RUN_PPR = """
CALL gds.pageRank.stream($graph_name, {
    sourceNodes: $source_node_ids,
    maxIterations: 30,
    dampingFactor: 0.85,
    relationshipWeightProperty: 'weight'
})
YIELD nodeId, score
WITH gds.util.asNode(nodeId) AS node, score
WHERE node:Claim
RETURN node.claim_id AS claim_id, score AS ppr_score
ORDER BY score DESC
"""


# ────────────────────────────────────────────────────────────────────
#  Retriever
# ────────────────────────────────────────────────────────────────────

@dataclass
class RetrievalResult:
    claim_id: str
    subject_text: str
    predicate_text: str
    object_text: str
    polarity: str
    episode_id: Optional[str]
    recall_score: float
    recognition_score: float
    ppr_score: float
    final_score: float
    invalidated_at: Optional[int] = None


class HippoRetriever:
    def __init__(self, driver: Driver, embedder: Embedder,
                 recognition_model: str = RECOGNITION_MODEL,
                 ollama_endpoint: str = OLLAMA_URL,
                 ollama_timeout: float = 60.0,
                 ollama_keep_alive: str = "30m",
                 recall_k: int = 50,
                 seed_top_n: int = 8,
                 final_k: int = 20,
                 alpha_recall: float = 0.4,
                 alpha_recog: float = 0.3,
                 alpha_ppr: float = 0.3):
        self.driver = driver
        self.embedder = embedder
        self.recognition_model = recognition_model
        self.ollama_endpoint = ollama_endpoint.rstrip("/")
        self.ollama_timeout = ollama_timeout
        self.ollama_keep_alive = ollama_keep_alive
        self.recall_k = recall_k
        self.seed_top_n = seed_top_n
        self.final_k = final_k
        self.alpha_recall = alpha_recall
        self.alpha_recog = alpha_recog
        self.alpha_ppr = alpha_ppr
        self.stats = {"queries": 0, "recall_seconds": 0.0,
                      "recognition_seconds": 0.0, "ppr_seconds": 0.0}

    # -- Stage 1 --------------------------------------------------

    def _recall(self, sess, query_emb, *, include_superseded: bool):
        cypher = RECALL_ALL if include_superseded else RECALL_ACTIVE
        return sess.run(cypher, emb=query_emb, k=self.recall_k).data()

    # -- Stage 2 --------------------------------------------------

    def _recognition(self, question: str, claims: list[dict]) -> list[float]:
        """Returns one relevance score per claim, in [0, 1]."""
        if not claims:
            return []
        prompt = RECOGNITION_PROMPT.format(
            question=question,
            fact_list=_format_facts(claims),
        )
        try:
            r = requests.post(
                f"{self.ollama_endpoint}/api/generate",
                json={
                    "model": self.recognition_model,
                    "prompt": prompt,
                    "stream": False,
                    "keep_alive": self.ollama_keep_alive,
                    "options": {"temperature": 0.0, "num_predict": 256},
                },
                timeout=self.ollama_timeout,
            )
            r.raise_for_status()
            ans = (r.json().get("response") or "").strip()
        except Exception:
            return [0.5] * len(claims)
        # Find first JSON array in ans
        start = ans.find("[")
        end = ans.rfind("]")
        if start < 0 or end <= start:
            return [0.5] * len(claims)
        try:
            arr = json.loads(ans[start:end + 1])
        except json.JSONDecodeError:
            return [0.5] * len(claims)
        scores = []
        for v in arr:
            try:
                scores.append(max(0.0, min(1.0, float(v) / 10.0)))
            except (TypeError, ValueError):
                scores.append(0.5)
        # Pad / truncate.
        if len(scores) < len(claims):
            scores += [0.5] * (len(claims) - len(scores))
        return scores[:len(claims)]

    # -- Stage 3 + 4 ----------------------------------------------

    def _ppr(self, sess, *, seed_entity_ids: list[str]) -> dict:
        """Run PPR seeded by the given entity_ids; return dict
        claim_id -> ppr_score."""
        if not seed_entity_ids:
            return {}
        graph_name = f"hippo_{uuid.uuid4().hex[:12]}"
        try:
            sess.run(PROJECT_GRAPH, name=graph_name,
                     node_q=_NODE_CYPHER, rel_q=_REL_CYPHER).consume()
            # Resolve entity_ids to internal node ids (gds wants ints).
            seed_internal = sess.run(
                "MATCH (e:Entity) WHERE e.entity_id IN $ids "
                "RETURN id(e) AS nid",
                ids=seed_entity_ids,
            ).value("nid")
            if not seed_internal:
                return {}
            rows = sess.run(
                RUN_PPR, graph_name=graph_name,
                source_node_ids=seed_internal,
            ).data()
        finally:
            try:
                sess.run(DROP_GRAPH, name=graph_name).consume()
            except Exception:
                pass
        return {r["claim_id"]: r["ppr_score"] for r in rows}

    # -- Public ---------------------------------------------------

    def query(self, question: str, *,
              include_superseded: bool = False) -> list[RetrievalResult]:
        self.stats["queries"] += 1
        q_emb = self.embedder.embed(question)
        with self.driver.session() as sess:
            t = time.time()
            candidates = self._recall(sess, q_emb,
                                      include_superseded=include_superseded)
            self.stats["recall_seconds"] += time.time() - t

            if not candidates:
                return []

            t = time.time()
            recog_scores = self._recognition(question, candidates)
            self.stats["recognition_seconds"] += time.time() - t

            for c, s in zip(candidates, recog_scores):
                c["recognition_score"] = s

            # Seeds = top-N by recognition (fallback: recall).
            ranked = sorted(
                candidates,
                key=lambda c: (c["recognition_score"], c["recall_score"]),
                reverse=True,
            )
            seeds = [r["subject_entity_id"]
                     for r in ranked[:self.seed_top_n]]

            t = time.time()
            ppr_scores = self._ppr(sess, seed_entity_ids=seeds)
            self.stats["ppr_seconds"] += time.time() - t

            # Min-max normalize PPR scores so they're in [0, 1].
            if ppr_scores:
                vals = list(ppr_scores.values())
                vmin, vmax = min(vals), max(vals)
                rng = vmax - vmin if vmax > vmin else 1.0
                ppr_norm = {k: (v - vmin) / rng
                            for k, v in ppr_scores.items()}
            else:
                ppr_norm = {}

            results: list[RetrievalResult] = []
            for c in candidates:
                ppr_s = ppr_norm.get(c["claim_id"], 0.0)
                final = (self.alpha_recall * c["recall_score"]
                         + self.alpha_recog * c["recognition_score"]
                         + self.alpha_ppr * ppr_s)
                results.append(RetrievalResult(
                    claim_id=c["claim_id"],
                    subject_text=c["subject_text"],
                    predicate_text=c["predicate_text"],
                    object_text=c["object_text"] or "",
                    polarity=c["polarity"],
                    episode_id=c.get("episode_id"),
                    recall_score=c["recall_score"],
                    recognition_score=c["recognition_score"],
                    ppr_score=ppr_s,
                    final_score=final,
                    invalidated_at=c.get("invalidated_at"),
                ))
            results.sort(key=lambda r: r.final_score, reverse=True)
            return results[:self.final_k]
