"""
HippoRAG 2 retrieval pipeline (AGE/Postgres port).

Pipeline stages — same shape as the Neo4j original:
  1. Recall          — pgvector HNSW on claim_subject_emb returns
                       top-K candidate claims by cosine similarity.
                       (Replaces ``CALL db.index.vector.queryNodes``.)
  2. Recognition     — local LLM reranks the K candidates; unchanged
                       from the original.
  3. Seed extraction — top-N by recognition score → their subject
                       entity vertex_ids become PPR seeds.
  4. PPR             — client-side **networkx** personalized PageRank
                       over the (Claim ⇄ Entity ⇄ Claim) subgraph.
                       Replaces ``gds.pageRank.stream``.
  5. Final ranking   — α·recall + β·recognition + γ·PPR.

PPR scaling note: this runs on the *full* per-project graph, just like
the original. For Driftgraph-scale projects (≤ 100k nodes per project)
networkx.pagerank takes <1s.

The "active" filter (claims with NULL invalidated_at) is applied as
a follow-up after the vec_query call. ``include_superseded=True``
keeps the historical view.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Optional

import requests

from .age_session import Driver

from .embed import Embedder, ENTITY_EMBED_MODEL, ENTITY_EMB_DIM


OLLAMA_URL = "http://localhost:11434"
RECOGNITION_MODEL = "llama3.1:8b"


# ────────────────────────────────────────────────────────────────────
#  Stage 1 — Recall (vec_query + property fetch by id)
# ────────────────────────────────────────────────────────────────────

# Follow-up Cypher that fetches per-claim metadata for the vertex_ids
# returned by sess.vec_query("claim_subject_emb", ...). We MATCH by
# id(c) because the side table key column = AGE vertex_id.
FETCH_CLAIMS_ACTIVE = """
UNWIND $vids AS vid
MATCH (c:Claim) WHERE id(c) = vid AND c.invalidated_at IS NULL
MATCH (c)-[:ABOUT {role: 'subject'}]->(subj:Entity)
MATCH (c)-[:HAS_PREDICATE]->(pred:Predicate)
OPTIONAL MATCH (c)-[:ABOUT {role: 'object'}]->(obj:Entity)
OPTIONAL MATCH (ep:Episode)-[:OBSERVED]->(c)
RETURN id(c) AS vid,
       c.claim_id AS claim_id,
       c.subject_text AS subject_text,
       c.predicate_text AS predicate_text,
       c.object_text AS object_text,
       c.confidence AS confidence,
       c.polarity AS polarity,
       c.observed_at AS observed_at,
       subj.entity_id AS subject_entity_id,
       id(subj) AS subject_vid,
       obj.entity_id AS object_entity_id,
       ep.episode_id AS episode_id
"""

FETCH_CLAIMS_ALL = """
UNWIND $vids AS vid
MATCH (c:Claim) WHERE id(c) = vid
MATCH (c)-[:ABOUT {role: 'subject'}]->(subj:Entity)
MATCH (c)-[:HAS_PREDICATE]->(pred:Predicate)
OPTIONAL MATCH (c)-[:ABOUT {role: 'object'}]->(obj:Entity)
OPTIONAL MATCH (ep:Episode)-[:OBSERVED]->(c)
RETURN id(c) AS vid,
       c.claim_id AS claim_id,
       c.subject_text AS subject_text,
       c.predicate_text AS predicate_text,
       c.object_text AS object_text,
       c.confidence AS confidence,
       c.polarity AS polarity,
       c.observed_at AS observed_at,
       c.invalidated_at AS invalidated_at,
       subj.entity_id AS subject_entity_id,
       id(subj) AS subject_vid,
       obj.entity_id AS object_entity_id,
       ep.episode_id AS episode_id
"""


# ────────────────────────────────────────────────────────────────────
#  Stage 2 — Recognition (LLM-based relevance, unchanged)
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
#  Stage 4 — PPR via networkx (client-side, replaces GDS)
# ────────────────────────────────────────────────────────────────────

# Three small Cypher queries that yield the edges we need to project
# into the networkx graph. UNION is avoided so the queries port
# cleanly into AGE.

PPR_EDGES_ABOUT = """
MATCH (c:Claim)-[:ABOUT]->(e:Entity)
RETURN id(c) AS src_id, id(e) AS dst_id
"""

PPR_EDGES_ABOUT_REVERSE = """
MATCH (c:Claim)-[:ABOUT]->(e:Entity)
RETURN id(e) AS src_id, id(c) AS dst_id
"""

PPR_EDGES_SUPERSEDES = """
MATCH (c1:Claim)-[:SUPERSEDES]->(c2:Claim)
RETURN id(c1) AS src_id, id(c2) AS dst_id
"""

# Resolve entity_id strings (e.g. "ent_abc123...") to AGE vertex_ids
# so we can seed PPR.
RESOLVE_ENTITY_VIDS = """
UNWIND $ids AS eid
MATCH (e:Entity {entity_id: eid})
RETURN id(e) AS vid, e.entity_id AS entity_id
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
                 entity_embedder: Embedder | None = None,
                 recall_k: int = 50,
                 seed_top_n: int = 8,
                 final_k: int = 20,
                 alpha_recall: float = 0.4,
                 alpha_recog: float = 0.3,
                 alpha_ppr: float = 0.3,
                 database: str | None = None):
        self.driver = driver
        self.database = database
        # ``embedder`` (nomic) is kept for any future long-text path
        # (e.g. recall over episode_text_emb). The recall stage hits
        # claim_subject_emb which is mxbai-1024d, so the query needs
        # the entity embedder. Auto-build if not supplied.
        self.embedder = embedder
        if entity_embedder is None:
            entity_embedder = Embedder(
                model=ENTITY_EMBED_MODEL,
                endpoint=embedder.endpoint,
                expected_dim=ENTITY_EMB_DIM,
            )
        self.entity_embedder = entity_embedder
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

    def session(self):
        if self.database:
            return self.driver.session(graph=self.database)
        return self.driver.session()

    # -- Stage 1 --------------------------------------------------

    def _recall(self, sess, query_emb, *, include_superseded: bool):
        """Two-step: pgvector recall by claim_subject_emb, then
        Cypher fetch of per-claim metadata for the returned vertex_ids.
        Active filter is in the fetch query so we don't waste an
        HNSW slot on invalidated claims."""
        hits = sess.vec_query(
            "claim_subject_emb", query_emb, k=self.recall_k
        )
        if not hits:
            return []
        # Build a score map so we can attach the recall score to the
        # Cypher result.
        score_by_vid = {vid: score for vid, score in hits}
        vids = [vid for vid, _ in hits]
        cypher = FETCH_CLAIMS_ALL if include_superseded else FETCH_CLAIMS_ACTIVE
        rows = sess.run(cypher, vids=vids).data()
        for r in rows:
            r["recall_score"] = score_by_vid.get(int(r["vid"]), 0.0)
        rows.sort(key=lambda r: r["recall_score"], reverse=True)
        return rows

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
        if len(scores) < len(claims):
            scores += [0.5] * (len(claims) - len(scores))
        return scores[:len(claims)]

    # -- Stage 3 + 4 ----------------------------------------------

    def _ppr(self, sess, *, seed_entity_ids: list[str],
             include_supersedes: bool = True) -> dict:
        """Run client-side personalized PageRank seeded by the given
        entity_ids. Returns ``{claim_id: ppr_score}``.

        ``include_supersedes`` — if False, SUPERSEDES edges are dropped
        from the PPR projection. Used by ablation arms that want to
        test whether supersession topology contributes to retrieval.

        Process:
          1. Resolve seed entity_ids to AGE vertex_ids.
          2. Pull all (Claim ⇄ Entity) and (optionally
             Claim → SUPERSEDES → Claim) edges. ABOUT is emitted in
             both directions to make it effectively undirected for PPR
             purposes (matches the original GDS projection).
          3. Build a networkx.DiGraph.
          4. Personalize on the seed vertex_ids, run nx.pagerank.
          5. Map back to claim_ids — we score Entity nodes too but
             only return Claim scores since the downstream ranker
             cares about claims.
        """
        if not seed_entity_ids:
            return {}

        # 1. Resolve entity_id strings → AGE vertex_ids.
        rows = sess.run(
            RESOLVE_ENTITY_VIDS, ids=seed_entity_ids
        ).data()
        seed_vids = [int(r["vid"]) for r in rows]
        if not seed_vids:
            return {}

        # 2. Pull edges. We don't union in Cypher (AGE compatibility);
        # small queries + concatenate.
        about = sess.run(PPR_EDGES_ABOUT).data()
        about_rev = sess.run(PPR_EDGES_ABOUT_REVERSE).data()
        if include_supersedes:
            supersedes = sess.run(PPR_EDGES_SUPERSEDES).data()
        else:
            supersedes = []

        # 3. Build graph. SUPERSEDES gets a lower weight (0.5) than the
        # ABOUT/reverse pair (1.0 each); matches the original GDS
        # projection's relationship weights.
        import networkx as nx
        g = nx.DiGraph()
        for r in about:
            g.add_edge(int(r["src_id"]), int(r["dst_id"]), weight=1.0)
        for r in about_rev:
            g.add_edge(int(r["src_id"]), int(r["dst_id"]), weight=1.0)
        for r in supersedes:
            g.add_edge(int(r["src_id"]), int(r["dst_id"]), weight=0.5)

        if g.number_of_nodes() == 0:
            return {}

        # 4. Personalize on seeds.
        personalization = {n: 0.0 for n in g.nodes()}
        any_seed_in_graph = False
        for vid in seed_vids:
            if vid in personalization:
                personalization[vid] = 1.0
                any_seed_in_graph = True
        if not any_seed_in_graph:
            personalization = None

        try:
            scores = nx.pagerank(
                g,
                alpha=0.85,
                personalization=personalization,
                max_iter=30,
                weight="weight",
            )
        except nx.PowerIterationFailedConvergence:
            # Fall back to non-personalized PPR.
            scores = nx.pagerank(
                g, alpha=0.85, max_iter=100, weight="weight"
            )

        # 5. Filter to Claim vertices only and map vid → claim_id.
        claim_vids = [vid for vid, _ in scores.items()]
        if not claim_vids:
            return {}
        claim_rows = sess.run(
            "UNWIND $vids AS vid MATCH (c:Claim) WHERE id(c) = vid "
            "RETURN id(c) AS vid, c.claim_id AS claim_id",
            vids=claim_vids,
        ).data()
        vid_to_cid = {int(r["vid"]): r["claim_id"] for r in claim_rows}
        return {
            vid_to_cid[vid]: score
            for vid, score in scores.items()
            if vid in vid_to_cid
        }

    # -- Public ---------------------------------------------------

    def query(self, question: str, *,
              include_superseded: bool = False,
              include_supersedes_in_ppr: bool = True
              ) -> list[RetrievalResult]:
        """Run the HippoRAG pipeline.

        ``include_superseded`` — if False (default), the recall stage
        filters out claims with non-NULL ``invalidated_at``. This is the
        bitemporal active filter.

        ``include_supersedes_in_ppr`` — if False, the PPR projection
        drops SUPERSEDES edges. Combined with ``include_superseded=True``
        this gives a non-bitemporal "vanilla graph RAG" read path.
        Used by the bitemporal-ablation experiment (eval_bitemporal.py).
        """
        self.stats["queries"] += 1
        # Recall hits claim_subject_emb (mxbai 1024-d) — query through
        # the entity embedder to match the side table's vector space.
        q_emb = self.entity_embedder.embed(question)
        with self.session() as sess:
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

            ranked = sorted(
                candidates,
                key=lambda c: (c["recognition_score"], c["recall_score"]),
                reverse=True,
            )
            seeds = [r["subject_entity_id"]
                     for r in ranked[:self.seed_top_n]]

            t = time.time()
            ppr_scores = self._ppr(
                sess, seed_entity_ids=seeds,
                include_supersedes=include_supersedes_in_ppr,
            )
            self.stats["ppr_seconds"] += time.time() - t

            if ppr_scores:
                vals = list(ppr_scores.values())
                vmin, vmax = min(vals), max(vals)
                if vmax > vmin:
                    rng = vmax - vmin
                    ppr_norm = {k: (v - vmin) / rng
                                for k, v in ppr_scores.items()}
                else:
                    # All PPR scores equal (e.g. seeds in disjoint
                    # components). The signal is "uniformly relevant";
                    # mapping to all-zero would drop the PPR term
                    # entirely. Map to all-ones so PPR still
                    # contributes its alpha share to the final score.
                    ppr_norm = {k: 1.0 for k in ppr_scores}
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
