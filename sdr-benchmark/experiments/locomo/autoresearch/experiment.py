# iter 1: rerank expanded dia_ids by cosine over memory.embeddings (hybrid SDR+dense)
# iter 6: blend SDR node score + cosine (0.3*sdr + 0.7*cos) for final ranking
# iter 10: also include 1-hop neighbors (for top half of candidates) with score discount
# iter 14: use session_num as label instead of speaker (session drift, not speaker alternation)
# iter 17: prepend speaker+session to text for richer embeddings
# iter 23: speaker said "<text>" format for more natural-language embeddings
# iter 25: NUM_ACTIVE=200 (try denser SDRs now that text has changed)
"""
Agent-editable experiment file.

The agent improves THIS FILE (and only this file). Everything else in
autoresearch/ is fixed. run.py imports two functions by name:

    build_memory(episodes, embedder) -> memory object
        Takes a list of {dia_id, speaker, text, session_num, timestamp}
        and a sentence-transformers embedder, returns an object the
        retrieve() function can consume.

    retrieve(memory, question, embedder, k) -> list[str]
        Returns up to k dia_ids, best first.

The evaluation metric (Recall@k on LoCoMo QA evidence) lives in run.py
and is NOT modifiable.

This baseline wraps the SDRGraphMemory architecture from the paper —
the same port used in phase1.py — so the initial SCORE matches the
starting point in phase1_results_k10.json.

Feel free to rewrite any of this: change the encoder, the graph update
rules, the retrieval strategy. New functions are allowed. New imports
are allowed. Only the two public symbols above must remain.
"""

from dataclasses import dataclass
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

# Parent sdr-benchmark/ is already on sys.path (run.py adds it).
from encoder import ContrastiveSDREncoder
from graph_memory import SDRGraphMemory


# ──────────────────────────────────────────────────────────────────────
#  Hyperparameters (agent can freely change these)
#  Starting values = best found by sweep_phase1.py on 10-convo LoCoMo:
#    match_threshold=0.05, num_active=160, novelty_threshold=0.30
#  → overall SCORE=-0.004 (tied with RAG), multi-hop +0.087 above RAG.
# ──────────────────────────────────────────────────────────────────────

SDR_DIM          = 2048
NUM_ACTIVE       = 200      # raised from 160 (iter 25)
WHITEN_DIM       = 256
MATCH_THRESHOLD  = 0.05     # lowered from 0.20 (sweep: small gain)
NOVELTY_THRESHOLD = 0.30    # lowered from 0.40 (sweep: +1 pt)
LEARNING_RATE    = 0.005
SPAWN_CONNECT_K  = 5
CONFUSION_PENALTY = 0.05
SEED             = 42


# ──────────────────────────────────────────────────────────────────────
#  Memory object
# ──────────────────────────────────────────────────────────────────────

@dataclass
class Memory:
    graph: SDRGraphMemory
    sdr_enc: ContrastiveSDREncoder
    node_to_dias: dict
    embeddings: np.ndarray  # keep raw for possible reranking
    dia_to_idx: dict        # dia_id -> row index in embeddings
    embeddings_norm: np.ndarray  # L2-normalized embeddings

    @property
    def num_nodes(self):
        return self.graph.num_nodes


# ──────────────────────────────────────────────────────────────────────
#  Public API — run.py calls these two functions
# ──────────────────────────────────────────────────────────────────────

def build_memory(episodes, embedder) -> Memory:
    texts = [f"{e['speaker']} said: {e['text']}" for e in episodes]
    feats = embedder.encode(
        texts, convert_to_numpy=True, normalize_embeddings=False,
        show_progress_bar=False,
    ).astype(np.float32)

    sdr_enc = ContrastiveSDREncoder(
        input_dim=feats.shape[1],
        sdr_dim=SDR_DIM,
        num_active=NUM_ACTIVE,
        whiten_components=min(WHITEN_DIM, feats.shape[1] - 1),
        contrastive_lr=0.0,
        online_whitening=False,
        seed=SEED,
    )
    sdr_enc.fit(feats)

    graph = SDRGraphMemory(
        sdr_dim=SDR_DIM,
        match_threshold=MATCH_THRESHOLD,
        novelty_threshold=NOVELTY_THRESHOLD,
        max_neighbors=10,
        learning_rate=LEARNING_RATE,
        spawn_connect_k=SPAWN_CONNECT_K,
        confusion_penalty=CONFUSION_PENALTY,
        prune_after=10**9,
        prune_min_hits=1,
        seed=SEED,
    )

    # session_num label: confusion detection fires on cross-session drift.
    node_to_dias: dict = defaultdict(list)
    dia_to_idx: dict = {}
    for idx, ep in enumerate(episodes):
        sdr = sdr_enc.encode(feats[idx])
        label = int(ep.get("session_num", 0))
        graph.learn(sdr, label=label, raw_feature=feats[idx])
        best = graph._find_nearest(sdr, k=1)
        if best:
            node_to_dias[best[0][0]].append(ep["dia_id"])
        dia_to_idx[ep["dia_id"]] = idx

    norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8
    embeddings_norm = feats / norms

    return Memory(graph=graph, sdr_enc=sdr_enc,
                  node_to_dias=node_to_dias, embeddings=feats,
                  dia_to_idx=dia_to_idx, embeddings_norm=embeddings_norm)


def retrieve(memory: Memory, question: str, embedder, k: int = 10):
    q_feat = embedder.encode(
        [question], convert_to_numpy=True, normalize_embeddings=False,
        show_progress_bar=False,
    )[0].astype(np.float32)
    q_sdr = memory.sdr_enc.encode(q_feat)
    # Overfetch candidate nodes to give the reranker more to work with.
    top = memory.graph._find_nearest(q_sdr, k=max(k * 3, 30))
    cand_dias = []
    cand_sdr_scores = []
    seen = set()
    # First pass: direct hits.
    for node_id, score in top:
        for d in memory.node_to_dias.get(node_id, []):
            if d not in seen:
                seen.add(d)
                cand_dias.append(d)
                cand_sdr_scores.append(score)
    # Second pass: 1-hop neighbors of the TOP few nodes, discounted.
    nbr_cap = max(1, len(top) // 3)
    for node_id, score in top[:nbr_cap]:
        if not memory.graph.graph.has_node(node_id):
            continue
        for nb in memory.graph.graph.neighbors(node_id):
            for d in memory.node_to_dias.get(nb, []):
                if d not in seen:
                    seen.add(d)
                    cand_dias.append(d)
                    cand_sdr_scores.append(score * 0.5)
    if not cand_dias:
        return []
    # Blend SDR node match score with cosine over sentence embeddings.
    q_n = q_feat / (np.linalg.norm(q_feat) + 1e-8)
    idxs = np.array([memory.dia_to_idx[d] for d in cand_dias])
    cos = memory.embeddings_norm[idxs] @ q_n
    sdr_scores = np.array(cand_sdr_scores, dtype=np.float32)
    # Normalize each to [0,1] range
    if cos.max() > cos.min():
        cos_n = (cos - cos.min()) / (cos.max() - cos.min() + 1e-8)
    else:
        cos_n = np.zeros_like(cos)
    if sdr_scores.max() > sdr_scores.min():
        sdr_n = (sdr_scores - sdr_scores.min()) / (sdr_scores.max() - sdr_scores.min() + 1e-8)
    else:
        sdr_n = np.zeros_like(sdr_scores)
    final = 0.3 * sdr_n + 0.7 * cos_n
    order = np.argsort(-final)
    return [cand_dias[i] for i in order[:k]]
