#!/usr/bin/env python3
"""
LongMemEval Phase 1 — SDR Graph Memory vs. RAG on the benchmark that
explicitly tests knowledge-update drift.

Each of the 500 LongMemEval_S instances gets its own memory built from
~500 conversation turns; we then ask the instance's single question and
check whether the evidence turns (flagged `has_answer: true`) are
surfaced in top-k.

Loader + pipeline adapts the LoCoMo phase1 port, using the same
SDRGraphMemory from the paper. Starts from the autoresearch-tuned
config:

    NUM_ACTIVE=200, MATCH_THRESHOLD=0.05, NOVELTY_THRESHOLD=0.30,
    cosine rerank over candidates + 1-hop graph walk expansion,
    speaker prefix applied to both the graph and the RAG baseline
    (fair comparison — the harness computes the RAG cosine over the
    same embeddings the graph consumes).

Usage:
    python phase1.py --n 20             # smoke test on 20 instances
    python phase1.py                    # full 500 instances
    python phase1.py --category knowledge-update   # only drift questions
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SDR_BENCH = HERE.parent.parent
sys.path.insert(0, str(SDR_BENCH))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from encoder import ContrastiveSDREncoder    # noqa: E402
from graph_memory import SDRGraphMemory      # noqa: E402

DATA_PATH = HERE / "data" / "longmemeval_s.json"

# Tuned config from Phase-2 (LoCoMo autoresearch + fairness fix).
SDR_DIM = 2048
NUM_ACTIVE = 200
WHITEN_DIM = 256
MATCH_THRESHOLD = 0.05
NOVELTY_THRESHOLD = 0.30
LEARNING_RATE = 0.005
SPAWN_CONNECT_K = 5
CONFUSION_PENALTY = 0.05
SEED = 42


# ──────────────────────────────────────────────────────────────────────
#  Loader
# ──────────────────────────────────────────────────────────────────────

def flatten_instance(inst: dict) -> tuple[list[dict], list[str], str]:
    """
    Turn one LongMemEval instance into:
      episodes  — flat list of {id, role, text, session_id, session_idx,
                                turn_idx, timestamp, is_evidence}
      evidence  — list of episode IDs with has_answer=true
      question_type — one of the 6 categories (for scoring)

    Episode ID format: "{session_id}:t{turn_idx}"
    """
    episodes = []
    evidence = []
    session_ids = inst["haystack_session_ids"]
    session_dates = inst.get("haystack_dates", [""] * len(session_ids))
    sessions = inst["haystack_sessions"]

    for s_idx, (sid, sdate, sess) in enumerate(
            zip(session_ids, session_dates, sessions)):
        for t_idx, turn in enumerate(sess):
            content = turn.get("content")
            role = turn.get("role", "")
            if not content:
                continue
            is_evidence = bool(turn.get("has_answer", False))
            ep_id = f"{sid}:t{t_idx}"
            episodes.append({
                "id": ep_id,
                "role": role,
                "text": content,
                "session_id": sid,
                "session_idx": s_idx,
                "turn_idx": t_idx,
                "timestamp": sdate,
                "is_evidence": is_evidence,
            })
            if is_evidence:
                evidence.append(ep_id)

    return episodes, evidence, inst["question_type"]


# ──────────────────────────────────────────────────────────────────────
#  Encoder
# ──────────────────────────────────────────────────────────────────────

def load_embedder(model_name="sentence-transformers/all-MiniLM-L6-v2"):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("ERROR: sentence-transformers not installed.", file=sys.stderr)
        sys.exit(1)
    return SentenceTransformer(model_name)


def embed(embedder, texts: list[str]) -> np.ndarray:
    return embedder.encode(
        texts, convert_to_numpy=True, normalize_embeddings=False,
        show_progress_bar=False,
    ).astype(np.float32)


def preprocess_text(ep: dict) -> str:
    """Role-prefixed text. Same format used for both graph and RAG paths."""
    return f"{ep['role']} said: {ep['text']}"


# ──────────────────────────────────────────────────────────────────────
#  Memory
# ──────────────────────────────────────────────────────────────────────

@dataclass
class Memory:
    graph: SDRGraphMemory
    sdr_enc: ContrastiveSDREncoder
    node_to_ids: dict
    embeddings: np.ndarray
    id_to_idx: dict
    embeddings_norm: np.ndarray

    @property
    def num_nodes(self):
        return self.graph.num_nodes


def build_memory(episodes: list[dict], embedder, use_label: bool = True) -> Memory:
    texts = [preprocess_text(e) for e in episodes]
    feats = embed(embedder, texts)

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

    # Use session_idx as label so cross-session contradictions trigger
    # confusion detection. For knowledge-update questions, a revised user
    # statement typically lives in a later session than the original —
    # so their SDRs matching but their session labels differing is
    # exactly the signal confusion detection is meant to flag.
    node_to_ids: dict = defaultdict(list)
    id_to_idx: dict = {}
    for idx, ep in enumerate(episodes):
        sdr = sdr_enc.encode(feats[idx])
        # label=None disables confusion detection (all labels match).
        label = ep["session_idx"] if use_label else None
        graph.learn(sdr, label=label, raw_feature=feats[idx])
        best = graph._find_nearest(sdr, k=1)
        if best:
            node_to_ids[best[0][0]].append(ep["id"])
        id_to_idx[ep["id"]] = idx

    norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8
    embeddings_norm = feats / norms

    return Memory(graph=graph, sdr_enc=sdr_enc,
                  node_to_ids=node_to_ids, embeddings=feats,
                  id_to_idx=id_to_idx, embeddings_norm=embeddings_norm)


# ──────────────────────────────────────────────────────────────────────
#  Retrieval (ported from the tuned autoresearch experiment)
# ──────────────────────────────────────────────────────────────────────

def retrieve_graph(memory: Memory, question: str, embedder, k: int = 10):
    q_feat = embed(embedder, [question])[0]
    q_sdr = memory.sdr_enc.encode(q_feat)
    top = memory.graph._find_nearest(q_sdr, k=max(k * 3, 30))
    cand_ids, cand_sdr_scores = [], []
    seen = set()
    for node_id, score in top:
        for d in memory.node_to_ids.get(node_id, []):
            if d not in seen:
                seen.add(d)
                cand_ids.append(d)
                cand_sdr_scores.append(score)
    # 1-hop neighbor expansion from the top third of candidate nodes.
    nbr_cap = max(1, len(top) // 3)
    for node_id, score in top[:nbr_cap]:
        if not memory.graph.graph.has_node(node_id):
            continue
        for nb in memory.graph.graph.neighbors(node_id):
            for d in memory.node_to_ids.get(nb, []):
                if d not in seen:
                    seen.add(d)
                    cand_ids.append(d)
                    cand_sdr_scores.append(score * 0.5)
    if not cand_ids:
        return []
    # Blend SDR score with cosine rerank.
    q_n = q_feat / (np.linalg.norm(q_feat) + 1e-8)
    idxs = np.array([memory.id_to_idx[d] for d in cand_ids])
    cos = memory.embeddings_norm[idxs] @ q_n
    sdr_scores = np.array(cand_sdr_scores, dtype=np.float32)
    cos_n = (cos - cos.min()) / (cos.max() - cos.min() + 1e-8) \
        if cos.max() > cos.min() else np.zeros_like(cos)
    sdr_n = (sdr_scores - sdr_scores.min()) / (sdr_scores.max() - sdr_scores.min() + 1e-8) \
        if sdr_scores.max() > sdr_scores.min() else np.zeros_like(sdr_scores)
    final = 0.3 * sdr_n + 0.7 * cos_n
    order = np.argsort(-final)
    return [cand_ids[i] for i in order[:k]]


def retrieve_rag(memory: Memory, question: str, embedder, k: int = 10):
    """Flat cosine baseline using the SAME embeddings as the graph."""
    q_feat = embed(embedder, [question])[0]
    q_n = q_feat / (np.linalg.norm(q_feat) + 1e-8)
    scores = memory.embeddings_norm @ q_n
    top_idx = np.argsort(scores)[-k:][::-1]
    # Map row index → episode id via id_to_idx (inverted).
    idx_to_id = {v: k for k, v in memory.id_to_idx.items()}
    return [idx_to_id[i] for i in top_idx]


def recall_at_k(retrieved: list[str], evidence: list[str]) -> float | None:
    if not evidence:
        return None
    hit = len(set(evidence) & set(retrieved))
    return hit / len(evidence)


# ──────────────────────────────────────────────────────────────────────
#  Driver
# ──────────────────────────────────────────────────────────────────────

def main(args):
    print(f"Loading LongMemEval-S from {DATA_PATH}...", flush=True)
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    print(f"  {len(data)} instances loaded.", flush=True)

    if args.category:
        data = [x for x in data if x["question_type"] == args.category]
        print(f"  filtered to category={args.category}: {len(data)} instances",
              flush=True)

    if args.n:
        data = data[:args.n]
        print(f"  restricted to first {args.n}", flush=True)

    embedder = load_embedder()

    graph_scores_by_cat: dict = defaultdict(list)
    rag_scores_by_cat: dict = defaultdict(list)
    comps = []
    confusion_events = []
    per_instance = []

    t0 = time.time()
    for i, inst in enumerate(data):
        episodes, evidence, qtype = flatten_instance(inst)
        if not episodes or not evidence:
            continue

        is_abs = inst["question_id"].endswith("_abs")
        if is_abs:
            qtype += "_abs"

        memory = build_memory(episodes, embedder, use_label=not args.no_label)
        g_ret = retrieve_graph(memory, inst["question"], embedder, k=args.k)
        r_ret = retrieve_rag(memory, inst["question"], embedder, k=args.k)

        g_r = recall_at_k(g_ret, evidence)
        r_r = recall_at_k(r_ret, evidence)
        if g_r is not None:
            graph_scores_by_cat[qtype].append(g_r)
        if r_r is not None:
            rag_scores_by_cat[qtype].append(r_r)

        n_nodes = memory.num_nodes
        n_eps = len(episodes)
        comp = n_eps / max(1, n_nodes)
        comps.append(comp)

        # Confusion events across the graph (how often confusion-adaptive
        # threshold raising fired during memory construction).
        confused = sum(n.confusion_count for n in memory.graph.nodes.values())
        confusion_events.append(confused)

        per_instance.append({
            "question_id": inst["question_id"],
            "question_type": qtype,
            "n_episodes": n_eps,
            "n_nodes": n_nodes,
            "compression": comp,
            "confusion_events": confused,
            "graph_recall": g_r,
            "rag_recall": r_r,
        })

        if (i + 1) % 25 == 0 or i + 1 == len(data):
            dt = time.time() - t0
            print(f"  [{i+1:4d}/{len(data)}]  {dt:.0f}s elapsed  "
                  f"last recall g={g_r:.3f} r={r_r:.3f}  "
                  f"comp={comp:.2f}x  confusions={confused}",
                  flush=True)

    wall = time.time() - t0

    # ── Summary ──
    all_cats = sorted(set(graph_scores_by_cat) | set(rag_scores_by_cat))
    all_g = [v for vs in graph_scores_by_cat.values() for v in vs]
    all_r = [v for vs in rag_scores_by_cat.values() for v in vs]

    print(f"\n{'='*78}")
    print(f"LongMemEval Phase 1 — Recall@{args.k}  ({wall:.0f}s)")
    print(f"{'='*78}")
    print(f"\n  {'Category':<30} {'Graph':>8} {'RAG':>8} {'Δ':>8} {'n':>6}")
    print(f"  {'─'*62}")
    for cat in all_cats:
        g = graph_scores_by_cat.get(cat, [])
        r = rag_scores_by_cat.get(cat, [])
        g_mean = float(np.mean(g)) if g else 0.0
        r_mean = float(np.mean(r)) if r else 0.0
        print(f"  {cat:<30} {g_mean:>8.3f} {r_mean:>8.3f} "
              f"{g_mean - r_mean:>+8.3f} {len(g):>6}")
    print(f"  {'─'*62}")
    g_overall = np.mean(all_g) if all_g else 0.0
    r_overall = np.mean(all_r) if all_r else 0.0
    print(f"  {'overall':<30} {g_overall:>8.3f} {r_overall:>8.3f} "
          f"{g_overall - r_overall:>+8.3f} {len(all_g):>6}")

    print(f"\n  Graph compression: "
          f"mean={np.mean(comps):.2f}x  "
          f"min={np.min(comps):.2f}x  "
          f"max={np.max(comps):.2f}x")
    print(f"  Confusion events per instance: "
          f"mean={np.mean(confusion_events):.1f}  "
          f"max={np.max(confusion_events)}")

    # ── Save ──
    out = {
        "params": {
            "num_active": NUM_ACTIVE, "match_threshold": MATCH_THRESHOLD,
            "novelty_threshold": NOVELTY_THRESHOLD, "k": args.k,
            "n_instances": len(per_instance),
        },
        "by_category": {
            cat: {
                "graph_recall_mean": float(np.mean(graph_scores_by_cat.get(cat, [0]))) if graph_scores_by_cat.get(cat) else 0.0,
                "rag_recall_mean":   float(np.mean(rag_scores_by_cat.get(cat, [0])))   if rag_scores_by_cat.get(cat)   else 0.0,
                "delta": float(np.mean(graph_scores_by_cat.get(cat, [0])) - np.mean(rag_scores_by_cat.get(cat, [0])))
                         if graph_scores_by_cat.get(cat) and rag_scores_by_cat.get(cat) else 0.0,
                "n": len(graph_scores_by_cat.get(cat, [])),
            } for cat in all_cats
        },
        "overall": {
            "graph_recall_mean": float(g_overall),
            "rag_recall_mean": float(r_overall),
            "delta": float(g_overall - r_overall),
            "n": len(all_g),
        },
        "compression": {
            "mean": float(np.mean(comps)),
            "min":  float(np.min(comps)),
            "max":  float(np.max(comps)),
        },
        "confusion": {
            "mean_per_instance": float(np.mean(confusion_events)),
            "max_per_instance":  int(np.max(confusion_events)),
            "total":             int(np.sum(confusion_events)),
        },
        "wall_seconds": float(wall),
        "per_instance": per_instance,
    }
    tag = f"_{args.category}" if args.category else ""
    n_tag = f"_n{args.n}" if args.n else ""
    label_tag = "_nolabel" if args.no_label else ""
    out_path = HERE / f"phase1_results_k{args.k}{tag}{n_tag}{label_tag}.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n  → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=None,
                        help="Use only first N instances (default: all 500)")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--category", type=str, default=None,
                        help="Filter to one question_type "
                             "(single-session-user, multi-session, "
                             "knowledge-update, temporal-reasoning, ...)")
    parser.add_argument("--no-label", action="store_true",
                        help="Pass label=None when building graph. "
                             "Disables confusion detection; every match "
                             "becomes a legitimate update candidate.")
    main(parser.parse_args())
