#!/usr/bin/env python3
"""
LoCoMo Phase 1 — SDR Graph Memory smoke test on real conversation data.

Ports the SDRGraphMemory architecture (originally evaluated on Split-CIFAR-100)
to LLM conversation memory. Downloads the LoCoMo benchmark (Maharana et al.,
ACL 2024), encodes each conversation turn as a 2048-bit SDR, builds one
SDRGraphMemory per conversation, and evaluates retrieval quality on LoCoMo's
QA task.

Compares against a flat cosine-similarity RAG baseline using identical
embeddings, so the only variable is "graph memory vs. flat retrieval."

Usage:
    python phase1.py                 # all 10 conversations
    python phase1.py --convos 2      # smoke test on 2 conversations
    python phase1.py --k 5           # top-k retrieval (default 10)
    python phase1.py --encoder <hf>  # override embedding model

Requires:
    pip install sentence-transformers
"""

import argparse
import json
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

# Make the parent sdr-benchmark/ importable.
HERE = Path(__file__).resolve().parent
SDR_BENCH = HERE.parent.parent
sys.path.insert(0, str(SDR_BENCH))

from encoder import ContrastiveSDREncoder          # noqa: E402
from graph_memory import SDRGraphMemory            # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

LOCOMO_URL = (
    "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
)
LOCOMO_PATH = HERE / "locomo10.json"


# ──────────────────────────────────────────────────────────────────────
#  Dataset handling
# ──────────────────────────────────────────────────────────────────────

def download_locomo() -> Path:
    if LOCOMO_PATH.exists():
        return LOCOMO_PATH
    print(f"Downloading LoCoMo → {LOCOMO_PATH} (~5 MB)...", flush=True)
    urllib.request.urlretrieve(LOCOMO_URL, LOCOMO_PATH)
    return LOCOMO_PATH


def flatten_episodes(conversation: dict) -> list[dict]:
    """
    The LoCoMo `conversation` dict has session_<num> -> list of turns plus
    ancillary keys. Returns a flat, chronologically-sorted list of turns:
      [{dia_id, speaker, text, session_num, timestamp}, ...]
    """
    episodes = []
    for key, value in conversation.items():
        if not key.startswith("session_"):
            continue
        if key.endswith("_date_time"):
            continue
        if not isinstance(value, list):
            continue
        session_num_str = key[len("session_"):]
        try:
            session_num = int(session_num_str)
        except ValueError:
            continue
        timestamp = conversation.get(f"session_{session_num}_date_time", "")
        for turn in value:
            text = turn.get("text")
            dia_id = turn.get("dia_id")
            if not text or not dia_id:
                continue
            episodes.append({
                "dia_id": dia_id,
                "speaker": turn.get("speaker", ""),
                "text": text,
                "session_num": session_num,
                "timestamp": timestamp,
            })
    episodes.sort(key=lambda e: (e["session_num"], e["dia_id"]))
    return episodes


# ──────────────────────────────────────────────────────────────────────
#  Embedding
# ──────────────────────────────────────────────────────────────────────

def load_embedder(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("ERROR: sentence-transformers not installed. Run:",
              file=sys.stderr)
        print("    pip install sentence-transformers", file=sys.stderr)
        sys.exit(1)
    print(f"  Loading embedding model: {model_name}", flush=True)
    return SentenceTransformer(model_name)


def embed(embedder, texts: list[str]) -> np.ndarray:
    return embedder.encode(
        texts, convert_to_numpy=True, normalize_embeddings=False,
        show_progress_bar=False,
    ).astype(np.float32)


# ──────────────────────────────────────────────────────────────────────
#  Graph memory construction
# ──────────────────────────────────────────────────────────────────────

def build_graph(episodes: list[dict], embedder, seed: int = 42,
                num_active: int = 80, match_threshold: float = 0.20,
                novelty_threshold: float = 0.40):
    """
    Encode every episode, fit whitening, push into SDRGraphMemory.
    Returns the graph, the SDR encoder, raw embeddings, and a mapping
    node_id -> [dia_id, ...] so we can expand retrieved nodes back to
    the original conversation turns.
    """
    texts = [e["text"] for e in episodes]
    feats = embed(embedder, texts)
    input_dim = feats.shape[1]

    sdr_enc = ContrastiveSDREncoder(
        input_dim=input_dim,
        sdr_dim=2048,
        num_active=num_active,
        whiten_components=min(256, input_dim - 1),
        contrastive_lr=0.0,
        online_whitening=False,
        seed=seed,
    )
    sdr_enc.fit(feats)

    graph = SDRGraphMemory(
        sdr_dim=2048,
        match_threshold=match_threshold,
        novelty_threshold=novelty_threshold,
        max_neighbors=10,
        learning_rate=0.005,
        spawn_connect_k=5,
        confusion_penalty=0.05,
        prune_after=10**9,  # effectively never prune in a short experiment
        prune_min_hits=1,
        seed=seed,
    )

    # Track which dia_ids are absorbed into each graph node. When learn()
    # spawns, the new node gets the dia_id. When learn() updates, the dia_id
    # is appended to the matched node's list.
    node_to_dias: dict[int, list[str]] = defaultdict(list)

    # Use speaker name hashed to int as a pseudo-label so confusion detection
    # fires on speaker-specific patterns. Not used for Phase 1 scoring but
    # lets us smoke-test that part of the pipeline too.
    speaker_label = {}

    for idx, ep in enumerate(episodes):
        sdr = sdr_enc.encode(feats[idx])
        label = speaker_label.setdefault(
            ep["speaker"], len(speaker_label))
        graph.learn(sdr, label=label, raw_feature=feats[idx])
        # After learn(), the episode is represented by the graph's best
        # match to its SDR (whether newly spawned or updated). Look it up.
        best = graph._find_nearest(sdr, k=1)
        if best:
            node_to_dias[best[0][0]].append(ep["dia_id"])

    return graph, sdr_enc, feats, node_to_dias


# ──────────────────────────────────────────────────────────────────────
#  Retrieval
# ──────────────────────────────────────────────────────────────────────

def retrieve_graph(graph, sdr_enc, embedder, question: str,
                   node_to_dias, k: int) -> list[str]:
    q_feat = embed(embedder, [question])[0]
    q_sdr = sdr_enc.encode(q_feat)
    top = graph._find_nearest(q_sdr, k=k)
    out = []
    for node_id, _ in top:
        out.extend(node_to_dias.get(node_id, []))
    return out


def retrieve_rag(feats: np.ndarray, episodes: list[dict],
                 embedder, question: str, k: int) -> list[str]:
    q_feat = embed(embedder, [question])[0]
    # Cosine similarity.
    feats_n = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)
    q_n = q_feat / (np.linalg.norm(q_feat) + 1e-8)
    scores = feats_n @ q_n
    top_idx = np.argsort(scores)[-k:][::-1]
    return [episodes[i]["dia_id"] for i in top_idx]


# ──────────────────────────────────────────────────────────────────────
#  Scoring
# ──────────────────────────────────────────────────────────────────────

def recall_at_k(retrieved: list[str], evidence: list[str]) -> float:
    if not evidence:
        return None
    hit = len(set(evidence) & set(retrieved))
    return hit / len(evidence)


# ──────────────────────────────────────────────────────────────────────
#  Main driver
# ──────────────────────────────────────────────────────────────────────

def run_experiment(
    *,
    convos: int | None = None,
    k: int = 10,
    encoder_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    seed: int = 42,
    num_active: int = 80,
    match_threshold: float = 0.20,
    novelty_threshold: float = 0.40,
    save_json: bool = True,
    tag: str = "",
    quiet: bool = False,
    embedder=None,  # reuse across calls to avoid reloading the model
) -> dict:
    """
    Run the Phase-1 LoCoMo retrieval benchmark with the given params.
    Returns a results dict including per-category and overall metrics.
    Safe to call repeatedly in a sweep.
    """
    def log(msg):
        if not quiet:
            print(msg, flush=True)

    path = download_locomo()
    data = json.loads(path.read_text(encoding="utf-8"))
    log(f"Loaded {len(data)} conversations from {path}")

    if convos:
        data = data[:convos]
        log(f"  (restricted to first {convos} for smoke test)")

    if embedder is None:
        embedder = load_embedder(encoder_name)

    graph_scores: dict[str, list[float]] = defaultdict(list)
    rag_scores: dict[str, list[float]] = defaultdict(list)
    graph_compression = []
    per_convo = []

    total_t0 = time.time()

    for convo_idx, sample in enumerate(data):
        sample_id = sample.get("sample_id", f"convo{convo_idx}")
        conversation = sample["conversation"]
        qa_list = sample.get("qa", [])

        episodes = flatten_episodes(conversation)
        if not episodes:
            continue

        log(f"\n━━━  {sample_id}  ━━━")
        log(f"  {len(episodes)} turns  |  {len(qa_list)} QA items")

        t0 = time.time()
        graph, sdr_enc, feats, node_to_dias = build_graph(
            episodes, embedder, seed=seed,
            num_active=num_active,
            match_threshold=match_threshold,
            novelty_threshold=novelty_threshold,
        )
        build_t = time.time() - t0

        n_nodes = graph.num_nodes
        n_eps = len(episodes)
        compression = n_eps / n_nodes if n_nodes else 0
        graph_compression.append(compression)
        log(f"  Graph: {n_nodes} nodes for {n_eps} episodes "
            f"({compression:.2f}x compression)  |  built in {build_t:.1f}s")

        convo_graph_recalls = []
        convo_rag_recalls = []
        for qa in qa_list:
            question = qa.get("question")
            evidence = qa.get("evidence", []) or []
            category = str(qa.get("category", "unknown"))
            if not question or not evidence:
                continue

            g_retrieved = retrieve_graph(
                graph, sdr_enc, embedder, question, node_to_dias, k=k)
            r_retrieved = retrieve_rag(
                feats, episodes, embedder, question, k=k)

            g_r = recall_at_k(g_retrieved, evidence)
            r_r = recall_at_k(r_retrieved, evidence)
            if g_r is not None:
                graph_scores[category].append(g_r)
                convo_graph_recalls.append(g_r)
            if r_r is not None:
                rag_scores[category].append(r_r)
                convo_rag_recalls.append(r_r)

        if convo_graph_recalls:
            log(f"  Recall@{k}  graph={np.mean(convo_graph_recalls):.3f}  "
                f"rag={np.mean(convo_rag_recalls):.3f}  "
                f"(n={len(convo_graph_recalls)})")
        per_convo.append({
            "sample_id": sample_id,
            "n_episodes": n_eps,
            "n_nodes": n_nodes,
            "n_qa_scored": len(convo_graph_recalls),
            "graph_recall": float(np.mean(convo_graph_recalls)) if convo_graph_recalls else None,
            "rag_recall":   float(np.mean(convo_rag_recalls))   if convo_rag_recalls   else None,
            "build_seconds": build_t,
        })

    total_t = time.time() - total_t0
    all_cats = sorted(set(graph_scores) | set(rag_scores))
    all_g = [v for vs in graph_scores.values() for v in vs]
    all_r = [v for vs in rag_scores.values()   for v in vs]

    # ── Summary ──
    log(f"\n{'='*72}")
    log(f"PHASE 1 SUMMARY  —  Recall@{k}  ({total_t:.0f}s total)")
    log(f"{'='*72}")
    log(f"\n  {'Category':<14} {'Graph':>10} {'RAG':>10} {'Δ':>8} {'n':>6}")
    log(f"  {'─'*52}")
    for cat in all_cats:
        g = graph_scores.get(cat, [])
        r = rag_scores.get(cat, [])
        g_mean = float(np.mean(g)) if g else 0.0
        r_mean = float(np.mean(r)) if r else 0.0
        log(f"  {cat:<14} {g_mean:>9.3f} {r_mean:>9.3f} "
            f"{g_mean - r_mean:>+8.3f} {len(g):>6}")
    log(f"  {'─'*52}")
    log(f"  {'overall':<14} "
        f"{(np.mean(all_g) if all_g else 0):>9.3f} "
        f"{(np.mean(all_r) if all_r else 0):>9.3f} "
        f"{(np.mean(all_g) - np.mean(all_r) if all_g and all_r else 0):>+8.3f} "
        f"{len(all_g):>6}")
    if graph_compression:
        log(f"\n  Graph compression (episodes/nodes): "
            f"mean={np.mean(graph_compression):.2f}x  "
            f"min={np.min(graph_compression):.2f}x  "
            f"max={np.max(graph_compression):.2f}x")

    # Build the result dict (also the JSON payload)
    result = {
        "params": {
            "match_threshold": match_threshold,
            "novelty_threshold": novelty_threshold,
            "num_active": num_active,
            "k": k,
            "seed": seed,
            "encoder": encoder_name,
            "convos": convos,
        },
        "n_conversations": len(per_convo),
        "per_conversation": per_convo,
        "by_category": {
            cat: {
                "graph_recall_mean": float(np.mean(graph_scores.get(cat, [0]))) if graph_scores.get(cat) else 0.0,
                "rag_recall_mean":   float(np.mean(rag_scores.get(cat, [0])))   if rag_scores.get(cat)   else 0.0,
                "delta": float(
                    (np.mean(graph_scores.get(cat, [0])) if graph_scores.get(cat) else 0.0)
                    - (np.mean(rag_scores.get(cat, [0])) if rag_scores.get(cat) else 0.0)
                ),
                "n": len(graph_scores.get(cat, [])),
            } for cat in all_cats
        },
        "overall": {
            "graph_recall_mean": float(np.mean(all_g)) if all_g else 0.0,
            "rag_recall_mean":   float(np.mean(all_r)) if all_r else 0.0,
            "delta": float(np.mean(all_g) - np.mean(all_r)) if all_g and all_r else 0.0,
            "n": len(all_g),
        },
        "compression": {
            "mean": float(np.mean(graph_compression)) if graph_compression else 0.0,
            "min":  float(np.min(graph_compression))  if graph_compression else 0.0,
            "max":  float(np.max(graph_compression))  if graph_compression else 0.0,
        },
        "wall_seconds": float(total_t),
    }

    if save_json:
        suffix = f"_{tag}" if tag else ""
        out_path = HERE / f"phase1_results_k{k}{suffix}.json"
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        log(f"\n  Results → {out_path}")
    return result


def main(args):
    run_experiment(
        convos=args.convos,
        k=args.k,
        encoder_name=args.encoder,
        seed=args.seed,
        num_active=args.num_active,
        match_threshold=args.match_threshold,
        novelty_threshold=args.novelty_threshold,
        tag=args.tag,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--convos", type=int, default=None,
                        help="Use only first N conversations (default: all 10)")
    parser.add_argument("--k", type=int, default=10,
                        help="Top-k retrieval (default 10)")
    parser.add_argument("--encoder", type=str,
                        default="sentence-transformers/all-MiniLM-L6-v2",
                        help="HuggingFace sentence-transformers model id")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--match-threshold", type=float, default=0.20,
                        help="SDRGraphMemory match threshold (default 0.20)")
    parser.add_argument("--novelty-threshold", type=float, default=0.40,
                        help="SDRGraphMemory novelty threshold (default 0.40)")
    parser.add_argument("--num-active", type=int, default=80,
                        help="WTA active bits per SDR (default 80)")
    parser.add_argument("--tag", type=str, default="",
                        help="Suffix appended to output JSON filename")
    main(parser.parse_args())
