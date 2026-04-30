#!/usr/bin/env python3
"""
Phase 1 for the Linux kernel corpus.

Loads a scraped commit corpus (from kernel_corpus.py), ingests commits
chronologically into SDRGraphMemory, and evaluates two tiers:

  Tier 1  — Cross-reference recall.
            For each commit with a `Fixes: <SHA>` trailer, query the
            memory with the fixing commit's text. Target = the SHA it
            points to. If that target SHA is in our corpus, measure
            Recall@k. Compare against flat cosine RAG on the same
            embeddings.

  Tier 2  — Revert detection.
            For each commit with a `Reverts:` trailer (or prose "this
            reverts commit X"), check whether SDRGraphMemory fired a
            confusion event when the revert was ingested. This tests
            whether the confusion primitive correlates with genuine
            revert signals.

Usage:
    python phase1.py --corpus data/drivers_net_2023-01-01_2025-01-01.json
    python phase1.py --corpus <path> --k 10
"""

import argparse
import json
import pickle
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

# Tuned config from Phase 2/3 (LoCoMo autoresearch + LongMemEval).
SDR_DIM = 2048
NUM_ACTIVE = 200
WHITEN_DIM = 256
MATCH_THRESHOLD = 0.05
NOVELTY_THRESHOLD = 0.30
LEARNING_RATE = 0.005
CONFUSION_PENALTY = 0.05
SEED = 42


# ──────────────────────────────────────────────────────────────────────
#  Encoder + preprocessing
# ──────────────────────────────────────────────────────────────────────

def load_embedder(model_name="sentence-transformers/all-MiniLM-L6-v2"):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("pip install sentence-transformers", file=sys.stderr)
        sys.exit(1)
    return SentenceTransformer(model_name)


def embed(embedder, texts: list[str], chunk: int = 1024) -> np.ndarray:
    """
    Chunked encode with per-chunk progress. sentence-transformers'
    internal batching can go mysteriously slow on large lists; chunking
    gives predictable throughput and a heartbeat.
    """
    if len(texts) <= chunk:
        return embedder.encode(
            texts, convert_to_numpy=True, normalize_embeddings=False,
            show_progress_bar=False,
        ).astype(np.float32)
    import time as _time
    out = []
    t0 = _time.time()
    for start in range(0, len(texts), chunk):
        part = embedder.encode(
            texts[start:start + chunk], convert_to_numpy=True,
            normalize_embeddings=False, show_progress_bar=False,
        ).astype(np.float32)
        out.append(part)
        done = min(start + chunk, len(texts))
        dt = _time.time() - t0
        rate = done / dt if dt > 0 else 0
        eta = (len(texts) - done) / rate if rate > 0 else 0
        print(f"    embed {done}/{len(texts)}  ({rate:.0f}/s, ETA {eta:.0f}s)",
              flush=True)
    return np.concatenate(out, axis=0)


def commit_text(c: dict, max_body_chars: int = 1024) -> str:
    """Subject + truncated body + author. Role-equivalent preprocessing
    per the LoCoMo finding that explicit framing helps SDR encoding."""
    body = (c.get("body") or "")[:max_body_chars]
    return f"{c.get('author','')} committed: {c.get('subject','')}. {body}"


# ──────────────────────────────────────────────────────────────────────
#  Memory
# ──────────────────────────────────────────────────────────────────────

@dataclass
class Memory:
    graph: SDRGraphMemory
    sdr_enc: ContrastiveSDREncoder
    node_to_shas: dict              # node_id -> [sha, ...]
    embeddings: np.ndarray          # (N, D) for RAG baseline
    embeddings_norm: np.ndarray     # L2-normalized
    sha_to_idx: dict                # sha -> row in embeddings
    idx_to_sha: list                # embeddings row -> sha
    sha_set: set                    # all ingested shas
    revert_confusion_at_ingest: dict  # sha -> was_confused (bool)
    revert_supersedes: dict = None    # sha -> node_id it superseded
    sha_at_ingest: dict = None        # node_id -> sha at creation

    @property
    def num_nodes(self):
        return self.graph.num_nodes


def subject_tag(subject: str) -> str:
    """First colon-delimited token, lowercased. For kernel commits
    this is typically the subsystem identifier, e.g., 'wifi' or
    'net/mlx5'. For reverts the first token is usually 'Revert'."""
    if ":" not in subject:
        return "(no-colon)"
    return subject.split(":", 1)[0].strip().lower()


def build_memory(commits: list[dict], embedder,
                 label_scheme: str = "author") -> Memory:
    """
    Ingest commits in chronological order. kernel_corpus.py already
    sorted by date ascending.

    label_scheme:
      "author" — label by author name (original scheme)
      "tag"    — label by subject's colon-prefix (subsystem identifier)
      "none"   — label=None; disables confusion detection entirely
    """
    texts = [commit_text(c) for c in commits]
    print(f"  Embedding {len(texts)} commits...", flush=True)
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
        spawn_connect_k=5,
        confusion_penalty=CONFUSION_PENALTY,
        prune_after=10**9,
        prune_min_hits=1,
        seed=SEED,
    )

    label_map: dict = {}
    node_to_shas: dict = defaultdict(list)
    sha_to_idx: dict = {}
    idx_to_sha: list = []
    revert_confused: dict = {}

    def resolve_label(commit):
        if label_scheme == "none":
            return None
        if label_scheme == "author":
            key = commit.get("author", "")
        elif label_scheme == "tag":
            key = subject_tag(commit.get("subject", ""))
        else:
            raise ValueError(f"Unknown label_scheme: {label_scheme}")
        return label_map.setdefault(key, len(label_map))

    # Track which commit a node carried at the moment of ingest.
    # This is different from node_to_shas (which accumulates every
    # ingest that matched a node): sha_at_ingest[node_id] == the sha
    # ingested when that node was created. Needed for the
    # correct-target metric: revert's supersession edge must point at
    # the node that absorbed the target commit at its ingest time.
    sha_at_ingest: dict[int, str] = {}
    revert_supersedes: dict[str, int | None] = {}

    for idx, c in enumerate(commits):
        sha = c["sha"]
        sdr = sdr_enc.encode(feats[idx])
        label = resolve_label(c)
        result = graph.learn(sdr, label=label, raw_feature=feats[idx])
        best = graph._find_nearest(sdr, k=1)
        if best:
            node_to_shas[best[0][0]].append(sha)
            # Record which sha owns this node at first creation/update.
            sha_at_ingest.setdefault(best[0][0], sha)
        sha_to_idx[sha] = idx
        idx_to_sha.append(sha)
        # Only record the confusion flag for commits that are reverts —
        # this is our Tier 2 measurement.
        if c.get("reverts"):
            revert_confused[sha] = bool(result.get("confused", False))
            revert_supersedes[sha] = result.get("supersedes")

    print(f"  Graph: {graph.num_nodes} nodes for {len(commits)} commits "
          f"({len(commits)/max(1, graph.num_nodes):.2f}x compression)",
          flush=True)

    norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8
    embeddings_norm = feats / norms

    return Memory(
        graph=graph, sdr_enc=sdr_enc, node_to_shas=node_to_shas,
        embeddings=feats, embeddings_norm=embeddings_norm,
        sha_to_idx=sha_to_idx, idx_to_sha=idx_to_sha,
        sha_set=set(sha_to_idx.keys()),
        revert_confusion_at_ingest=revert_confused,
        revert_supersedes=revert_supersedes,
        sha_at_ingest=sha_at_ingest,
    )


# ──────────────────────────────────────────────────────────────────────
#  Retrieval
# ──────────────────────────────────────────────────────────────────────

def retrieve_graph(memory: Memory, question: str, embedder, k: int = 10) -> list[str]:
    q_feat = embed(embedder, [question])[0]
    q_sdr = memory.sdr_enc.encode(q_feat)
    top = memory.graph._find_nearest(q_sdr, k=max(k * 3, 30))
    cand_shas, cand_sdr = [], []
    seen = set()
    for node_id, score in top:
        for sha in memory.node_to_shas.get(node_id, []):
            if sha not in seen:
                seen.add(sha)
                cand_shas.append(sha)
                cand_sdr.append(score)
    # 1-hop neighbor expansion
    nbr_cap = max(1, len(top) // 3)
    for node_id, score in top[:nbr_cap]:
        if not memory.graph.graph.has_node(node_id):
            continue
        for nb in memory.graph.graph.neighbors(node_id):
            for sha in memory.node_to_shas.get(nb, []):
                if sha not in seen:
                    seen.add(sha)
                    cand_shas.append(sha)
                    cand_sdr.append(score * 0.5)
    if not cand_shas:
        return []
    # Blend SDR + cosine rerank
    q_n = q_feat / (np.linalg.norm(q_feat) + 1e-8)
    idxs = np.array([memory.sha_to_idx[s] for s in cand_shas])
    cos = memory.embeddings_norm[idxs] @ q_n
    sdr_arr = np.array(cand_sdr, dtype=np.float32)
    cos_n = (cos - cos.min()) / (cos.max() - cos.min() + 1e-8) \
        if cos.max() > cos.min() else np.zeros_like(cos)
    sdr_n = (sdr_arr - sdr_arr.min()) / (sdr_arr.max() - sdr_arr.min() + 1e-8) \
        if sdr_arr.max() > sdr_arr.min() else np.zeros_like(sdr_arr)
    final = 0.3 * sdr_n + 0.7 * cos_n
    order = np.argsort(-final)
    return [cand_shas[i] for i in order[:k]]


def retrieve_rag(memory: Memory, question: str, embedder, k: int = 10) -> list[str]:
    q_feat = embed(embedder, [question])[0]
    q_n = q_feat / (np.linalg.norm(q_feat) + 1e-8)
    scores = memory.embeddings_norm @ q_n
    top_idx = np.argsort(scores)[-k:][::-1]
    return [memory.idx_to_sha[i] for i in top_idx]


# ──────────────────────────────────────────────────────────────────────
#  Eval
# ──────────────────────────────────────────────────────────────────────

def resolve_fix_target(fix_sha_prefix: str, sha_set: set) -> str | None:
    """Fixes: trailers use 12-char prefixes (most often); match by prefix."""
    fix_sha_prefix = fix_sha_prefix.lower()
    for full in sha_set:
        if full.lower().startswith(fix_sha_prefix):
            return full
    return None


def tier1_crossref_eval(commits, memory, embedder, k: int = 10):
    """
    For each commit C with a Fixes: prefix resolving to an in-corpus
    target T, query the memory with C's text (minus C itself from
    results — we'd be retrieving ourselves trivially otherwise) and
    measure whether T is in top-k. Excludes self-references.
    """
    graph_hits = []
    rag_hits = []
    misses_both = 0
    total = 0

    for c in commits:
        for fix in c["fixes"]:
            target = resolve_fix_target(fix, memory.sha_set)
            if target is None or target == c["sha"]:
                continue
            total += 1
            # Query: the fixing commit's text (subject + body).
            # We retrieve k+1 to allow for dropping self-matches.
            g_ret = retrieve_graph(memory, commit_text(c), embedder, k=k + 1)
            r_ret = retrieve_rag(memory, commit_text(c), embedder, k=k + 1)
            g_ret = [s for s in g_ret if s != c["sha"]][:k]
            r_ret = [s for s in r_ret if s != c["sha"]][:k]
            g_hit = target in g_ret
            r_hit = target in r_ret
            graph_hits.append(int(g_hit))
            rag_hits.append(int(r_hit))
            if not g_hit and not r_hit:
                misses_both += 1

    return {
        "total": total,
        "graph_recall_at_k": float(np.mean(graph_hits)) if graph_hits else 0.0,
        "rag_recall_at_k":   float(np.mean(rag_hits))   if rag_hits   else 0.0,
        "graph_hits": sum(graph_hits),
        "rag_hits":   sum(rag_hits),
        "both_missed": misses_both,
    }


def tier2_revert_eval(commits, memory):
    """
    For every commit with a Reverts: trailer resolving to an in-corpus
    target, measure two things:

      fire_rate — did the memory fire a confusion event at ingest time
                  for the revert commit? (coarse; high noise floor)
      target_correct — if it fired, did the supersession edge point at
                       the node that absorbed the actual target commit?
                       (strong; only counts when we identified what the
                        revert contradicted)
    """
    fired = 0
    not_fired = 0
    unresolvable = 0
    target_correct = 0
    target_wrong = 0
    # Reverse the sha_at_ingest mapping for the correct-target check.
    sha_to_node: dict = {}
    if memory.sha_at_ingest:
        for node_id, sha in memory.sha_at_ingest.items():
            sha_to_node.setdefault(sha, node_id)

    for c in commits:
        for rev in c["reverts"]:
            target = resolve_fix_target(rev, memory.sha_set)
            if target is None:
                unresolvable += 1
                continue
            was_confused = memory.revert_confusion_at_ingest.get(
                c["sha"], False)
            if was_confused:
                fired += 1
                sup_node = (memory.revert_supersedes or {}).get(c["sha"])
                target_node = sha_to_node.get(target)
                if sup_node is not None and target_node is not None \
                        and sup_node == target_node:
                    target_correct += 1
                else:
                    target_wrong += 1
            else:
                not_fired += 1

    total = fired + not_fired
    return {
        "total_resolved": total,
        "confusion_fired": fired,
        "confusion_not_fired": not_fired,
        "precision_of_revert_on_confusion": fired / max(1, total),
        "supersedes_correct_target": target_correct,
        "supersedes_wrong_target": target_wrong,
        "precision_of_correct_supersession": target_correct / max(1, total),
        "unresolvable_target": unresolvable,
    }


# ──────────────────────────────────────────────────────────────────────
#  Driver
# ──────────────────────────────────────────────────────────────────────

def save_memory_bundle(memory: Memory, commits: list[dict], path: Path):
    """Pickle the constructed memory so later runs can skip the build."""
    bundle = {
        "memory": memory,
        "commit_meta": [
            {"sha": c["sha"], "fixes": c.get("fixes", []),
             "reverts": c.get("reverts", []),
             "subject": c.get("subject", ""), "body": c.get("body", "")[:256],
             "author": c.get("author", "")}
            for c in commits
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  Saved memory bundle to {path} "
          f"({path.stat().st_size/1024/1024:.0f} MB)", flush=True)


def load_memory_bundle(path: Path) -> tuple[Memory, list[dict]]:
    print(f"Loading memory bundle from {path}...", flush=True)
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    mem = bundle["memory"]
    commits = bundle["commit_meta"]
    print(f"  {len(commits)} commits, graph has {mem.num_nodes} nodes",
          flush=True)
    return mem, commits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=None,
                        help="Path to scraped JSON from kernel_corpus.py "
                             "(not needed if --load-memory is given)")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", default=None,
                        help="Output JSON path (default: next to corpus)")
    parser.add_argument("--no-label", action="store_true",
                        help="Disable confusion detection (label=None). "
                             "Equivalent to --label-scheme none.")
    parser.add_argument("--label-scheme", default=None,
                        choices=["author", "tag", "none"],
                        help="Labelling: author (original), tag "
                             "(subject's colon-prefix = subsystem), "
                             "or none (no confusion detection).")
    parser.add_argument("--save-memory", default=None,
                        help="Pickle the constructed memory bundle to this path")
    parser.add_argument("--load-memory", default=None,
                        help="Skip build; load a previously-saved bundle")
    args = parser.parse_args()
    if args.no_label:
        args.label_scheme = "none"
    if args.label_scheme is None:
        args.label_scheme = "author"

    # Embedder is always needed — either for ingest or just for queries.
    embedder = load_embedder()

    if args.load_memory:
        memory, commits = load_memory_bundle(Path(args.load_memory))
        corpus_path = Path(args.load_memory)   # used only for --out default
        build_t = 0.0
    else:
        if not args.corpus:
            sys.exit("error: --corpus required unless --load-memory is given")
        corpus_path = Path(args.corpus)
        commits = json.loads(corpus_path.read_text(encoding="utf-8"))
        print(f"Loaded {len(commits)} commits from {corpus_path.name}",
              flush=True)

        t0 = time.time()
        memory = build_memory(commits, embedder, label_scheme=args.label_scheme)
        build_t = time.time() - t0
        print(f"  Memory built in {build_t:.0f}s\n", flush=True)

        if args.save_memory:
            save_memory_bundle(memory, commits, Path(args.save_memory))

    print("Tier 1 — cross-reference recall (Fixes: targets)...", flush=True)
    t1 = tier1_crossref_eval(commits, memory, embedder, k=args.k)
    print(f"  n={t1['total']}  "
          f"graph Recall@{args.k}={t1['graph_recall_at_k']:.3f}  "
          f"rag Recall@{args.k}={t1['rag_recall_at_k']:.3f}  "
          f"Δ={t1['graph_recall_at_k']-t1['rag_recall_at_k']:+.3f}",
          flush=True)

    print("\nTier 2 — revert → confusion-detection correlation...", flush=True)
    t2 = tier2_revert_eval(commits, memory)
    print(f"  resolved revert pairs: {t2['total_resolved']}  "
          f"confusion fired on: {t2['confusion_fired']}  "
          f"fire rate: {t2['precision_of_revert_on_confusion']:.2%}",
          flush=True)
    print(f"  supersedes correct target: {t2['supersedes_correct_target']}  "
          f"wrong target: {t2['supersedes_wrong_target']}  "
          f"correct-target precision: "
          f"{t2['precision_of_correct_supersession']:.2%}",
          flush=True)

    # Compression + activity summary
    n_confusion = sum(n.confusion_count for n in memory.graph.nodes.values())
    print(f"\n  Graph nodes: {memory.num_nodes}  "
          f"confusion events total: {n_confusion}  "
          f"compression: {len(commits)/memory.num_nodes:.2f}x",
          flush=True)

    out = {
        "corpus": str(corpus_path.name),
        "n_commits": len(commits),
        "k": args.k,
        "tuned_config": {
            "num_active": NUM_ACTIVE,
            "match_threshold": MATCH_THRESHOLD,
            "novelty_threshold": NOVELTY_THRESHOLD,
        },
        "tier1_crossref": t1,
        "tier2_revert": t2,
        "graph": {
            "num_nodes": memory.num_nodes,
            "compression": len(commits) / memory.num_nodes,
            "total_confusion_events": n_confusion,
        },
        "wall_seconds": time.time() - t0,
    }
    default_suffix = f".phase1_{args.label_scheme}.json" \
        if args.label_scheme != "author" else ".phase1.json"
    out_path = Path(args.out) if args.out else corpus_path.with_suffix(default_suffix)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n  → {out_path}", flush=True)


if __name__ == "__main__":
    main()
