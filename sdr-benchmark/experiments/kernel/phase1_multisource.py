#!/usr/bin/env python3
"""
Phase 4 V3b — multi-source kernel corpus.

Combines the kernel commit corpus (from kernel_corpus.py) with the
linux-netdev mailing-list corpus (from lkml/scrape_netdev.py) into a
SINGLE SDRGraphMemory, then evaluates the architecture's ability to
retrieve across sources: given a commit's text, does it surface the
LKML message that the commit's `Link:` trailer points to?

Ground truth: `Link:` trailers in commits whose message-id resolves to
a parsed message in the LKML corpus. No manual annotation required.

Baseline: flat cosine RAG over the identical embedding pool.

Usage:
    python phase1_multisource.py \
        --commits data/fulltree_2023-01-01_2025-01-01.json \
        --lkml    data/lkml_netdev_2023-01-01_2025-01-01.jsonl \
        --label-scheme tag
"""

import argparse
import json
import pickle
import re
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

# Same tuned config as V2a.
SDR_DIM = 2048
NUM_ACTIVE = 200
WHITEN_DIM = 256
MATCH_THRESHOLD = 0.05
NOVELTY_THRESHOLD = 0.30
LEARNING_RATE = 0.005
CONFUSION_PENALTY = 0.05
SEED = 42


# ──────────────────────────────────────────────────────────────────────
#  Embedder + preprocessing
# ──────────────────────────────────────────────────────────────────────

def load_embedder(model_name="sentence-transformers/all-MiniLM-L6-v2"):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


def embed(embedder, texts: list[str], chunk: int = 1024) -> np.ndarray:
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
    body = (c.get("body") or "")[:max_body_chars]
    subject = c.get("subject") or ""
    author = c.get("author") or ""
    return f"{author} committed: {subject}. {body}"


def message_text(m: dict, max_body_chars: int = 1024) -> str:
    body = (m.get("body") or "")[:max_body_chars]
    subject = m.get("subject") or ""
    author = m.get("author") or ""
    return f"{author} posted: {subject}. {body}"


# ──────────────────────────────────────────────────────────────────────
#  Data loading
# ──────────────────────────────────────────────────────────────────────

def load_commits(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    for c in data:
        c["_source"] = "commit"
        c["_id"] = c["sha"]
    return data


def load_lkml(path: Path) -> list[dict]:
    msgs = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            m = json.loads(line)
            if not m.get("message_id"):
                continue
            m["_source"] = "lkml"
            m["_id"] = m["message_id"]
            msgs.append(m)
    return msgs


# Extract a lore.kernel.org message-id from a URL like
# `https://lore.kernel.org/netdev/20240101123456.abc@example.com/`
RE_LORE_URL = re.compile(
    r"lore\.kernel\.org/[^/\s]+/([^/\s?#]+)/?")


def extract_message_id(url: str) -> str | None:
    m = RE_LORE_URL.search(url)
    if not m:
        return None
    raw = m.group(1)
    # lore URLs have the message-id without <> brackets
    return f"<{raw}>" if not raw.startswith("<") else raw


# ──────────────────────────────────────────────────────────────────────
#  Memory (episodes from both sources)
# ──────────────────────────────────────────────────────────────────────

@dataclass
class Memory:
    graph: SDRGraphMemory
    sdr_enc: ContrastiveSDREncoder
    node_to_ids: dict
    embeddings: np.ndarray
    id_to_idx: dict
    idx_to_id: list
    id_to_source: dict    # id -> "commit" or "lkml"
    id_set: set

    @property
    def num_nodes(self):
        return self.graph.num_nodes


def subject_tag(subject) -> str:
    if not subject:
        return "(empty)"
    if ":" not in subject:
        return "(no-colon)"
    return subject.split(":", 1)[0].strip().lower()


def build_memory(commits, messages, embedder,
                 label_scheme: str = "tag") -> Memory:
    # Chronological order across sources. Commits have 'date', messages
    # have 'date'. Sort merged list by date; source is just a tag.
    episodes = []
    for c in commits:
        episodes.append({
            "id": c["sha"], "source": "commit",
            "date": c.get("date") or "",
            "text": commit_text(c),
            "label_key_author": c.get("author") or "",
            "label_key_tag": subject_tag(c.get("subject")),
        })
    for m in messages:
        episodes.append({
            "id": m["message_id"], "source": "lkml",
            "date": m.get("date") or "",
            "text": message_text(m),
            "label_key_author": m.get("author") or "",
            "label_key_tag": subject_tag(m.get("subject")),
        })
    episodes.sort(key=lambda e: e["date"])
    print(f"  Total episodes: {len(episodes)}  "
          f"(commits={len(commits)}, lkml={len(messages)})", flush=True)

    texts = [e["text"] for e in episodes]
    print(f"  Embedding {len(texts)} episodes...", flush=True)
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
    node_to_ids: dict = defaultdict(list)
    id_to_idx: dict = {}
    idx_to_id: list = []
    id_to_source: dict = {}

    def resolve_label(ep):
        if label_scheme == "none":
            return None
        key = ep["label_key_author"] if label_scheme == "author" \
              else ep["label_key_tag"]
        return label_map.setdefault(key, len(label_map))

    t_learn = time.time()
    for idx, ep in enumerate(episodes):
        sdr = sdr_enc.encode(feats[idx])
        label = resolve_label(ep)
        graph.learn(sdr, label=label, raw_feature=feats[idx])
        best = graph._find_nearest(sdr, k=1)
        if best:
            node_to_ids[best[0][0]].append(ep["id"])
        id_to_idx[ep["id"]] = idx
        idx_to_id.append(ep["id"])
        id_to_source[ep["id"]] = ep["source"]
        if (idx + 1) % 10000 == 0:
            dt = time.time() - t_learn
            print(f"    learn {idx+1}/{len(episodes)}  "
                  f"({(idx+1)/dt:.0f}/s, nodes={graph.num_nodes})",
                  flush=True)

    print(f"  Graph: {graph.num_nodes} nodes for {len(episodes)} episodes "
          f"({len(episodes)/max(1, graph.num_nodes):.2f}x compression)",
          flush=True)

    norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8
    embeddings_norm = feats / norms

    return Memory(
        graph=graph, sdr_enc=sdr_enc, node_to_ids=node_to_ids,
        embeddings=embeddings_norm, id_to_idx=id_to_idx,
        idx_to_id=idx_to_id, id_to_source=id_to_source,
        id_set=set(id_to_idx.keys()),
    )


# ──────────────────────────────────────────────────────────────────────
#  Retrieval
# ──────────────────────────────────────────────────────────────────────

def retrieve_graph(memory: Memory, question: str, embedder, k: int = 10):
    q_feat = embed(embedder, [question])[0]
    q_sdr = memory.sdr_enc.encode(q_feat)
    top = memory.graph._find_nearest(q_sdr, k=max(k * 3, 30))
    cand_ids, cand_sdr = [], []
    seen = set()
    for node_id, score in top:
        for iid in memory.node_to_ids.get(node_id, []):
            if iid not in seen:
                seen.add(iid)
                cand_ids.append(iid)
                cand_sdr.append(score)
    nbr_cap = max(1, len(top) // 3)
    for node_id, score in top[:nbr_cap]:
        if not memory.graph.graph.has_node(node_id):
            continue
        for nb in memory.graph.graph.neighbors(node_id):
            for iid in memory.node_to_ids.get(nb, []):
                if iid not in seen:
                    seen.add(iid)
                    cand_ids.append(iid)
                    cand_sdr.append(score * 0.5)
    if not cand_ids:
        return []
    q_n = q_feat / (np.linalg.norm(q_feat) + 1e-8)
    idxs = np.array([memory.id_to_idx[i] for i in cand_ids])
    cos = memory.embeddings[idxs] @ q_n
    sdr_arr = np.array(cand_sdr, dtype=np.float32)
    cos_n = (cos - cos.min()) / (cos.max() - cos.min() + 1e-8) \
        if cos.max() > cos.min() else np.zeros_like(cos)
    sdr_n = (sdr_arr - sdr_arr.min()) / (sdr_arr.max() - sdr_arr.min() + 1e-8) \
        if sdr_arr.max() > sdr_arr.min() else np.zeros_like(sdr_arr)
    final = 0.3 * sdr_n + 0.7 * cos_n
    order = np.argsort(-final)
    return [cand_ids[i] for i in order[:k]]


def retrieve_rag(memory: Memory, question: str, embedder, k: int = 10):
    q_feat = embed(embedder, [question])[0]
    q_n = q_feat / (np.linalg.norm(q_feat) + 1e-8)
    scores = memory.embeddings @ q_n
    top_idx = np.argsort(scores)[-k:][::-1]
    return [memory.idx_to_id[i] for i in top_idx]


# ──────────────────────────────────────────────────────────────────────
#  Eval — cross-source recall (commit → LKML target)
# ──────────────────────────────────────────────────────────────────────

def tier_crosssrc_eval(commits, memory, embedder, k=10):
    """
    For each commit with a `Link:` trailer pointing to a message-id in
    our LKML corpus: query with commit text, measure whether the target
    message-id shows up in top-k.
    """
    graph_hits = []
    rag_hits = []
    total = 0

    for c in commits:
        for link in c.get("links", []):
            mid = extract_message_id(link)
            if not mid or mid not in memory.id_set:
                continue
            if memory.id_to_source.get(mid) != "lkml":
                continue
            # Query with the commit's text (minus itself from top-k).
            q_text = commit_text(c)
            g_ret = retrieve_graph(memory, q_text, embedder, k=k + 1)
            r_ret = retrieve_rag(memory, q_text, embedder, k=k + 1)
            g_ret = [i for i in g_ret if i != c["sha"]][:k]
            r_ret = [i for i in r_ret if i != c["sha"]][:k]
            graph_hits.append(1 if mid in g_ret else 0)
            rag_hits.append(1 if mid in r_ret else 0)
            total += 1

    return {
        "total": total,
        "graph_recall": float(np.mean(graph_hits)) if graph_hits else 0.0,
        "rag_recall":   float(np.mean(rag_hits))   if rag_hits   else 0.0,
    }


# ──────────────────────────────────────────────────────────────────────
#  Driver
# ──────────────────────────────────────────────────────────────────────

def tier_cve_eval(cve_records, memory, embedder, k=10):
    """
    For each CVE with commit_sha in the graph: query with CVE description,
    measure whether the target commit shows up in top-k.
    """
    graph_hits = []
    rag_hits = []
    total = 0
    for rec in cve_records:
        sha = rec.get("commit_sha")
        if not sha or sha not in memory.id_set:
            continue
        desc = rec.get("description") or rec.get("commit_message") or ""
        if not desc:
            continue
        q_text = f"CVE {rec.get('cve_id','')}: {desc}"
        g_ret = retrieve_graph(memory, q_text, embedder, k=k)
        r_ret = retrieve_rag(memory, q_text, embedder, k=k)
        graph_hits.append(1 if sha in g_ret else 0)
        rag_hits.append(1 if sha in r_ret else 0)
        total += 1
    return {
        "total": total,
        "graph_recall": float(np.mean(graph_hits)) if graph_hits else 0.0,
        "rag_recall":   float(np.mean(rag_hits))   if rag_hits   else 0.0,
    }


def save_memory(memory: Memory, commits: list[dict], messages: list[dict],
                path: Path):
    """Pickle the graph memory and all lookup structures to disk."""
    # We save the Memory dataclass plus a sidecar of the minimal commit
    # metadata needed for eval (sha, links) so V3c/V3d evals can run
    # without reloading the full commit JSON.
    bundle = {
        "memory": memory,
        "commit_meta": [
            {"sha": c["sha"], "links": c.get("links", []),
             "subject": c.get("subject", ""), "body": c.get("body", "")[:256]}
            for c in commits
        ],
        "n_commits": len(commits),
        "n_lkml": len(messages),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  Saved memory bundle to {path} "
          f"({path.stat().st_size/1024/1024:.0f} MB)", flush=True)


def load_memory(path: Path) -> tuple[Memory, list[dict]]:
    print(f"Loading memory bundle from {path}...", flush=True)
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    print(f"  {bundle['n_commits']} commits, {bundle['n_lkml']} LKML messages, "
          f"graph has {bundle['memory'].num_nodes} nodes", flush=True)
    return bundle["memory"], bundle["commit_meta"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--commits", default=None,
                        help="Path to commits JSON (not needed if --load-memory)")
    parser.add_argument("--lkml", default=None,
                        help="Path to LKML JSONL (not needed if --load-memory)")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--label-scheme", default="tag",
                        choices=["author", "tag", "none"])
    parser.add_argument("--save-memory", default=None,
                        help="Pickle the constructed memory bundle here")
    parser.add_argument("--load-memory", default=None,
                        help="Skip build; load a previously-saved bundle")
    parser.add_argument("--eval-cve", default=None,
                        help="After main eval, also run CVE-based Tier using "
                             "the given CVE JSON file")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    embedder = load_embedder()

    if args.load_memory:
        memory, commit_meta = load_memory(Path(args.load_memory))
        commits = commit_meta  # minimal metadata is enough for the Link eval
        messages = []          # not needed once memory is built
        build_t = 0.0
    else:
        if not args.commits or not args.lkml:
            sys.exit("error: --commits and --lkml required when not using "
                     "--load-memory")
        print(f"Loading commits from {args.commits}", flush=True)
        commits = load_commits(Path(args.commits))
        print(f"  {len(commits)} commits", flush=True)
        print(f"Loading LKML from {args.lkml}", flush=True)
        messages = load_lkml(Path(args.lkml))
        print(f"  {len(messages)} messages", flush=True)

        t0 = time.time()
        memory = build_memory(commits, messages, embedder,
                              label_scheme=args.label_scheme)
        build_t = time.time() - t0
        print(f"  Memory built in {build_t:.0f}s\n", flush=True)

        if args.save_memory:
            save_memory(memory, commits, messages, Path(args.save_memory))

    print("Tier — cross-source recall (commit → LKML via Link: trailer)...",
          flush=True)
    t = tier_crosssrc_eval(commits, memory, embedder, k=args.k)
    print(f"  n={t['total']}  graph Recall@{args.k}={t['graph_recall']:.3f}  "
          f"rag Recall@{args.k}={t['rag_recall']:.3f}  "
          f"Δ={t['graph_recall']-t['rag_recall']:+.3f}", flush=True)

    cve_result = None
    if args.eval_cve:
        print(f"\nTier — CVE → commit recall...", flush=True)
        cve_data = json.loads(Path(args.eval_cve).read_text(encoding="utf-8"))
        cve_result = tier_cve_eval(cve_data, memory, embedder, k=args.k)
        print(f"  n={cve_result['total']}  "
              f"graph Recall@{args.k}={cve_result['graph_recall']:.3f}  "
              f"rag Recall@{args.k}={cve_result['rag_recall']:.3f}  "
              f"Δ={cve_result['graph_recall']-cve_result['rag_recall']:+.3f}",
              flush=True)

    n_conf = sum(n.confusion_count for n in memory.graph.nodes.values())
    print(f"\n  Graph nodes: {memory.num_nodes}  "
          f"confusion events total: {n_conf}",
          flush=True)

    out = {
        "k": args.k,
        "label_scheme": args.label_scheme,
        "tier_crosssrc": t,
        "tier_cve": cve_result,
        "graph": {
            "num_nodes": memory.num_nodes,
            "total_confusion_events": n_conf,
        },
        "wall_seconds": float(build_t),
    }
    out_path = Path(args.out) if args.out \
        else HERE / "data" / "phase1_multisource_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n  → {out_path}", flush=True)


if __name__ == "__main__":
    main()
