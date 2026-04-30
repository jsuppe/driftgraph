#!/usr/bin/env python3
"""
LoCoMo side-by-side: SDR graph memory vs. Mem0 vs. flat RAG.

Runs all three memory systems on the same LoCoMo dialogues and the same
QA items, reports recall@k for each, and dumps a comparison JSON.

Scoring
-------
LoCoMo evidence is a list of turn-level `dia_id`s. Our graph already
maps each node back to its absorbed dia_ids via `node_to_dias`. For
Mem0, which consolidates turns into extracted natural-language facts,
we attach `metadata={"dia_id": ...}` on every `memory.add()` so the
returned results carry provenance. Recall@k is then the fraction of
LoCoMo evidence dia_ids present in the union of dia_ids across the
top-k retrieved memories.

Cost caveat
-----------
Mem0 calls an LLM on every write. Default model is gpt-5-mini. For a
single conversation with ~300 turns, expect a few minutes of
wall-clock and a few cents of API spend. Scale the `--convos` flag
deliberately.

Usage
-----
    export OPENAI_API_KEY=sk-...
    pip install mem0ai sentence-transformers
    python mem0_comparison.py --convos 1 --k 10   # smoke test
    python mem0_comparison.py --k 10              # all 10 conversations
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import uuid
from collections import defaultdict
from pathlib import Path

import numpy as np

# Reuse LoCoMo loader + SDR graph builder + retrieval helpers from phase1.
HERE = Path(__file__).resolve().parent
SDR_BENCH = HERE.parent.parent
sys.path.insert(0, str(SDR_BENCH))
sys.path.insert(0, str(HERE))

from phase1 import (  # noqa: E402
    download_locomo,
    flatten_episodes,
    load_embedder,
    build_graph,
    retrieve_graph,
    retrieve_rag,
    recall_at_k,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


# ──────────────────────────────────────────────────────────────────────
#  Mem0 write / read
# ──────────────────────────────────────────────────────────────────────

def _require_mem0():
    try:
        from mem0 import Memory
    except ImportError as e:
        print(
            "ERROR: mem0ai is not installed. Run:\n    pip install mem0ai\n"
            f"Original error: {e}",
            file=sys.stderr,
        )
        sys.exit(1)
    if not os.environ.get("OPENAI_API_KEY"):
        print(
            "ERROR: OPENAI_API_KEY not set. Mem0 calls an LLM on every write.",
            file=sys.stderr,
        )
        sys.exit(1)
    return Memory


def build_mem0(episodes: list[dict], user_id: str,
               embedder_model: str, llm_model: str,
               verbose: bool = False):
    """Feed each LoCoMo turn into Mem0 as a separate add() call so that
    provenance (dia_id) is attached per turn. Returns the Memory object.

    Mem0 is configured to use the same HuggingFace embedder as our
    graph's `sentence-transformers/all-MiniLM-L6-v2`, so both systems
    share the embedding space and the only variable is the memory
    structure itself. This also sidesteps OpenAI embedding-model
    access (many project-scoped keys don't have it).

    We deliberately do NOT batch turns, because a batched add() would
    consolidate several turns into a single extracted memory and lose
    the per-turn dia_id mapping we need for recall scoring.
    """
    Memory = _require_mem0()
    # Use a fresh qdrant path per conversation so no stale schema (e.g. a
    # 1536-dim collection from a prior OpenAI-embedder run) collides with
    # the 384-dim HuggingFace vectors.
    qdrant_path = Path(tempfile.gettempdir()) / f"mem0_qdrant_{uuid.uuid4().hex[:8]}"
    config = {
        "llm": {
            "provider": "openai",
            "config": {"model": llm_model},
        },
        "embedder": {
            "provider": "huggingface",
            "config": {"model": embedder_model},
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": f"locomo_{user_id}",
                "path": str(qdrant_path),
                "embedding_model_dims": 384,  # all-MiniLM-L6-v2
            },
        },
    }
    memory = Memory.from_config(config)
    for i, ep in enumerate(episodes):
        messages = [{
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"{ep['speaker']}: {ep['text']}",
        }]
        for attempt in range(3):
            try:
                memory.add(
                    messages,
                    user_id=user_id,
                    metadata={
                        "dia_id": ep["dia_id"],
                        "session_num": ep["session_num"],
                        "speaker": ep["speaker"],
                    },
                )
                break
            except Exception as e:
                msg = str(e)
                # openai RateLimitError / 429 — back off and retry.
                if "429" in msg or "rate_limit" in msg.lower():
                    wait = 20 * (attempt + 1)
                    if verbose:
                        print(f"    mem0 rate-limited on {ep['dia_id']}; "
                              f"sleeping {wait}s", file=sys.stderr)
                    time.sleep(wait)
                    continue
                if verbose:
                    print(f"    mem0 add() failed on dia {ep['dia_id']}: {e}",
                          file=sys.stderr)
                break
        # Small pacing gap. 419 turns × 0.15s ≈ 63s extra per convo;
        # keeps tokens/minute well below the 200k cap without materially
        # changing wall-clock.
        time.sleep(0.15)
    return memory


def retrieve_mem0(memory, user_id: str, question: str, k: int,
                  verbose_one: bool = False) -> list[str]:
    """Return a list of dia_ids drawn from Mem0's top-k search results.

    Mem0 consolidates turns into extracted facts, so a single returned
    memory may carry provenance for multiple source turns. We pull the
    `dia_id` (and any per-source dia_id list) off each result's
    metadata and flatten.
    """
    # Mem0 2.x signature.
    results = memory.search(
        query=question,
        filters={"user_id": user_id},
        limit=k,
    )
    dias: list[str] = []
    # Mem0 result shape has been {"results": [{"memory": str, "metadata":
    # {...}, ...}]} in recent versions; earlier versions returned a flat
    # list. Handle both.
    items = results.get("results", results) if isinstance(results, dict) else results
    if verbose_one and items:
        print(f"    [mem0 first result keys: {list(items[0].keys())}]",
              flush=True)
    for item in items or []:
        if not isinstance(item, dict):
            continue
        meta = item.get("metadata") or {}
        # Single-turn provenance (our per-turn add)
        if meta.get("dia_id"):
            dias.append(meta["dia_id"])
        # Some mem0 versions include a list of source message ids
        for key in ("source_dia_ids", "dia_ids"):
            if isinstance(meta.get(key), list):
                dias.extend(meta[key])
    return dias


# ──────────────────────────────────────────────────────────────────────
#  Per-conversation comparison
# ──────────────────────────────────────────────────────────────────────

def compare_one_convo(sample: dict, embedder, *, k: int, seed: int,
                      num_active: int, match_threshold: float,
                      novelty_threshold: float, verbose: bool,
                      args_embedder: str, args_llm: str) -> dict:
    sample_id = sample.get("sample_id", "unknown")
    conversation = sample["conversation"]
    qa_list = sample.get("qa", [])
    episodes = flatten_episodes(conversation)
    if not episodes:
        return {"sample_id": sample_id, "skipped": True}

    print(f"\n━━━  {sample_id}  ━━━")
    print(f"  {len(episodes)} turns  |  {len(qa_list)} QA items")

    # ── SDR graph ──
    t0 = time.time()
    graph, sdr_enc, feats, node_to_dias = build_graph(
        episodes, embedder, seed=seed,
        num_active=num_active,
        match_threshold=match_threshold,
        novelty_threshold=novelty_threshold,
    )
    graph_build_t = time.time() - t0
    print(f"  Graph built: {graph.num_nodes} nodes / {len(episodes)} turns "
          f"in {graph_build_t:.1f}s")

    # ── Mem0 ──
    t0 = time.time()
    print(f"  Mem0 building (LLM call per turn — may take minutes)…",
          flush=True)
    memory = build_mem0(episodes, user_id=sample_id,
                        embedder_model=args_embedder,
                        llm_model=args_llm, verbose=verbose)
    mem0_build_t = time.time() - t0
    print(f"  Mem0 built in {mem0_build_t:.1f}s "
          f"(~{mem0_build_t / max(len(episodes), 1):.2f}s per turn)")

    # ── QA ──
    scores = {"graph": defaultdict(list), "rag": defaultdict(list),
              "mem0": defaultdict(list)}
    first_mem0_peek = True
    for qi, qa in enumerate(qa_list):
        question = qa.get("question")
        evidence = qa.get("evidence", []) or []
        category = str(qa.get("category", "unknown"))
        if not question or not evidence:
            continue
        g = retrieve_graph(graph, sdr_enc, embedder, question, node_to_dias, k=k)
        r = retrieve_rag(feats, episodes, embedder, question, k=k)
        m = retrieve_mem0(memory, user_id=sample_id, question=question, k=k,
                          verbose_one=(first_mem0_peek and verbose))
        first_mem0_peek = False
        for name, retrieved in (("graph", g), ("rag", r), ("mem0", m)):
            rec = recall_at_k(retrieved, evidence)
            if rec is not None:
                scores[name][category].append(rec)

    def _flat_mean(d: dict[str, list[float]]) -> float:
        vals = [v for vs in d.values() for v in vs]
        return float(np.mean(vals)) if vals else 0.0

    overall = {name: _flat_mean(d) for name, d in scores.items()}
    print(f"  Recall@{k}  graph={overall['graph']:.3f}  "
          f"rag={overall['rag']:.3f}  "
          f"mem0={overall['mem0']:.3f}")

    return {
        "sample_id": sample_id,
        "n_episodes": len(episodes),
        "n_graph_nodes": graph.num_nodes,
        "n_qa_scored": sum(len(v) for v in scores["graph"].values()),
        "graph_build_seconds": graph_build_t,
        "mem0_build_seconds": mem0_build_t,
        "overall": overall,
        "by_category": {
            cat: {
                name: float(np.mean(d[cat])) if d.get(cat) else 0.0
                for name, d in scores.items()
            }
            for cat in sorted(set().union(*[d.keys() for d in scores.values()]))
        },
    }


# ──────────────────────────────────────────────────────────────────────
#  Main driver
# ──────────────────────────────────────────────────────────────────────

def main(args):
    path = download_locomo()
    data = json.loads(path.read_text(encoding="utf-8"))
    if args.convos:
        data = data[:args.convos]

    embedder = load_embedder(args.encoder)

    per_convo = []
    for sample in data:
        per_convo.append(compare_one_convo(
            sample, embedder,
            k=args.k, seed=args.seed,
            num_active=args.num_active,
            match_threshold=args.match_threshold,
            novelty_threshold=args.novelty_threshold,
            verbose=args.verbose,
            args_embedder=args.encoder,
            args_llm=args.llm_model,
        ))

    good = [c for c in per_convo if "overall" in c]
    agg = {
        name: float(np.mean([c["overall"][name] for c in good]))
        for name in ("graph", "rag", "mem0")
    } if good else {}

    print("\n" + "=" * 64)
    print(f"SIDE-BY-SIDE SUMMARY  —  Recall@{args.k}  "
          f"(n={len(good)} conversations)")
    print("=" * 64)
    for name, v in agg.items():
        print(f"  {name:<8} {v:.3f}")

    out = {
        "params": vars(args),
        "per_conversation": per_convo,
        "aggregate_recall": agg,
    }
    out_path = HERE / f"mem0_comparison_k{args.k}.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nResults → {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--convos", type=int, default=1,
                    help="Number of conversations (default 1 — this is a "
                         "paid smoke test; scale up deliberately).")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-active", type=int, default=200, dest="num_active")
    ap.add_argument("--match-threshold", type=float, default=0.20,
                    dest="match_threshold")
    ap.add_argument("--novelty-threshold", type=float, default=0.40,
                    dest="novelty_threshold")
    ap.add_argument(
        "--encoder",
        default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument(
        "--llm-model", default="gpt-4o-mini", dest="llm_model",
        help="OpenAI model Mem0 uses for fact extraction. "
             "Default: gpt-4o-mini (widely accessible on project-scoped keys).")
    ap.add_argument("--verbose", action="store_true",
                    help="Log Mem0 add() failures and first-result schema.")
    main(ap.parse_args())
