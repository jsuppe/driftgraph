#!/usr/bin/env python3
"""
Fixed driver for the LoCoMo autoresearch loop.

DO NOT MODIFY THIS FILE. The agent's only job is to improve
experiment.py; the metric and evaluation live here so they
cannot be gamed. Karpathy-style autoresearch.

Usage:
    python run.py                # uses all 10 convos (~30 s per run)
    python run.py --convos 2     # fast smoke run (~6 s)

Output:
    Prints a line   SCORE=<float>  DELTA=<float>  COMPR=<float>
    and exits with status 0 on success, non-zero on experiment error.

The agent should parse SCORE=... and use it as the fitness value for
its propose/keep/revert loop.
"""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCOMO = HERE.parent  # experiments/locomo
sys.path.insert(0, str(LOCOMO.parent.parent))   # sdr-benchmark/
sys.path.insert(0, str(LOCOMO))                  # for phase1 import
sys.path.insert(0, str(HERE))                    # for experiment import

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402
from phase1 import (  # noqa: E402 — all read-only helpers
    download_locomo, flatten_episodes, load_embedder,
    retrieve_rag, recall_at_k, embed,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--convos", type=int, default=None,
                        help="Use first N conversations (default: all 10)")
    parser.add_argument("--k", type=int, default=10,
                        help="Top-k retrieval depth")
    parser.add_argument("--metric", default="delta",
                        choices=["overall", "delta", "delta_mh"],
                        help="Scalar to report as SCORE")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    # Agent's experiment module — imported fresh every run.
    try:
        from importlib import import_module, reload
        import experiment
        experiment = reload(experiment)
    except Exception:
        print("SCORE=nan  DELTA=nan  COMPR=nan  ERROR=import_experiment",
              flush=True)
        traceback.print_exc()
        sys.exit(2)

    # Mandatory public surface the agent must provide.
    required = ["build_memory", "retrieve"]
    missing = [n for n in required if not hasattr(experiment, n)]
    if missing:
        print(f"SCORE=nan  DELTA=nan  COMPR=nan  "
              f"ERROR=missing_symbol:{','.join(missing)}", flush=True)
        sys.exit(3)

    # Load dataset once per run
    data = json.loads(download_locomo().read_text(encoding="utf-8"))
    if args.convos:
        data = data[:args.convos]
    embedder = load_embedder("sentence-transformers/all-MiniLM-L6-v2")

    graph_scores_by_cat = {}
    rag_scores_by_cat = {}
    comps = []
    nodes_total = 0
    episodes_total = 0

    t0 = time.time()
    for sample in data:
        episodes = flatten_episodes(sample["conversation"])
        if not episodes:
            continue
        qa_list = sample.get("qa", []) or []

        # --- Agent's memory build ---
        try:
            memory = experiment.build_memory(episodes, embedder)
        except Exception:
            print("SCORE=nan  DELTA=nan  COMPR=nan  ERROR=build_memory",
                  flush=True)
            traceback.print_exc()
            sys.exit(4)

        # Count nodes if the returned object has that attribute; compression
        # is optional — agents may return any retrieval object.
        n_eps = len(episodes)
        n_nodes = getattr(memory, "num_nodes", n_eps)
        comps.append(n_eps / max(1, n_nodes))
        nodes_total += n_nodes
        episodes_total += n_eps

        # Use the SAME embeddings the graph consumed. This is how we keep
        # the comparison apples-to-apples: if experiment.py preprocesses
        # the text (e.g. prepends a speaker prefix), the RAG baseline
        # gets that same enriched representation. The only remaining
        # difference between the two retrieval paths is the graph vs.
        # flat-cosine lookup mechanism.
        feats = getattr(memory, "embeddings", None)
        if feats is None:
            # Fallback for agents that don't store the embeddings.
            feats = embed(embedder, [e["text"] for e in episodes])

        for qa in qa_list:
            q = qa.get("question")
            ev = qa.get("evidence", []) or []
            cat = str(qa.get("category", "unknown"))
            if not q or not ev:
                continue

            try:
                g_ret = experiment.retrieve(memory, q, embedder, k=args.k)
            except Exception:
                print("SCORE=nan  DELTA=nan  COMPR=nan  ERROR=retrieve",
                      flush=True)
                traceback.print_exc()
                sys.exit(5)
            r_ret = retrieve_rag(feats, episodes, embedder, q, k=args.k)

            g_r = recall_at_k(g_ret, ev)
            r_r = recall_at_k(r_ret, ev)
            if g_r is not None:
                graph_scores_by_cat.setdefault(cat, []).append(g_r)
            if r_r is not None:
                rag_scores_by_cat.setdefault(cat, []).append(r_r)

    wall = time.time() - t0
    all_g = [v for vs in graph_scores_by_cat.values() for v in vs]
    all_r = [v for vs in rag_scores_by_cat.values() for v in vs]
    g_mean = float(np.mean(all_g)) if all_g else 0.0
    r_mean = float(np.mean(all_r)) if all_r else 0.0
    delta = g_mean - r_mean
    mh_g = np.mean(graph_scores_by_cat.get("2", [0.0])) if graph_scores_by_cat.get("2") else 0.0
    mh_r = np.mean(rag_scores_by_cat.get("2", [0.0])) if rag_scores_by_cat.get("2") else 0.0
    delta_mh = float(mh_g - mh_r)
    comp_mean = float(np.mean(comps)) if comps else 0.0

    if args.metric == "overall":
        score = g_mean
    elif args.metric == "delta":
        score = delta
    else:  # delta_mh
        score = delta_mh

    if not args.quiet:
        print(f"  walltime={wall:.1f}s  n_qa={len(all_g)}  "
              f"episodes={episodes_total}  nodes={nodes_total}", flush=True)
        print(f"  graph_recall={g_mean:.4f}  rag_recall={r_mean:.4f}  "
              f"multihop_delta={delta_mh:+.4f}", flush=True)

    # The ONE line the agent parses.
    print(f"SCORE={score:.6f}  DELTA={delta:+.6f}  "
          f"COMPR={comp_mean:.3f}  WALL={wall:.1f}", flush=True)


if __name__ == "__main__":
    main()
