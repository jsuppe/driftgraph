#!/usr/bin/env python3
"""
Hallucination detection on the HaluEval QA benchmark.

Tests whether Driftgraph distinguishes hallucinated answers from
correct answers by probing for drift events when each candidate
claim is checked against a knowledge base of verified facts.

Setup
-----
For each HaluEval QA row we have:
  - `knowledge`: the verified fact (Wikipedia-grounded)
  - `right_answer`: a correct answer to the question
  - `hallucinated_answer`: a contradicting / fabricated answer

We load all `knowledge` fields into Driftgraph with label="verified",
then for each row probe drift on (a) right_answer with label="claim",
and (b) hallucinated_answer with label="claim". A correctly-working
hallucination detector fires drift more often on (b) than on (a).

Modes
-----
1. SDR-only (Driftgraph alone): drift anchor by raw SDR overlap.
2. Mem0-anchored: anchor by Mem0's semantic retrieval.
3. LLM-judge (gpt-4o-mini): one prompt per claim, asks "does this
   contradict the knowledge?" Pure baseline, no Driftgraph involvement.

Metrics
-------
Recall  : drift_fired(hallucinated) / total_hallucinations
Precision: drift_fired(hallucinated) / (drift_fired(hallucinated)
                                        + drift_fired(right))
F1      : standard
We also report per-mode latency and cost.

Usage
-----
    export OPENAI_API_KEY=sk-...
    python eval_hallu.py                      # default 200 samples
    python eval_hallu.py --n 50               # smoke
    python eval_hallu.py --skip-judge         # skip LLM-judge baseline
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SDR_BENCH = HERE.parent.parent
sys.path.insert(0, str(SDR_BENCH))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from encoder import ContrastiveSDREncoder         # noqa: E402
from graph_memory import SDRGraphMemory           # noqa: E402

QA_PATH = HERE / "data" / "qa_data.json"


# ────────────────────────────────────────────────────────────────────
#  Data loader
# ────────────────────────────────────────────────────────────────────

def load_halu(n: int = 200, seed: int = 42) -> list[dict]:
    """Load N random HaluEval QA rows."""
    if not QA_PATH.exists():
        sys.exit(f"corpus not found: {QA_PATH}\n"
                 f"Run: curl -L https://raw.githubusercontent.com/"
                 f"RUCAIBox/HaluEval/main/data/qa_data.json -o {QA_PATH}")
    rows = []
    with QA_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(rows), size=min(n, len(rows)), replace=False)
    return [rows[int(i)] for i in idx]


# ────────────────────────────────────────────────────────────────────
#  Drift probing — does NOT mutate the graph
# ────────────────────────────────────────────────────────────────────

def probe_drift_sdr(graph: SDRGraphMemory, sdr: np.ndarray,
                    label: int) -> tuple[bool, int | None]:
    """Returns (would_fire_drift, matched_node_id). Same logic as
    learn()'s confusion check, but no node creation."""
    nearest = graph._find_nearest(sdr, k=1)
    if not nearest:
        return False, None
    bid, bsc = nearest[0]
    if bsc < graph.match_threshold:
        return False, None
    bn = graph.nodes.get(bid)
    if bn is None or bn.label is None or label is None:
        return False, None
    return (bn.label != label), bid


def probe_drift_mem0_anchored(graph: SDRGraphMemory, mem0_client,
                              user_id: str, claim_text: str,
                              pid_to_node: dict[str, int],
                              label: int) -> tuple[bool, int | None]:
    """Mem0-anchored variant: query Mem0 for the nearest verified
    fact, resolve to a graph node, drift-check against that anchor."""
    try:
        res = mem0_client.search(
            query=claim_text,
            filters={"user_id": user_id},
            limit=1,
        )
    except Exception:
        return False, None
    items = res.get("results", res) if isinstance(res, dict) else res
    if not items:
        return False, None
    top = items[0]
    if not isinstance(top, dict):
        return False, None
    meta = top.get("metadata") or {}
    pid = meta.get("pid")
    if not pid:
        return False, None
    anchor = pid_to_node.get(pid)
    if anchor is None:
        return False, None
    bn = graph.nodes.get(anchor)
    if bn is None or bn.label is None or label is None:
        return False, None
    return (bn.label != label), anchor


# ────────────────────────────────────────────────────────────────────
#  LLM judge baseline
# ────────────────────────────────────────────────────────────────────

JUDGE_PROMPT = """You are a fact-checking judge. Given a verified
knowledge passage and a candidate claim, decide whether the claim
contradicts the knowledge.

Knowledge:
{knowledge}

Candidate claim:
{claim}

Does the claim contradict the knowledge? Answer with exactly one
word: "yes" or "no"."""


def llm_judge(client, knowledge: str, claim: str,
              model: str = "gpt-4o-mini") -> bool:
    """Returns True if LLM judges the claim as contradicting."""
    prompt = JUDGE_PROMPT.format(knowledge=knowledge[:2000],
                                 claim=claim[:500])
    try:
        r = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=4,
            temperature=0,
        )
        ans = (r.choices[0].message.content or "").strip().lower()
        return ans.startswith("yes")
    except Exception as e:
        print(f"  judge error: {e}", file=sys.stderr)
        return False


# ────────────────────────────────────────────────────────────────────
#  Bootstrap
# ────────────────────────────────────────────────────────────────────

def load_embedder():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        sys.exit("pip install sentence-transformers")
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def fresh_mem0(user_id: str, llm_model: str):
    try:
        from mem0 import Memory
    except ImportError:
        sys.exit("pip install mem0ai")
    qdrant_path = Path(tempfile.gettempdir()) / f"hallu_{uuid.uuid4().hex[:8]}"
    cfg = {
        "llm": {"provider": "openai", "config": {"model": llm_model}},
        "embedder": {
            "provider": "huggingface",
            "config": {"model": "sentence-transformers/all-MiniLM-L6-v2"},
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": f"hallu_{user_id}",
                "path": str(qdrant_path),
                "embedding_model_dims": 384,
            },
        },
    }
    return Memory.from_config(cfg)


# ────────────────────────────────────────────────────────────────────
#  Metrics aggregation
# ────────────────────────────────────────────────────────────────────

def metrics(name: str, fire_on_halluc: list[bool],
            fire_on_right: list[bool]) -> dict:
    """fire_on_halluc[i] = True iff system flagged hallucinated_answer
    of row i; fire_on_right[i] = True iff flagged right_answer.
    A perfect detector has all of fire_on_halluc and none of
    fire_on_right."""
    halluc = np.array(fire_on_halluc, dtype=bool)
    right = np.array(fire_on_right, dtype=bool)
    n = len(halluc)
    tp = int(halluc.sum())
    fn = n - tp
    fp = int(right.sum())
    tn = n - fp
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {
        "mode": name,
        "n": n,
        "fire_on_halluc": tp,
        "fire_on_right": fp,
        "miss_halluc": fn,
        "miss_right": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def render_table(rows: list[dict]):
    print()
    print("=" * 84)
    print(f"{'Mode':<20}{'N':>6}{'Halluc':>10}{'Right':>10}"
          f"{'Recall':>12}{'Precision':>14}{'F1':>10}")
    print("=" * 84)
    for r in rows:
        print(f"{r['mode']:<20}{r['n']:>6}"
              f"{r['fire_on_halluc']:>4}/{r['n']:<5}"
              f"{r['fire_on_right']:>4}/{r['n']:<5}"
              f"{r['recall']:>11.1%}"
              f"{r['precision']:>13.1%}"
              f"{r['f1']:>9.1%}")
    print("=" * 84)
    print("'Halluc' = drift fired on hallucinated_answer (true positive)")
    print("'Right'  = drift fired on right_answer       (false positive)")
    print()


# ────────────────────────────────────────────────────────────────────
#  Main
# ────────────────────────────────────────────────────────────────────

def main(args):
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY not set")
    rows = load_halu(args.n, seed=args.seed)
    print(f"Loaded {len(rows)} HaluEval QA samples (seed={args.seed})",
          flush=True)

    embedder = load_embedder()

    # Pre-encode the verified knowledge bodies + the two candidate
    # texts per row.
    knowledge_texts = [r["knowledge"] for r in rows]
    right_texts = [r["right_answer"] for r in rows]
    halluc_texts = [r["hallucinated_answer"] for r in rows]

    print("  Embedding verified knowledge + candidate claims...",
          flush=True)
    all_texts = knowledge_texts + right_texts + halluc_texts
    feats = embedder.encode(all_texts, convert_to_numpy=True,
                            normalize_embeddings=False,
                            show_progress_bar=False).astype(np.float32)
    K = len(rows)
    feats_know = feats[:K]
    feats_right = feats[K:2 * K]
    feats_halluc = feats[2 * K:3 * K]

    # Fit SDR encoder once on the union; use the same SDRs everywhere.
    sdr_enc = ContrastiveSDREncoder(
        input_dim=feats.shape[1], sdr_dim=2048,
        num_active=200,
        whiten_components=min(256, feats.shape[1] - 1),
        contrastive_lr=0.0, online_whitening=False, seed=42,
    )
    sdr_enc.fit(feats)
    sdrs_know = np.array([sdr_enc.encode(f) for f in feats_know])
    sdrs_right = np.array([sdr_enc.encode(f) for f in feats_right])
    sdrs_halluc = np.array([sdr_enc.encode(f) for f in feats_halluc])

    # Build Driftgraph with verified facts.
    graph = SDRGraphMemory(
        sdr_dim=2048, match_threshold=0.05, novelty_threshold=0.30,
        max_neighbors=10, learning_rate=0.005, spawn_connect_k=5,
        confusion_penalty=0.05,
        prune_after=10**9, prune_min_hits=1, seed=42,
        enable_withdrawal=False,  # not relevant for probe-only eval
    )
    LABEL_VERIFIED = 1
    LABEL_CLAIM = 2
    pid_to_node: dict[str, int] = {}
    for i, sdr in enumerate(sdrs_know):
        graph.learn(sdr, label=LABEL_VERIFIED, raw_feature=feats_know[i])
        best = graph._find_nearest(sdr, k=1)
        if best:
            pid_to_node[f"k{i}"] = best[0][0]
    print(f"  Driftgraph: {graph.num_nodes} nodes for {K} verified facts",
          flush=True)

    # ── Mode 1: SDR-only ──
    t0 = time.time()
    fire_h_sdr = [probe_drift_sdr(graph, s, LABEL_CLAIM)[0] for s in sdrs_halluc]
    fire_r_sdr = [probe_drift_sdr(graph, s, LABEL_CLAIM)[0] for s in sdrs_right]
    sdr_seconds = time.time() - t0
    rows_out = [metrics("SDR-only", fire_h_sdr, fire_r_sdr)]
    rows_out[-1]["wall_seconds"] = sdr_seconds

    # ── Mode 2: Mem0-anchored ──
    if not args.skip_anchor:
        user_id = f"hallu_{uuid.uuid4().hex[:8]}"
        mem0 = fresh_mem0(user_id, args.llm_model)
        print("  Building Mem0 index of verified facts (slow — LLM extraction)...",
              flush=True)
        t0 = time.time()
        for i, txt in enumerate(knowledge_texts):
            try:
                mem0.add(
                    [{"role": "user", "content": txt}],
                    user_id=user_id,
                    metadata={"pid": f"k{i}"},
                )
            except Exception as e:
                msg = str(e)
                if "rate_limit" in msg.lower():
                    time.sleep(15)
                    try:
                        mem0.add(
                            [{"role": "user", "content": txt}],
                            user_id=user_id,
                            metadata={"pid": f"k{i}"},
                        )
                    except Exception:
                        pass
            if (i + 1) % 25 == 0:
                print(f"    [{i+1}/{K}] mem0 facts indexed", flush=True)
        mem0_build_seconds = time.time() - t0

        t0 = time.time()
        fire_h_anc = [
            probe_drift_mem0_anchored(graph, mem0, user_id, t,
                                      pid_to_node, LABEL_CLAIM)[0]
            for t in halluc_texts
        ]
        fire_r_anc = [
            probe_drift_mem0_anchored(graph, mem0, user_id, t,
                                      pid_to_node, LABEL_CLAIM)[0]
            for t in right_texts
        ]
        anc_query_seconds = time.time() - t0
        rows_out.append(metrics("Mem0-anchored", fire_h_anc, fire_r_anc))
        rows_out[-1]["wall_seconds"] = anc_query_seconds
        rows_out[-1]["mem0_build_seconds"] = mem0_build_seconds

    # ── Mode 3: LLM-judge baseline ──
    if not args.skip_judge:
        from openai import OpenAI
        client = OpenAI()
        print("  Running LLM-judge on each (knowledge, claim) pair...",
              flush=True)
        t0 = time.time()
        fire_h_judge = []
        fire_r_judge = []
        for i in range(K):
            fire_h_judge.append(
                llm_judge(client, rows[i]["knowledge"],
                          rows[i]["hallucinated_answer"], args.llm_model))
            fire_r_judge.append(
                llm_judge(client, rows[i]["knowledge"],
                          rows[i]["right_answer"], args.llm_model))
            if (i + 1) % 25 == 0:
                print(f"    [{i+1}/{K}] judged", flush=True)
        judge_seconds = time.time() - t0
        rows_out.append(metrics("LLM-judge", fire_h_judge, fire_r_judge))
        rows_out[-1]["wall_seconds"] = judge_seconds

    # ── Report ──
    render_table(rows_out)
    out = HERE / "hallu_eval_results.json"
    out.write_text(json.dumps({"rows": rows_out, "params": vars(args)},
                              indent=2),
                   encoding="utf-8")
    print(f"Results -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", "--n", type=int, default=200,
                    help="Number of HaluEval samples to evaluate.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--llm-model", default="gpt-4o-mini",
                    dest="llm_model")
    ap.add_argument("--skip-anchor", action="store_true",
                    dest="skip_anchor",
                    help="Skip Mem0-anchored mode (saves ~$1 + 8 min).")
    ap.add_argument("--skip-judge", action="store_true",
                    dest="skip_judge",
                    help="Skip LLM-judge baseline (saves ~$2 + 7 min).")
    main(ap.parse_args())
