#!/usr/bin/env python3
"""
Bitemporal-awareness QA experiment harness.

Runs five retrieval arms against a question set ingested in an AGE
project schema, composes a Haiku-grounded answer from each arm's
top-K retrieved claims, and writes per-question outputs to JSON for
separate Sonnet scoring (eval_bitemporal_score.py).

Arms
----
  A   Full Driftgraph  : active filter ON  + SUPERSEDES in PPR
  B1  Latest-only      : active filter ON  + SUPERSEDES dropped
  B2  All-claims       : active filter OFF + SUPERSEDES dropped  ← load-bearing
  B3  Edges-no-filter  : active filter OFF + SUPERSEDES in PPR
  C   Flat RAG         : pgvector cosine over claim_subject_emb only

For fairness, all arms feed the answer composer the same
(subject, predicate, object, polarity) tuple — no temporal metadata
leaks into the prompt. Differences come from which facts surface.

Usage
-----
    # After running gen_bitemporal_questions.py and ingesting the
    # corpus into project `kernel_v1_bitemporal_exp`:
    python eval_bitemporal.py \\
        --questions bitemporal_questions_v1.json \\
        --project kernel_v1_bitemporal_exp \\
        --answer-model claude-haiku-4-5 \\
        --out results/bitemporal_eval_<run>.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
SDR_BENCH = HERE.parent.parent
sys.path.insert(0, str(SDR_BENCH))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from experiments.v03.schema import connect                             # noqa
from experiments.v03.embed import (                                    # noqa
    Embedder, ENTITY_EMBED_MODEL, ENTITY_EMB_DIM,
)
from experiments.v03.retrieve import HippoRetriever, RetrievalResult   # noqa
from experiments.v03.llm_backend import (                              # noqa
    OllamaBackend, AnthropicBackend,
)


RESULTS_DIR = HERE / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


ARMS = {
    # (include_superseded, include_supersedes_in_ppr)
    "A":  (False, True),
    "B1": (False, False),
    "B2": (True,  False),
    "B3": (True,  True),
    # C is handled separately (flat RAG, no graph)
}


# ────────────────────────────────────────────────────────────────────
#  Flat RAG (arm C)
# ────────────────────────────────────────────────────────────────────

FLAT_FETCH_CLAIMS = """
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
       c.polarity AS polarity,
       ep.episode_id AS episode_id
"""


def flat_rag_query(sess, entity_embedder: Embedder, question: str,
                   k: int) -> list[dict]:
    """Arm C — pure vec_query + claim fetch. No active filter, no PPR.
    Mirrors the simplest possible 'vector DB over claims' baseline."""
    q_emb = entity_embedder.embed(question)
    hits = sess.vec_query("claim_subject_emb", q_emb, k=k)
    if not hits:
        return []
    vids = [vid for vid, _ in hits]
    score_by_vid = {vid: sc for vid, sc in hits}
    rows = sess.run(FLAT_FETCH_CLAIMS, vids=vids).data()
    for r in rows:
        r["score"] = score_by_vid.get(int(r["vid"]), 0.0)
    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows


# ────────────────────────────────────────────────────────────────────
#  Answer composition
# ────────────────────────────────────────────────────────────────────

ANSWER_PROMPT = """You are answering a software-engineering question using facts retrieved from a knowledge graph.

QUESTION: {question}

FACTS retrieved (in order of relevance):
{facts}

Answer the question using ONLY these facts. If the facts don't support a clear answer, reply exactly: "The knowledge graph does not currently contain enough information to answer this." Do not speculate.

If a fact says a feature was reverted, removed, or superseded, say so plainly. If multiple facts contradict each other, surface that contradiction.

ANSWER (1-3 sentences, plain text, no markdown):"""


def format_facts(items: list[dict]) -> str:
    """Uniform fact rendering across all arms — no temporal metadata."""
    if not items:
        return "  (no facts retrieved)"
    lines = []
    for r in items:
        subj = (r.get("subject_text") or r.get("subject") or "").strip()
        pred = (r.get("predicate_text") or r.get("predicate") or "").strip()
        obj = (r.get("object_text") or r.get("object") or "").strip() or "(no value)"
        polarity = r.get("polarity") or "positive"
        prefix = "NOT " if polarity == "negative" else ""
        lines.append(f"  - {subj} [{pred}] {prefix}{obj}")
    return "\n".join(lines)


def compose_answer(backend: AnthropicBackend, question: str,
                   facts: list[dict]) -> str:
    prompt = ANSWER_PROMPT.format(
        question=question,
        facts=format_facts(facts),
    )
    return backend.complete(
        system="",
        prompt=prompt,
        max_tokens=200,
        temperature=0.0,
        cache_system=False,
    ).strip()


# ────────────────────────────────────────────────────────────────────
#  Per-arm result shape
# ────────────────────────────────────────────────────────────────────

def hippo_to_dict(r: RetrievalResult) -> dict:
    return {
        "claim_id": r.claim_id,
        "subject_text": r.subject_text,
        "predicate_text": r.predicate_text,
        "object_text": r.object_text,
        "polarity": r.polarity,
        "episode_id": r.episode_id,
        "recall_score": r.recall_score,
        "recognition_score": r.recognition_score,
        "ppr_score": r.ppr_score,
        "final_score": r.final_score,
        # invalidated_at intentionally omitted from the answer-prompt
        # facts; included here only for diagnostics in the saved record.
        "invalidated_at": r.invalidated_at,
    }


# ────────────────────────────────────────────────────────────────────
#  Driver
# ────────────────────────────────────────────────────────────────────

def main(args):
    questions_path = Path(args.questions)
    if not questions_path.exists():
        sys.exit(f"questions file missing: {questions_path}")
    payload = json.loads(questions_path.read_text(encoding="utf-8"))
    questions = payload["questions"]
    if args.max_questions:
        questions = questions[:args.max_questions]
    print(f"Loaded {len(questions)} questions", flush=True)

    drv = connect()
    ollama_url = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    print(f"Ollama: {ollama_url}", flush=True)
    print(f"Project schema: {args.project}", flush=True)

    # Two embedders kept consistent with the ingest stack.
    nomic = Embedder(endpoint=ollama_url)  # episode text / rationale
    mxbai = Embedder(model=ENTITY_EMBED_MODEL, endpoint=ollama_url,
                     expected_dim=ENTITY_EMB_DIM)

    retriever = HippoRetriever(
        driver=drv,
        embedder=nomic,
        entity_embedder=mxbai,
        ollama_endpoint=ollama_url,
        final_k=args.top_k,
        recall_k=max(20, args.top_k * 4),
        seed_top_n=8,
        database=args.project,
    )

    if args.answer_backend == "ollama":
        answer_backend = OllamaBackend(
            model=args.answer_model, endpoint=ollama_url,
        )
        print(f"Answer backend: Ollama ({args.answer_model}) @ "
              f"{ollama_url}", flush=True)
    else:
        answer_backend = AnthropicBackend(model=args.answer_model)
        print(f"Answer backend: Anthropic ({args.answer_model})",
              flush=True)

    arms = list(ARMS.keys()) + (["C"] if not args.skip_flat else [])
    if args.arms:
        arms = [a for a in args.arms.split(",") if a]

    print(f"Arms: {arms}", flush=True)

    out_records: list[dict] = []
    t0 = time.time()
    for qi, q in enumerate(questions):
        qid = q["qid"]
        question_text = q["question"]
        per_arm: dict[str, dict] = {}

        for arm in arms:
            t = time.time()
            try:
                if arm == "C":
                    with drv.session(graph=args.project) as sess:
                        facts = flat_rag_query(
                            sess, mxbai, question_text, k=args.top_k
                        )
                else:
                    inc_sup, inc_ppr = ARMS[arm]
                    res = retriever.query(
                        question_text,
                        include_superseded=inc_sup,
                        include_supersedes_in_ppr=inc_ppr,
                    )
                    facts = [hippo_to_dict(r) for r in res[:args.top_k]]
                retrieval_secs = time.time() - t

                t = time.time()
                answer = compose_answer(
                    answer_backend, question_text, facts
                )
                answer_secs = time.time() - t

                per_arm[arm] = {
                    "facts": facts,
                    "answer": answer,
                    "retrieval_seconds": round(retrieval_secs, 2),
                    "answer_seconds": round(answer_secs, 2),
                }
            except Exception as e:
                per_arm[arm] = {"error": repr(e)}

        out_records.append({
            "qid": qid,
            "kind": q["kind"],
            "question": question_text,
            "expected_state": q["expected_state"],
            "feature_summary": q.get("feature_summary", ""),
            "orig_sha": q.get("orig_sha"),
            "rev_sha": q.get("rev_sha"),
            "sha": q.get("sha"),
            "arms": per_arm,
        })

        if (qi + 1) % 5 == 0 or qi == len(questions) - 1:
            elapsed = time.time() - t0
            rate = (qi + 1) / max(1.0, elapsed)
            eta = (len(questions) - qi - 1) / max(rate, 1e-6)
            print(f"  [{qi+1}/{len(questions)}] "
                  f"elapsed={elapsed:.0f}s eta={eta:.0f}s", flush=True)

    elapsed = time.time() - t0
    run_id = time.strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out) if args.out else (
        RESULTS_DIR / f"bitemporal_eval_{run_id}.json"
    )
    out_path.write_text(json.dumps({
        "run_id": run_id,
        "project": args.project,
        "answer_model": args.answer_model,
        "top_k": args.top_k,
        "arms": arms,
        "n_questions": len(questions),
        "wall_seconds": elapsed,
        "backend_usage": {
            "name": answer_backend.name,
            "model": answer_backend.model,
            "calls": getattr(answer_backend, "calls", 0),
            "errors": getattr(answer_backend, "errors", 0),
            "input_tokens": getattr(
                answer_backend, "total_input_tokens", None),
            "output_tokens": getattr(
                answer_backend, "total_output_tokens", None),
        },
        "records": out_records,
    }, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)
    print(f"BITEMPORAL EVAL — {len(questions)} q × {len(arms)} arms")
    print("=" * 70)
    print(f"  Wall time:                  {elapsed:.0f} s")
    print(f"  Answer-backend calls:       "
          f"{getattr(answer_backend, 'calls', 0)} "
          f"(errors: {getattr(answer_backend, 'errors', 0)})")
    if hasattr(answer_backend, "total_input_tokens"):
        print(f"  Answer-model input tokens:  "
              f"{answer_backend.total_input_tokens}")
        print(f"  Answer-model output tokens: "
              f"{answer_backend.total_output_tokens}")
    print(f"  Saved -> {out_path}")
    drv.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True,
                    help="JSON produced by gen_bitemporal_questions.py")
    ap.add_argument("--project", required=True,
                    help="AGE project schema name (must be pre-ingested).")
    ap.add_argument("--answer-backend",
                    choices=["ollama", "anthropic"],
                    default="ollama",
                    dest="answer_backend",
                    help="Backend for answer composition (default: ollama).")
    ap.add_argument("--answer-model", default="llama3.1:8b",
                    dest="answer_model",
                    help="Model for answer composition. Defaults to "
                         "llama3.1:8b for ollama backend; use "
                         "claude-haiku-4-5 for anthropic.")
    ap.add_argument("--top-k", type=int, default=8, dest="top_k",
                    help="Top-K retrieved facts per arm fed to the "
                         "answer composer.")
    ap.add_argument("--arms", default=None,
                    help="Comma-separated subset of {A,B1,B2,B3,C} "
                         "(default: all).")
    ap.add_argument("--skip-flat", action="store_true",
                    dest="skip_flat",
                    help="Skip arm C (flat RAG).")
    ap.add_argument("--max-questions", type=int, default=None,
                    dest="max_questions",
                    help="Cap question count for fast iteration.")
    ap.add_argument("--out", default=None,
                    help="Output JSON path "
                         "(default: results/bitemporal_eval_<ts>.json)")
    main(ap.parse_args())
