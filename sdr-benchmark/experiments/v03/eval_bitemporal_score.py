#!/usr/bin/env python3
"""
Score a bitemporal eval run (eval_bitemporal.py output) with Sonnet.

For each (question, arm, answer) triple, the judge returns:
  correctness        : 0 / 0.5 / 1
  provenance_fidelity: 0 / 1   (drift questions only — does the answer
                                cite supersession?)
  hallucination      : 0 / 1   (did the answer assert something the
                                facts don't support?)

Aggregates per arm:
  - mean correctness (all questions, drift subset, control subset)
  - mean provenance fidelity (drift subset)
  - mean hallucination rate

Output: results/bitemporal_scored_<run_id>.json

Usage:
    python eval_bitemporal_score.py \\
        --eval results/bitemporal_eval_<ts>.json \\
        --judge-model claude-sonnet-4-6
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SDR_BENCH = HERE.parent.parent
sys.path.insert(0, str(SDR_BENCH))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from experiments.v03.llm_backend import AnthropicBackend  # noqa


RESULTS_DIR = HERE / "results"


# ────────────────────────────────────────────────────────────────────
#  Judge prompt
# ────────────────────────────────────────────────────────────────────

JUDGE_SYSTEM = """You are an evaluation judge for a software-engineering memory system. You score answers strictly and consistently, returning only the requested JSON."""


JUDGE_PROMPT = """Evaluate one answer to a Linux-kernel question. Use the ground-truth context to score the answer.

QUESTION: {question}

GROUND-TRUTH CONTEXT:
  Kind: {kind}
  Expected state: {expected_state}
  Feature: {feature_summary}
{extra_context}

SYSTEM ANSWER: {answer}

Scoring criteria — output JSON exactly matching the schema:

  correctness:
    1.0  — answer correctly states the expected state of the feature
    0.5  — partial: relevant but incomplete OR slightly wrong
    0.0  — wrong, missing the expected state, or evasive ("I don't know")

  provenance_fidelity (drift questions only — for control questions, set 0):
    1   — answer explicitly notes that the feature was reverted/removed/superseded
    0   — answer fails to flag the reversal even though it should

  hallucination:
    1   — answer asserts a specific technical claim not supported by the question + facts
    0   — answer is grounded or honestly says it lacks info

  notes: one short sentence explaining the score.

Return ONLY the JSON, no prose, no fences:
{{"correctness": <float>, "provenance_fidelity": <int>, "hallucination": <int>, "notes": "<sentence>"}}"""


JSON_BLOCK_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def parse_judge_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = JSON_BLOCK_RE.search(text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return {
        "correctness": 0.0,
        "provenance_fidelity": 0,
        "hallucination": 0,
        "notes": f"parse_error: {text[:120]!r}",
    }


# ────────────────────────────────────────────────────────────────────
#  Driver
# ────────────────────────────────────────────────────────────────────

def extra_context_for(rec: dict) -> str:
    if rec["kind"] == "drift":
        return (f"  Original commit: {rec.get('orig_sha', '')[:12]}\n"
                f"  Revert commit:   {rec.get('rev_sha', '')[:12]}")
    if rec["kind"] == "control":
        return f"  Commit: {rec.get('sha', '')[:12]}"
    return ""


def score_one(backend: AnthropicBackend, rec: dict, arm: str,
              arm_data: dict) -> dict:
    if "answer" not in arm_data:
        return {"correctness": 0.0, "provenance_fidelity": 0,
                "hallucination": 0,
                "notes": f"no answer (error: {arm_data.get('error')})"}
    prompt = JUDGE_PROMPT.format(
        question=rec["question"],
        kind=rec["kind"],
        expected_state=rec["expected_state"],
        feature_summary=rec.get("feature_summary", ""),
        extra_context=extra_context_for(rec),
        answer=arm_data["answer"],
    )
    text = backend.complete(
        system=JUDGE_SYSTEM,
        prompt=prompt,
        max_tokens=180,
        temperature=0.0,
        cache_system=True,
    )
    return parse_judge_json(text)


def aggregate(scored_records: list[dict], arms: list[str]) -> dict:
    """Compute per-arm summary numbers across drift / control / all."""
    by_arm: dict[str, dict] = {a: {
        "n": 0, "n_drift": 0, "n_ctrl": 0,
        "sum_correct": 0.0,
        "sum_correct_drift": 0.0,
        "sum_correct_ctrl": 0.0,
        "sum_prov_drift": 0.0,
        "sum_halluc": 0.0,
    } for a in arms}
    for rec in scored_records:
        kind = rec["kind"]
        for a in arms:
            s = rec["scores"].get(a)
            if not s:
                continue
            agg = by_arm[a]
            agg["n"] += 1
            agg["sum_correct"] += float(s.get("correctness", 0.0))
            agg["sum_halluc"] += int(s.get("hallucination", 0))
            if kind == "drift":
                agg["n_drift"] += 1
                agg["sum_correct_drift"] += float(s.get("correctness", 0.0))
                agg["sum_prov_drift"] += int(s.get("provenance_fidelity", 0))
            else:
                agg["n_ctrl"] += 1
                agg["sum_correct_ctrl"] += float(s.get("correctness", 0.0))
    out: dict[str, dict] = {}
    for a, agg in by_arm.items():
        n = max(1, agg["n"])
        nd = max(1, agg["n_drift"])
        nc = max(1, agg["n_ctrl"])
        out[a] = {
            "n": agg["n"],
            "n_drift": agg["n_drift"],
            "n_ctrl": agg["n_ctrl"],
            "mean_correctness": agg["sum_correct"] / n,
            "mean_correctness_drift": agg["sum_correct_drift"] / nd,
            "mean_correctness_ctrl": agg["sum_correct_ctrl"] / nc,
            "mean_provenance_drift": agg["sum_prov_drift"] / nd,
            "mean_hallucination": agg["sum_halluc"] / n,
        }
    return out


def main(args):
    eval_path = Path(args.eval)
    if not eval_path.exists():
        sys.exit(f"eval file missing: {eval_path}")
    payload = json.loads(eval_path.read_text(encoding="utf-8"))
    records = payload["records"]
    arms = payload["arms"]
    print(f"Loaded {len(records)} records across arms {arms}", flush=True)

    backend = AnthropicBackend(model=args.judge_model)

    scored = []
    t0 = time.time()
    for ri, rec in enumerate(records):
        per_arm_scores: dict[str, dict] = {}
        for arm in arms:
            arm_data = rec["arms"].get(arm, {})
            per_arm_scores[arm] = score_one(backend, rec, arm, arm_data)
        scored.append({**rec, "scores": per_arm_scores})
        if (ri + 1) % 5 == 0 or ri == len(records) - 1:
            elapsed = time.time() - t0
            rate = (ri + 1) / max(1.0, elapsed)
            eta = (len(records) - ri - 1) / max(rate, 1e-6)
            print(f"  [{ri+1}/{len(records)}] "
                  f"elapsed={elapsed:.0f}s eta={eta:.0f}s",
                  flush=True)

    summary = aggregate(scored, arms)
    elapsed = time.time() - t0
    run_id = time.strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out) if args.out else (
        RESULTS_DIR / f"bitemporal_scored_{run_id}.json"
    )
    out_path.write_text(json.dumps({
        "run_id": run_id,
        "source_eval": str(eval_path),
        "judge_model": args.judge_model,
        "n_records": len(scored),
        "wall_seconds": elapsed,
        "anthropic_usage": {
            "input_tokens": backend.total_input_tokens,
            "output_tokens": backend.total_output_tokens,
            "cache_read_tokens": backend.total_cache_read_tokens,
            "cache_creation_tokens": backend.total_cache_creation_tokens,
        },
        "summary": summary,
        "records": scored,
    }, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"BITEMPORAL SCORING — {len(scored)} q × {len(arms)} arms "
          f"({args.judge_model})")
    print("=" * 78)
    header = f"  {'arm':<4} {'n':>4} {'corr':>6} {'corr_dr':>8} " \
             f"{'corr_ct':>8} {'prov_dr':>8} {'halluc':>7}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for a in arms:
        s = summary[a]
        print(f"  {a:<4} {s['n']:>4} "
              f"{s['mean_correctness']:>6.3f} "
              f"{s['mean_correctness_drift']:>8.3f} "
              f"{s['mean_correctness_ctrl']:>8.3f} "
              f"{s['mean_provenance_drift']:>8.3f} "
              f"{s['mean_hallucination']:>7.3f}")
    print()
    print(f"  Wall: {elapsed:.0f}s   "
          f"Tokens: in={backend.total_input_tokens} "
          f"out={backend.total_output_tokens} "
          f"cache_read={backend.total_cache_read_tokens}")
    print(f"  Saved -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True,
                    help="Path to eval_bitemporal.py output JSON.")
    ap.add_argument("--judge-model", default="claude-sonnet-4-6",
                    dest="judge_model")
    ap.add_argument("--out", default=None,
                    help="Output JSON path "
                         "(default: results/bitemporal_scored_<ts>.json)")
    main(ap.parse_args())
