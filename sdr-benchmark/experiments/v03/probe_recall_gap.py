"""
Diagnose the V1-eval recall gap.

For each (orig, rev) commit pair in the latest V1 eval, compute the
nomic-embed-text cosine between the two stored Episode.text values.
Bucket by failure_mode and report the distribution — answers whether
the 35 recall failures are "subthreshold by a little" (lower
gate_min_score fixes it), "subthreshold by a lot" (need a different
embedder), or "topk too small" (orig was just outside top-K).

Run:
    DRIFTGRAPH_DB_URL=postgresql://driftgraph:<pw>@<linux-host>:5433/driftgraph \\
        OLLAMA_URL=http://localhost:11435 \\
        python -m experiments.v03.probe_recall_gap \\
            --eval sdr-benchmark/experiments/v03/results/kernel_v1_<ts>.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SDR_BENCH = HERE.parents[1]
sys.path.insert(0, str(SDR_BENCH))

import requests  # noqa: E402

from experiments.v03.schema import connect  # noqa: E402


OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = "nomic-embed-text:latest"


def _embed(text: str) -> tuple[float, ...]:
    r = requests.post(
        f"{OLLAMA_URL.rstrip('/')}/api/embed",
        json={"model": EMBED_MODEL, "input": text or " ",
              "keep_alive": "60m"},
        timeout=180.0,
    )
    r.raise_for_status()
    emb = (r.json().get("embeddings") or [[]])[0]
    if not emb:
        raise RuntimeError(f"empty embedding for {text[:80]!r}")
    return tuple(emb)


def cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    num = sum(x * y for x, y in zip(a, b))
    da = math.sqrt(sum(x * x for x in a))
    db = math.sqrt(sum(y * y for y in b))
    return num / (da * db) if da and db else 0.0


def quantiles(xs: list[float], qs) -> list[float]:
    xs = sorted(xs)
    out = []
    for q in qs:
        if not xs:
            out.append(float("nan"))
            continue
        idx = q * (len(xs) - 1)
        lo = int(idx)
        hi = min(lo + 1, len(xs) - 1)
        out.append(xs[lo] * (1 - (idx - lo)) + xs[hi] * (idx - lo))
    return out


def summarize(name: str, values: list[float]) -> None:
    if not values:
        print(f"  {name}: n=0")
        return
    q = quantiles(values, [0.05, 0.25, 0.5, 0.75, 0.95])
    mean = sum(values) / len(values)
    print(f"  {name}: n={len(values)} mean={mean:.3f} "
          f"p5={q[0]:.3f} p25={q[1]:.3f} p50={q[2]:.3f} "
          f"p75={q[3]:.3f} p95={q[4]:.3f} "
          f"min={min(values):.3f} max={max(values):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True,
                    help="Path to a V1 eval result JSON.")
    ap.add_argument("--project", default="kernel_v1_eval",
                    help="AGE graph / Postgres schema name.")
    args = ap.parse_args()

    eval_path = Path(args.eval)
    if not eval_path.exists():
        sys.exit(f"eval missing: {eval_path}")
    d = json.loads(eval_path.read_text(encoding="utf-8"))
    detections = d["detections"]
    by_mode: dict[str, list[dict]] = {}
    for det in detections:
        by_mode.setdefault(det.get("failure_mode", "?"), []).append(det)
    print("failure modes:",
          {k: len(v) for k, v in by_mode.items()})

    drv = connect()
    # Map episode_id -> text from the live AGE substrate.
    print("Fetching episode texts...", flush=True)
    episode_ids: set[str] = set()
    for det in detections:
        episode_ids.add(det["orig_episode_id"])
        episode_ids.add(det["rev_episode_id"])
    text_by_id: dict[str, str] = {}
    with drv.session(graph=args.project) as sess:
        # Batch in chunks of 200 to keep cypher manageable.
        eps_list = sorted(episode_ids)
        for i in range(0, len(eps_list), 200):
            chunk = eps_list[i:i + 200]
            rows = sess.run(
                "MATCH (e:Episode) WHERE e.episode_id IN $ids "
                "RETURN e.episode_id AS episode_id, e.text AS text",
                ids=chunk,
            ).data()
            for r in rows:
                text_by_id[r["episode_id"]] = r["text"] or ""
    print(f"  fetched {len(text_by_id)}/{len(episode_ids)} episode texts")

    # Embed each unique episode text once.
    print("Embedding episode bodies under nomic-embed-text...", flush=True)
    emb_by_id: dict[str, tuple[float, ...]] = {}
    for i, eid in enumerate(sorted(text_by_id.keys()), 1):
        emb_by_id[eid] = _embed(text_by_id[eid])
        if i % 25 == 0:
            print(f"  {i}/{len(text_by_id)}", flush=True)
    print(f"  done ({len(emb_by_id)} embeddings)")

    # Per-pair cosine, grouped by failure_mode.
    per_mode: dict[str, list[float]] = {}
    pair_records: list[dict] = []
    for det in detections:
        oeid = det["orig_episode_id"]
        reid = det["rev_episode_id"]
        if oeid not in emb_by_id or reid not in emb_by_id:
            continue
        c = cosine(emb_by_id[oeid], emb_by_id[reid])
        mode = det.get("failure_mode", "?")
        per_mode.setdefault(mode, []).append(c)
        pair_records.append({
            "pair_idx": det.get("pair_idx"),
            "mode": mode,
            "orig_sha": det.get("orig_sha"),
            "rev_sha": det.get("rev_sha"),
            "orig_in_rev_candidates": det.get("orig_in_rev_candidates"),
            "logged_orig_cosine": det.get("orig_cosine_in_rev_cands"),
            "true_pair_cosine": c,
        })

    print("\n=== Cosine distribution of (orig, rev) pairs, by failure mode ===")
    for mode in sorted(per_mode.keys()):
        summarize(f"{mode:<10}", per_mode[mode])

    # Threshold sweep: at each gate_min_score, how many recall failures
    # would be retrieved IF topk were unbounded?
    print("\n=== If gate_min_score were lowered (assuming unbounded topk): ===")
    recall_cosines = per_mode.get("recall", [])
    if recall_cosines:
        for tau in [0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45]:
            admitted = sum(1 for c in recall_cosines if c >= tau)
            pct = 100.0 * admitted / len(recall_cosines)
            print(f"  tau={tau:.2f}: {admitted}/{len(recall_cosines)} "
                  f"recall failures rescued ({pct:.0f}%)")

    # Sanity: cross-check against the "ok" pairs — what cosines did
    # they have? (The current gate at min_score=0.8 admitted them, so
    # their cosines should all be >= 0.8 — unless the gate's vec_query
    # used some slightly different normalization.)
    print("\n=== Sanity: cosines for the 45 'ok' pairs ===")
    ok_cosines = per_mode.get("ok", [])
    if ok_cosines:
        below_08 = sum(1 for c in ok_cosines if c < 0.80)
        print(f"  'ok' pairs with cosine < 0.80: {below_08}/{len(ok_cosines)}")

    # Per-pair detail for the recall failures (sorted by cosine,
    # interesting to eyeball).
    print("\n=== Per-recall-pair detail (sorted by true pair cosine asc) ===")
    recall_records = [p for p in pair_records if p["mode"] == "recall"]
    recall_records.sort(key=lambda p: p["true_pair_cosine"])
    for p in recall_records:
        print(f"  pair_idx={p['pair_idx']:<3} cosine={p['true_pair_cosine']:.3f} "
              f"orig_sha={p['orig_sha'][:8]} rev_sha={p['rev_sha'][:8]}")

    drv.close()


if __name__ == "__main__":
    main()
