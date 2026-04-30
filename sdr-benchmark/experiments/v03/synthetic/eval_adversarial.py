"""
Stress-test eval: adversarial paraphrase + vague-topic variants.

Reads ``ground_truth_paraphrase.jsonl`` (paraphrase / vague /
true-negative cases not substring-equal to corpus values) and
runs each through the same Ingestor + corpus-only filter as
``eval_planted.py``. Goal is to find the next breaking point now
that the easy corpus is at 100/100.

Uses the same demo synthesis machinery — for ``vague_topic=true``
entries, uses a casual phrasing ("Our DB is X") instead of the
formal topic name.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.v03.embed import Embedder                       # noqa
from experiments.v03.extract import ClaimExtractor                # noqa
from experiments.v03.ingest import Ingestor                       # noqa
from experiments.v03.conflict import StructuralPlusOllama         # noqa
from experiments.v03.schema import connect                        # noqa


GEN = Path(__file__).parent / "generated"


_VAGUE_PHRASING = {
    "primary_database":    "Our DB is currently {v}.",
    "deployment_tool":     "We deploy with {v}.",
    "auth_strategy":       "Auth is currently {v}.",
    "cache_ttl":           "We're caching {v}.",
    "p99_latency_slo":     "Our latency target is {v}.",
}


def _load_topic_map() -> dict:
    import yaml
    spec_path = Path(__file__).parent / "project_photon.yaml"
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    return {d["id"]: d.get("topic") or d["id"] for d in spec.get("decisions", [])}


_TOPIC = _load_topic_map()


def synthesize(gt: dict) -> str:
    if gt.get("vague_topic"):
        templ = _VAGUE_PHRASING.get(gt["decision_id"],
                                    "Our {topic} is currently {v}.")
        return templ.format(v=gt["demo_value"],
                            topic=gt["decision_id"].replace("_", " "))
    topic = _TOPIC.get(gt["decision_id"]) or gt["decision_id"].replace("_", " ")
    return f"{topic} is currently {gt['demo_value']}."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args()

    gt_path = GEN / "ground_truth_paraphrase.jsonl"
    with gt_path.open(encoding="utf-8") as f:
        gt = [json.loads(l) for l in f if l.strip()]

    drv = connect()
    with drv.session() as s:
        # Wipe prior adversarial demo episodes so re-runs are clean.
        s.run('''MATCH (e:Episode {source:"adversarial_eval"})
                 OPTIONAL MATCH (e)-[:OBSERVED]->(c:Claim)
                 DETACH DELETE e, c''')
    embedder = Embedder()
    extractor = ClaimExtractor(model="llama3.1:8b")
    judge = StructuralPlusOllama()
    ingestor = Ingestor(
        drv, embedder=embedder, extractor=extractor,
        conflict_judge=judge, episode_judge=None,
    )

    print(f"Running {len(gt)} adversarial cases\n")
    rows = []
    for i, g in enumerate(gt, 1):
        text = synthesize(g)
        observed_at = int(time.time() * 1000)
        eid = f"adv_{g['id']}"
        ingestor.ingest_episode(
            text=text, source="adversarial_eval",
            metadata={}, observed_at=observed_at,
            episode_id=eid, source_id=g["id"],
        )
        with drv.session() as s:
            # Count SUPERSEDES from this adversarial demo into any
            # prior live claim NOT from this same eval. We allow
            # chaining through eval_planted's demo claims because
            # those represent the graph's then-current view; the
            # alternative (filter them out) under-counts since
            # planted demos invalidated corpus claims first.
            r = s.run('''
                MATCH (ep:Episode {episode_id:$eid})-[:OBSERVED]->(new:Claim)
                       -[:SUPERSEDES]->(old:Claim)
                MATCH (oldep:Episode)-[:OBSERVED]->(old)
                WHERE oldep.source <> "adversarial_eval"
                OPTIONAL MATCH (old)-[:ABOUT {role:"subject"}]->(esub:Entity)
                OPTIONAL MATCH (old)-[:HAS_PREDICATE]->(p:Predicate)
                RETURN
                  count(DISTINCT old) AS n,
                  collect(DISTINCT {topic:esub.canonical, pred:p.canonical,
                                    old_obj:old.object_text,
                                    new_obj:new.object_text,
                                    src:oldep.source})[..1] AS sample
            ''', eid=eid).single()
        n = r["n"]; sample = r["sample"]
        verdict = "DETECT" if n > 0 else "miss"
        expected = bool(g.get("expected_alert", True))
        ok = (n > 0) == expected
        flag = "[OK]" if ok else "[MISMATCH]"
        print(f"  {flag:<11} {verdict:6s} {g['id']:<32s} "
              f"text={text!r}")
        if sample:
            h = sample[0]
            print(f"      topic={(h.get('topic') or 'nul')[:40]:<40} "
                  f"pred={h.get('pred')}  old={(h.get('old_obj') or '')[:40]}  "
                  f"new={(h.get('new_obj') or '')[:30]}")
        rows.append({"id": g["id"], "expected": expected, "fired": n > 0,
                     "n": n, "sample": sample, "text": text})

    correct = sum(1 for r in rows if (r["fired"] == r["expected"]))
    print(f"\nCorrect verdicts: {correct}/{len(rows)}")
    out = GEN / "adversarial_eval.json"
    out.write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {out}")
    drv.close()


if __name__ == "__main__":
    main()
