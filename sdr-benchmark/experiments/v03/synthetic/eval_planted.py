"""
Validate planted contradictions against the already-ingested
synthetic graph.

Reads ``ground_truth.jsonl`` (12 planted contradictions) and, for
each entry, synthesizes a "demo statement" stating the *stale*
``demo_value``, ingests it as a new Episode against the live graph,
and checks whether the ingestor's claim-level supersession path
fired a SUPERSEDES edge from the new claim back to a prior live
claim about the same topic.

Run AFTER ``ingest_synthetic.py`` has built the graph.

Per-entry verdict:
  * detected_supersedes: any new SUPERSEDES edge written from the
    demo episode's claims back to a prior claim
  * matched_topic:       the prior claim's subject canonical, used
    to manually inspect drift quality
  * prior_object_text:   the *current* live value the graph thinks
    the topic now holds
  * expected_actual:     the GT's actual_current_value (for compare)

Outputs ``planted_eval.json`` + console table.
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
from experiments.v03.structured_judge import StructuredJudge      # noqa
from experiments.v03.schema import connect                        # noqa


GEN = Path(__file__).parent / "generated"


def _load_decision_topics() -> dict:
    """Map decision_id → human topic phrase from project_photon.yaml.
    Falls back to the decision_id de-snake-cased."""
    import yaml
    spec_path = Path(__file__).parent / "project_photon.yaml"
    if not spec_path.exists():
        return {}
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    return {d["id"]: d.get("topic") or d["id"]
            for d in spec.get("decisions", [])}


_TOPIC_MAP = _load_decision_topics()


def synthesize_demo_text(gt: dict) -> str:
    """Compose a topical demo statement that asserts the stale
    ``demo_value`` for the relevant topic. The topic must be the
    grammatical SUBJECT — not the speaker — so claim-level
    supersession compares against corpus claims about the same
    topic. Earlier draft prefixed with '<speaker> said …' which
    pulled the speaker into subject position and produced spurious
    speaker↔speaker SUPERSEDES collisions."""
    topic = _TOPIC_MAP.get(gt["decision_id"]) or \
        gt["decision_id"].replace("_", " ")
    demo = gt["demo_value"]
    return f"{topic} is currently {demo}."


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-judge", action="store_true",
                    help="Skip episode-level judge (claim-level "
                         "supersession only).")
    ap.add_argument("--out", default=str(GEN / "planted_eval.json"))
    args = ap.parse_args()

    gt_path = GEN / "ground_truth.jsonl"
    if not gt_path.exists():
        print(f"missing {gt_path}", file=sys.stderr)
        sys.exit(1)

    with gt_path.open(encoding="utf-8") as f:
        gt = [json.loads(l) for l in f if l.strip()]

    drv = connect()
    # Wipe any demo episodes from a prior eval run so we ingest from
    # a clean baseline. Claim and Entity nodes orphaned by this stay,
    # but they aren't referenced elsewhere.
    with drv.session() as s:
        s.run("""
            MATCH (e:Episode {source:"demo_eval"})
            OPTIONAL MATCH (e)-[:OBSERVED]->(c:Claim)
            DETACH DELETE e, c
        """)
    embedder = Embedder()
    extractor = ClaimExtractor(model="llama3.1:8b")
    judge = StructuralPlusOllama()
    episode_judge = None if args.no_judge else StructuredJudge(
        model="llama3.1:8b")

    ingestor = Ingestor(
        drv, embedder=embedder, extractor=extractor,
        conflict_judge=judge, episode_judge=episode_judge,
    )

    # SUPERSEDES count baseline.
    with drv.session() as s:
        baseline = s.run(
            "MATCH ()-[r:SUPERSEDES]->() RETURN count(r) AS n"
        ).single()["n"]

    rows: list[dict] = []
    print(f"Validating {len(gt)} planted contradictions "
          f"(baseline SUPERSEDES = {baseline})\n")

    for i, g in enumerate(gt, 1):
        text = synthesize_demo_text(g)
        # Tag the source so we can filter the new episode + claims later.
        observed_at = int(time.time() * 1000)
        episode_id = f"demo_{g['id']}"
        ingestor.ingest_episode(
            text=text,
            source="demo_eval",
            metadata={"speaker": g.get("speaker_in_demo")},
            observed_at=observed_at,
            episode_id=episode_id,
            source_id=g["id"],
        )

        # Inspect: did any of this episode's new claims supersede a prior?
        with drv.session() as s:
            r = s.run(
                """
                MATCH (ep:Episode {episode_id:$eid})-[:OBSERVED]->(new:Claim)
                OPTIONAL MATCH (new)-[:SUPERSEDES]->(old:Claim)
                OPTIONAL MATCH (old)-[:ABOUT {role:"subject"}]->(esub:Entity)
                OPTIONAL MATCH (old)-[:HAS_PREDICATE]->(p:Predicate)
                RETURN
                  count(DISTINCT new) AS new_claims,
                  count(DISTINCT old) AS superseded_count,
                  collect(DISTINCT {
                    new_obj: new.object_text,
                    old_subj: esub.canonical,
                    old_pred: p.canonical,
                    old_obj:  old.object_text
                  }) AS hits
                """, eid=episode_id).single()
        new_claims = r["new_claims"]
        superseded_count = r["superseded_count"]
        hits = [h for h in (r["hits"] or [])
                if h.get("old_obj") is not None]

        verdict = "DETECTED" if superseded_count > 0 else "miss"
        print(f"[{i:2d}/{len(gt)}] {verdict:8s} {g['id']:<28s} "
              f"new_claims={new_claims} superseded={superseded_count}")
        if hits:
            top = hits[0]
            print(f"           topic:  {top.get('old_subj')}")
            print(f"           pred:   {top.get('old_pred')}")
            print(f"           prior:  {top.get('old_obj')}")
            print(f"           demo:   {top.get('new_obj')}")
            print(f"           gt-val: {g['actual_current_value']}")

        rows.append({
            "id": g["id"],
            "decision_id": g["decision_id"],
            "demo_value": g["demo_value"],
            "actual_current_value": g["actual_current_value"],
            "expected_alert": g.get("expected_alert", True),
            "detected": superseded_count > 0,
            "new_claims_count": new_claims,
            "superseded_count": superseded_count,
            "hits": hits,
        })

    detected = sum(1 for r in rows if r["detected"])
    expected = sum(1 for r in rows if r["expected_alert"])
    print(f"\nDetected {detected}/{len(rows)} planted contradictions "
          f"(expected_alert=true on {expected}).")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "baseline_supersedes": baseline}, f,
                  indent=2, default=str)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
