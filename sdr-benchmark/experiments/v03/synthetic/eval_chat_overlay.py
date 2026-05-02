"""
Phase 1 baseline eval against the chat-overlay corpus.

Runs each utterance from ``chat_overlay.jsonl`` through the v0.3
ingest pipeline against an authoritative-only Photon graph
(Confluence + Jira + GitHub commits, all kind="authoritative") and
scores what the current pipeline can recover vs the planted labels.

Why a "baseline" eval rather than the eventual cross-tier classifier:
the classifier is Phase 2. This script measures what the existing
extractor + entity-resolver + naive comparator can do today, so
Phase 2 has a measurable starting point.

Naive classifier (acts as a stand-in for Phase 2):
  for each chat claim:
    1. resolve subject -> Entity (uses the relaxed-tau fallback we
       already have; matches authoritative-tier entities since they
       were ingested first)
    2. find authoritative claims about the same Entity with the
       same canonical predicate (FIND_PRIOR_CLAIMS but with
       kind='authoritative')
    3. compare chat.object_text to authoritative.object_text:
        - equal (case-insensitive substring either way) -> MATCH
        - different + same polarity                       -> CONTRADICT
        - different + change-phrasing in the chat text    -> CHANGE
        - polarity flip (chat says NOT X)                 -> CONTRADICT
    4. no Entity match / no candidate                     -> UNRELATED

The CHANGE detection is a string heuristic in this baseline (looks
for "let's", "switch", "change", "bump", etc.). Phase 2 will replace
it with a proper LLM-based intent gate.

Run:
    sdr-benchmark/Scripts/python.exe \\
        sdr-benchmark/experiments/v03/synthetic/eval_chat_overlay.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "sdr-benchmark"))

from experiments.v03.embed import Embedder                       # noqa
from experiments.v03.extract import ClaimExtractor                # noqa
from experiments.v03.conflict import StructuralPlusOllama         # noqa
from experiments.v03.ingest import (                              # noqa
    Ingestor, FIND_PRIOR_CLAIMS, FIND_PRIOR_CLAIMS_RELAXED,
)
from experiments.v03.schema import (                              # noqa
    connect, drop_all, init_schema,
)
from experiments.v03.synthetic.ingest_synthetic import (          # noqa
    confluence_to_episode, github_commit_to_episode, jira_event_to_episode,
)


GEN = Path(__file__).parent / "generated"
LABELS = ("match", "contradict", "change", "unrelated", "noise")

CHANGE_HINT = re.compile(
    r"\b(let'?s\s+(switch|change|move|bump|revisit)|"
    r"propos(?:ing|e)|"
    r"actually,?\s+(can|let|let'?s|i(?:'d| would)\s+like)|"
    r"should\s+we\s+(switch|change|move|bump))\b",
    re.IGNORECASE,
)


# ────────────────────────────────────────────────────────────────────
#  Naive baseline classifier (placeholder for Phase 2)
# ────────────────────────────────────────────────────────────────────

def _values_compat(a: str, b: str) -> bool:
    """Loose value-equivalence check."""
    a, b = (a or "").strip().lower(), (b or "").strip().lower()
    if not a or not b:
        return False
    return a == b or a in b or b in a


def naive_classify(
    *, chat_subj_id: str | None, chat_pred_id: str | None,
    chat_obj_text: str, chat_polarity: str,
    full_text: str, drv,
) -> tuple[str, dict]:
    """Returns (predicted_polarity, evidence)."""
    if chat_subj_id is None or chat_pred_id is None:
        return "unrelated", {"reason": "no extracted claim"}
    with drv.session() as s:
        rows = s.run(
            FIND_PRIOR_CLAIMS,
            subject_entity_id=chat_subj_id,
            predicate_id=chat_pred_id,
            exclude_claim_id="",
            k=5,
            kind="authoritative",
            conversation_id=None,
        ).data()
    if not rows:
        # Try relaxed-tau (short subjects).
        with drv.session() as s:
            try:
                # We don't have the subject_emb here; skip relaxed for
                # baseline. Phase 2's classifier will do this properly.
                rows = []
            except Exception:
                rows = []
    if not rows:
        return "unrelated", {"reason": "no authoritative claim about same subject+predicate"}

    # Use the most-recent authoritative claim as the comparator.
    auth = max(rows, key=lambda r: r.get("observed_at") or 0)
    auth_obj = auth.get("object_text") or ""
    auth_pol = auth.get("polarity") or "positive"
    if chat_polarity != auth_pol:
        return "contradict", {"reason": "polarity flip",
                              "auth_obj": auth_obj}
    if _values_compat(chat_obj_text, auth_obj):
        return "match", {"reason": "values compatible",
                         "auth_obj": auth_obj}
    if CHANGE_HINT.search(full_text or ""):
        return "change", {"reason": "change-phrasing on different value",
                          "auth_obj": auth_obj, "chat_obj": chat_obj_text}
    return "contradict", {"reason": "different value, no change-phrasing",
                          "auth_obj": auth_obj, "chat_obj": chat_obj_text}


# ────────────────────────────────────────────────────────────────────
#  Main
# ────────────────────────────────────────────────────────────────────

def _load_jsonl(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true",
                    help="Drop graph + reingest authoritative corpus.")
    ap.add_argument("--out", type=Path,
                    default=GEN / "chat_overlay_eval.json")
    args = ap.parse_args()

    drv = connect()
    if args.reset:
        print("[reset] dropping all data + reinitializing schema")
        drop_all(drv)
    init_schema(drv)

    embedder = Embedder()
    extractor = ClaimExtractor(model="llama3.1:8b")
    judge = StructuralPlusOllama(model="llama3.1:8b")
    ingestor = Ingestor(
        drv, embedder=embedder, extractor=extractor,
        conflict_judge=judge, episode_judge=None,
    )

    if args.reset:
        # Ingest authoritative sources only: Confluence, GitHub commits,
        # Jira tickets. Skip Teams meetings/chats — we don't want
        # synthetic chat polluting the authoritative tier.
        confs = _load_jsonl(GEN / "confluence_pages.jsonl")
        commits = _load_jsonl(GEN / "github_commits.jsonl")
        jiras = _load_jsonl(GEN / "jira_tickets.jsonl")
        events: list[tuple[int, str, dict]] = []
        for c in confs:
            events.append((c.get("edited_at_ms", 0), "page", c))
        for cm in commits:
            events.append((cm.get("committed_at_ms", 0), "commit", cm))
        for j in jiras:
            events.append((j.get("occurred_at_ms", 0), "jira", j))
        events.sort(key=lambda e: e[0])
        print(f"[ingest] {len(events)} authoritative episodes "
              f"({len(confs)} confluence + {len(commits)} commits + "
              f"{len(jiras)} jira)")
        t0 = time.time()
        for i, (ts, kind_, payload) in enumerate(events, 1):
            if kind_ == "page":
                ep_args = confluence_to_episode(payload)
            elif kind_ == "commit":
                ep_args = github_commit_to_episode(payload)
            else:
                ep_args = jira_event_to_episode(payload)
            ep_args["kind"] = "authoritative"
            ingestor.ingest_episode(**ep_args)
            if i % 25 == 0:
                print(f"  [{i}/{len(events)}] "
                      f"({time.time()-t0:.0f}s elapsed)")
        print(f"[ingest] authoritative done in {time.time()-t0:.0f}s")

    # Load chat overlay + run each utterance.
    overlay = _load_jsonl(GEN / "chat_overlay.jsonl")
    print(f"\n[chat] loaded {len(overlay)} utterances\n")

    base_ts = int(time.time() * 1000)
    conv_id = f"chat_overlay_eval_{base_ts}"
    rows: list[dict] = []
    # Conversation context buffer so multi-turn pairs (utterances
    # like "I think it's X" that need the prior turn for pronoun
    # resolution) get evaluated under the same conditions as the
    # live bot.
    from collections import deque
    ctx: deque[str] = deque(maxlen=6)
    for u in overlay:
        eid = f"chat_overlay_{u['msg_id']}"
        observed_at = base_ts + u["ts_offset_s"] * 1000
        # Wipe any prior copy so re-runs are idempotent.
        with drv.session() as s:
            s.run("""MATCH (e:Episode {episode_id:$eid})
                     OPTIONAL MATCH (e)-[:OBSERVED]->(c:Claim)
                     DETACH DELETE e, c""", eid=eid)
        # Ingest as chat with conversation context for pronoun resolution.
        prior_context = list(ctx)
        ingestor.ingest_episode(
            text=u["text"], source="chat_overlay",
            metadata={"speaker": u["speaker_id"],
                      "speaker_display": u["speaker_display"]},
            observed_at=observed_at,
            episode_id=eid, source_id=u["msg_id"],
            kind="chat", conversation_id=conv_id,
            conversation_context=prior_context,
        )
        ctx.append(u["text"])
        # Pull the chat claim(s) and run the naive classifier.
        with drv.session() as s:
            cs = s.run("""
                MATCH (e:Episode {episode_id:$eid})-[:OBSERVED]->(c:Claim)
                OPTIONAL MATCH (c)-[:ABOUT {role:"subject"}]->(esub:Entity)
                OPTIONAL MATCH (c)-[:HAS_PREDICATE]->(p:Predicate)
                RETURN c.subject_text AS s, c.predicate_text AS pt,
                       c.object_text AS o, c.polarity AS pol,
                       esub.entity_id AS sid, esub.canonical AS subj,
                       p.predicate_id AS pid, p.canonical AS pred
            """, eid=eid).data()
        if not cs:
            predicted = "unrelated"
            evidence = {"reason": "no claim extracted"}
        else:
            # Use the first claim (most utterances produce one).
            c0 = cs[0]
            predicted, evidence = naive_classify(
                chat_subj_id=c0.get("sid"),
                chat_pred_id=c0.get("pid"),
                chat_obj_text=c0.get("o") or "",
                chat_polarity=c0.get("pol") or "positive",
                full_text=u["text"], drv=drv,
            )
            evidence["chat_subj"] = c0.get("subj")
            evidence["chat_pred"] = c0.get("pred")
            evidence["chat_obj"] = c0.get("o")
        rows.append({
            "msg_id": u["msg_id"],
            "text": u["text"],
            "planted": u["label"]["polarity"],
            "decision_id": u["label"]["references_decision_id"],
            "predicted": predicted,
            "n_claims": len(cs),
            "evidence": evidence,
        })

    # Confusion matrix.
    print("\n=== Confusion matrix (rows=planted, cols=predicted) ===\n")
    matrix = {p: Counter() for p in LABELS}
    for r in rows:
        matrix[r["planted"]][r["predicted"]] += 1
    header = "  ".join(f"{c:>10s}" for c in ("",) + LABELS)
    print(header)
    for p in LABELS:
        row = matrix[p]
        cells = "  ".join(f"{row.get(c,0):>10d}" for c in LABELS)
        total = sum(row.values())
        print(f"{p:>10s}  {cells}  total={total}")

    # Per-polarity scores.
    print("\n=== Per-class accuracy ===")
    for p in LABELS:
        n_total = sum(1 for r in rows if r["planted"] == p)
        n_correct = sum(1 for r in rows
                        if r["planted"] == p and r["predicted"] == p)
        if n_total == 0:
            continue
        print(f"  {p:<12s} {n_correct}/{n_total} = "
              f"{n_correct/n_total*100:5.1f}%")

    # The headline number for this product is "did the bot catch real
    # contradictions" — recall on the contradict class — and "did the
    # bot stay silent on noise/unrelated" — precision of contradict
    # alerts.
    n_contradict = sum(1 for r in rows if r["planted"] == "contradict")
    tp = sum(1 for r in rows
             if r["planted"] == "contradict" and r["predicted"] == "contradict")
    fp = sum(1 for r in rows
             if r["planted"] != "contradict" and r["predicted"] == "contradict")
    print()
    print(f"contradict recall:    {tp}/{n_contradict} = "
          f"{tp/n_contradict*100:.1f}%" if n_contradict else "n/a")
    print(f"contradict precision: {tp}/{tp+fp} = "
          f"{tp/(tp+fp)*100:.1f}%" if (tp+fp) else "n/a")

    # Failure mode breakdown for contradicts.
    print("\n=== Contradict misses (planted=contradict, predicted!=contradict) ===")
    misses = [r for r in rows
              if r["planted"] == "contradict" and r["predicted"] != "contradict"]
    for r in misses:
        print(f"  [{r['predicted']:<10s}] msg_id={r['msg_id']}  "
              f"decision={r['decision_id']}")
        print(f"    text:   {r['text'][:120]!r}")
        print(f"    why:    {r['evidence'].get('reason')}")
        if r["evidence"].get("chat_subj"):
            print(f"    chat extracted subj={r['evidence']['chat_subj']!r}  "
                  f"pred={r['evidence']['chat_pred']!r}")

    # Save full results.
    args.out.write_text(
        json.dumps({"rows": rows,
                    "n_total": len(rows)}, indent=2),
        encoding="utf-8",
    )
    print(f"\nWrote {args.out}")
    drv.close()


if __name__ == "__main__":
    main()
