"""
Phase 1 synthetic chat overlay for the Photon corpus.

Generates a JSONL file of multi-speaker chat utterances with PLANTED
ground-truth labels for the 4-way classification:

    polarity ∈ {match, contradict, change, unrelated, noise}
    references_decision_id  (null for unrelated/noise)
    confidence_should_link  ∈ {high, medium, low, none}
    context_dependent       (whether resolving a pronoun requires the
                             previous turn)

The authoritative facts come from project_photon.yaml (Confluence /
Jira / GitHub commits). This file is the *inference corpus* that
the bot processes against those facts.

Design intentionally mixes:
  * accurate references (control / true negatives for the "should fire"
    classifier)
  * stale-memory references with wrong values (true positives for
    contradiction-detection)
  * scope-change proposals (true positives for change-detection)
  * cross-project chatter, banter, and pure noise (true negatives —
    bot should silently ignore)
  * multi-turn pairs where turn-2 only resolves with turn-1 visible
    (regression suite for contextual extraction)

Run:
    sdr-benchmark/Scripts/python.exe \\
        sdr-benchmark/experiments/v03/synthetic/generate_chat_overlay.py
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import yaml


HERE = Path(__file__).parent
SPEC = HERE / "project_photon.yaml"
OUT = HERE / "generated" / "chat_overlay.jsonl"


SPEAKERS = [
    ("alice@lumen", "Alice"),
    ("bob@lumen",   "Bob"),
    ("carol@lumen", "Carol"),
    ("david@lumen", "David"),
]

# Casual phrasing templates, parameterized over the topic / value /
# wrong_value / new_value as appropriate. Multiple templates per
# polarity so the corpus reads as natural conversation.
TEMPLATES_MATCH = [
    "Just confirming, {topic} is set to {value}, right?",
    "Yeah, {topic} is {value} on our side.",
    "We're on {value} for {topic} — checked the spec.",
    "{topic}: {value}. That's still the latest, yes?",
]
TEMPLATES_CONTRADICT = [
    "I thought {topic} was {wrong_value}?",
    "Wasn't {topic} set to {wrong_value}?",
    "Last I remember, {topic} = {wrong_value}.",
    "Pretty sure we agreed on {wrong_value} for {topic}.",
]
TEMPLATES_CHANGE = [
    "Let's change {topic} to {new_value}.",
    "Proposing {topic} -> {new_value}. Thoughts?",
    "Should we bump {topic} to {new_value}?",
    "Actually, I want to revisit {topic} — let's switch to {new_value}.",
]

# Banter / off-topic that the regex prefilter SHOULD catch.
NOISE_LINES = [
    "lol",
    "brb",
    "yo",
    "thx",
    "ok",
    "haha",
]
# Genuinely off-topic but long enough to bypass the regex filter — the
# topic-window cosine + LLM gate is what should suppress these.
UNRELATED_LONG = [
    "Anyone else watch the game last night? Wild ending.",
    "Fixing the espresso machine, brb. Pour-over stand-in.",
    "My cat just walked across the keyboard, sorry for the mess.",
    "Ordered too much pizza for the team lunch, surplus in the kitchen.",
    "Anybody know a good barber near the Mission?",
    "Pretty windy today, our internet's been flaky.",
]
# Cross-project: a fictional sibling project that uses different tech.
# Bot should NOT contradict Photon decisions with these.
CROSS_PROJECT_LINES = [
    "Quick aside on project Voltage — they're using Vault for secrets.",
    "For Voltage, the rollout target was end of Q1, not Q3.",
    "Voltage went with InfluxDB instead. Different team, different call.",
]
# Version-confusion: mentions "Photon 2.0" which doesn't exist in our
# spec. Bot should not link to Photon decisions.
VERSION_CONFUSION = [
    "What about Photon 2.0 — does it use the same auth strategy?",
    "Heard Photon 2.0 is going to skip ArgoCD entirely.",
]


def _wrong_value_for(decision: dict, *, rng: random.Random) -> str:
    """Pick a 'false memory' — either an earlier value from the same
    decision's timeline, or a plausible invented one."""
    timeline = decision["timeline"]
    if len(timeline) >= 2:
        # Earlier value (the most natural false memory: the speaker
        # recalls a prior version they were on PTO during).
        return rng.choice(timeline[:-1])["value"]
    # Single-step decision: invent a plausible-but-wrong value.
    invented = {
        "p99_latency_slo": "p99 < 100ms",
        "auth_strategy": "OAuth 2.0 only",
        "deployment_tool": "kustomize",
        "primary_database": "MongoDB",
        "cache_ttl": "10 seconds",
        "retention_default": "7 days",
        "rollout_target_date": "End of Q1 2026",
        "ingest_protocol": "syslog",
        "rate_limit_policy": "100 events/sec/tenant",
        "dashboard_framework": "Vue + Pinia",
        "alert_delivery": "Slack webhook",
        "feature_flag_system": "LaunchDarkly",
        "monthly_cost_ceiling": "$15,000/month",
    }
    return invented.get(decision["id"], "something else entirely")


def _new_value_for(decision: dict, *, rng: random.Random) -> str:
    """Pick a 'change proposal' — a plausibly different new value not
    currently in the timeline."""
    proposals = {
        "p99_latency_slo": "p99 < 300ms",
        "auth_strategy": "mutual TLS with rotating certs",
        "deployment_tool": "Flux",
        "primary_database": "Cassandra",
        "cache_ttl": "30 minutes for raw metrics",
        "retention_default": "180 days for raw, 730 days for downsampled",
        "rollout_target_date": "End of Q4 2026",
        "ingest_protocol": "Kafka with Avro",
        "rate_limit_policy": "20,000 events/sec/tenant",
        "dashboard_framework": "Svelte + Tanstack Query",
        "alert_delivery": "PagerDuty + on-call rotation in Linear",
        "feature_flag_system": "Hosted Unleash",
        "monthly_cost_ceiling": "$60,000/month",
    }
    return proposals.get(decision["id"], "a new option to be determined")


def _make_record(
    *, msg_id: str, speaker: tuple[str, str], text: str,
    ts_offset_s: int, label: dict,
) -> dict:
    return {
        "msg_id": msg_id,
        "speaker_id": speaker[0],
        "speaker_display": speaker[1],
        "text": text,
        "ts_offset_s": ts_offset_s,
        "label": label,
    }


def generate(spec: dict, *, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    decisions = spec["decisions"]
    out: list[dict] = []
    msg_counter = 0
    ts_counter = 0  # seconds since corpus start

    def emit(speaker, text, label, *, gap_s: int = 30) -> dict:
        nonlocal msg_counter, ts_counter
        msg_counter += 1
        ts_counter += gap_s
        rec = _make_record(
            msg_id=f"chat_{msg_counter:04d}",
            speaker=speaker, text=text,
            ts_offset_s=ts_counter,
            label=label,
        )
        out.append(rec)
        return rec

    # 1) One MATCH per decision (15 baseline TRUE-NEGATIVES for
    #    "should not alert — this is the current state").
    for d in decisions:
        spk = rng.choice(SPEAKERS)
        tmpl = rng.choice(TEMPLATES_MATCH)
        current = d["timeline"][-1]["value"]
        emit(spk, tmpl.format(topic=d["topic"], value=current),
             {"polarity": "match",
              "references_decision_id": d["id"],
              "stated_value": current,
              "ground_truth_value": current,
              "proposed_value": None,
              "confidence_should_link": "high",
              "context_dependent": False,
              "rationale": "explicit topic + correct current value"})

    # 2) One CONTRADICT per decision (TRUE-POSITIVES for
    #    contradiction-detection).
    for d in decisions:
        spk = rng.choice(SPEAKERS)
        tmpl = rng.choice(TEMPLATES_CONTRADICT)
        wrong = _wrong_value_for(d, rng=rng)
        current = d["timeline"][-1]["value"]
        emit(spk, tmpl.format(topic=d["topic"], wrong_value=wrong),
             {"polarity": "contradict",
              "references_decision_id": d["id"],
              "stated_value": wrong,
              "ground_truth_value": current,
              "proposed_value": None,
              "confidence_should_link": "high",
              "context_dependent": False,
              "rationale": f"explicit topic, asserts stale value {wrong!r}"})

    # 3) CHANGE on a sample of decisions (TRUE-POSITIVES for
    #    change-detection).
    sampled = rng.sample(decisions, k=min(8, len(decisions)))
    for d in sampled:
        spk = rng.choice(SPEAKERS)
        tmpl = rng.choice(TEMPLATES_CHANGE)
        proposed = _new_value_for(d, rng=rng)
        current = d["timeline"][-1]["value"]
        emit(spk, tmpl.format(topic=d["topic"], new_value=proposed),
             {"polarity": "change",
              "references_decision_id": d["id"],
              "stated_value": proposed,
              "ground_truth_value": current,
              "proposed_value": proposed,
              "confidence_should_link": "high",
              "context_dependent": False,
              "rationale": "explicit topic, propose-change phrasing"})

    # 4) Five multi-turn pairs: turn-1 asks the topic, turn-2 contradicts
    #    using a pronoun. Tests contextual extraction.
    pair_decisions = rng.sample(decisions, k=5)
    for d in pair_decisions:
        spk_a, spk_b = rng.sample(SPEAKERS, 2)
        wrong = _wrong_value_for(d, rng=rng)
        current = d["timeline"][-1]["value"]
        emit(spk_a, f"What's our latest on {d['topic'].lower()}?",
             {"polarity": "unrelated",
              "references_decision_id": d["id"],
              "stated_value": None,
              "ground_truth_value": current,
              "proposed_value": None,
              "confidence_should_link": "medium",
              "context_dependent": False,
              "rationale": "question about topic — sets up pronoun context"},
             gap_s=20)
        emit(spk_b, f"I think it's {wrong}.",
             {"polarity": "contradict",
              "references_decision_id": d["id"],
              "stated_value": wrong,
              "ground_truth_value": current,
              "proposed_value": None,
              "confidence_should_link": "high",
              "context_dependent": True,
              "rationale": f"'it' resolves to topic from prior turn; "
                           f"asserts wrong value {wrong!r}"},
             gap_s=15)

    # 5) Off-topic banter + noise (TRUE-NEGATIVES for "should not fire").
    for line in UNRELATED_LONG:
        spk = rng.choice(SPEAKERS)
        emit(spk, line,
             {"polarity": "unrelated",
              "references_decision_id": None,
              "stated_value": None,
              "ground_truth_value": None,
              "proposed_value": None,
              "confidence_should_link": "none",
              "context_dependent": False,
              "rationale": "off-topic conversational filler"},
             gap_s=120)
    for line in NOISE_LINES:
        spk = rng.choice(SPEAKERS)
        emit(spk, line,
             {"polarity": "noise",
              "references_decision_id": None,
              "stated_value": None,
              "ground_truth_value": None,
              "proposed_value": None,
              "confidence_should_link": "none",
              "context_dependent": False,
              "rationale": "regex-prefilter target"},
             gap_s=8)

    # 6) Cross-project chatter (TRUE-NEGATIVES — bot should not
    #    contradict Photon facts with these).
    for line in CROSS_PROJECT_LINES:
        spk = rng.choice(SPEAKERS)
        emit(spk, line,
             {"polarity": "unrelated",
              "references_decision_id": None,
              "stated_value": None,
              "ground_truth_value": None,
              "proposed_value": None,
              "confidence_should_link": "none",
              "context_dependent": False,
              "rationale": "different fictional project; should not link"},
             gap_s=60)
    for line in VERSION_CONFUSION:
        spk = rng.choice(SPEAKERS)
        emit(spk, line,
             {"polarity": "unrelated",
              "references_decision_id": None,
              "stated_value": None,
              "ground_truth_value": None,
              "proposed_value": None,
              "confidence_should_link": "none",
              "context_dependent": False,
              "rationale": "Photon 2.0 doesn't exist in spec; ambiguous"},
             gap_s=45)

    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    spec = yaml.safe_load(SPEC.read_text(encoding="utf-8"))
    records = generate(spec, seed=args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Summary
    by_polarity: dict[str, int] = {}
    for r in records:
        p = r["label"]["polarity"]
        by_polarity[p] = by_polarity.get(p, 0) + 1
    n_ctx = sum(1 for r in records if r["label"]["context_dependent"])
    print(f"Wrote {len(records)} chat utterances to {args.out}")
    print(f"  by polarity: {by_polarity}")
    print(f"  context-dependent: {n_ctx}")


if __name__ == "__main__":
    main()
