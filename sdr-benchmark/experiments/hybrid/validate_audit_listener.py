#!/usr/bin/env python3
"""
At-scale validation of the Mem0 audit listener (SDR + NLI trigger).

Streams one LoCoMo conversation through the listener and reports:
  - Mem0 event distribution (ADD/UPDATE/DELETE/NOOP)
  - NLI checks performed and contradictions detected
  - SDR-triggered supersession events with text + contradiction prob
  - Lineage chain length distribution at end of run

The headline question this answers: in real LLM-style dialogue, how
much history would the audit-ledger pattern capture that Mem0 alone
loses through silent ADDs?

Usage:
    export OPENAI_API_KEY=sk-...
    python validate_audit_listener.py
    python validate_audit_listener.py --convo-idx 1 --max-turns 80
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SDR_BENCH = HERE.parent.parent
sys.path.insert(0, str(SDR_BENCH))
sys.path.insert(0, str(HERE))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from mem0_audit_listener import build_default_stack       # noqa: E402

LOCOMO_URL = ("https://raw.githubusercontent.com/snap-research/locomo/"
              "main/data/locomo10.json")
LOCOMO_PATH = (SDR_BENCH / "experiments" / "locomo" / "locomo10.json")


def download_locomo() -> Path:
    if LOCOMO_PATH.exists():
        return LOCOMO_PATH
    LOCOMO_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading LoCoMo -> {LOCOMO_PATH}", flush=True)
    urllib.request.urlretrieve(LOCOMO_URL, LOCOMO_PATH)
    return LOCOMO_PATH


def flatten_episodes(conversation: dict) -> list[dict]:
    eps = []
    for k, v in conversation.items():
        if not k.startswith("session_"):
            continue
        if k.endswith("_date_time"):
            continue
        if not isinstance(v, list):
            continue
        try:
            sn = int(k[len("session_"):])
        except ValueError:
            continue
        for turn in v:
            text = turn.get("text")
            dia_id = turn.get("dia_id")
            speaker = turn.get("speaker", "")
            if not text or not dia_id:
                continue
            eps.append({"dia_id": dia_id, "speaker": speaker,
                        "text": text, "session_num": sn})
    eps.sort(key=lambda e: (e["session_num"], e["dia_id"]))
    return eps


def main(args):
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY not set")

    path = download_locomo()
    data = json.loads(path.read_text(encoding="utf-8"))
    sample = data[args.convo_idx]
    sample_id = sample.get("sample_id", f"convo{args.convo_idx}")
    eps = flatten_episodes(sample["conversation"])
    if args.max_turns:
        eps = eps[:args.max_turns]
    print(f"Using {len(eps)} turns from {sample_id}", flush=True)

    print("Building listener...", flush=True)
    listener = build_default_stack(
        user_id=f"validate_{sample_id}",
        store_text=True,
        use_nli=True,
        judge_kind=args.judge,
        ollama_model=args.ollama_model,
    )

    supersession_events = []
    t0 = time.time()
    for i, ep in enumerate(eps):
        text = f"{ep['speaker']}: {ep['text']}"
        result = listener.add(
            [{"role": "user", "content": text}],
            metadata={"dia_id": ep["dia_id"],
                      "speaker": ep["speaker"],
                      "session_num": ep["session_num"]},
        )
        for entry in result.get("ledger", []):
            if entry.get("event") == "ADD+SDR_SUPERSEDES":
                anc_node_id = entry.get("supersedes_node_id")
                anc_text = None
                if anc_node_id is not None:
                    anc_node = listener.graph.nodes.get(anc_node_id)
                    if anc_node is not None:
                        anc_text = getattr(anc_node, "text", None)
                supersession_events.append({
                    "turn": i, "dia_id": ep["dia_id"],
                    "new_text": entry.get("text"),
                    "ancestor_text": anc_text,
                    "contradiction_p": entry.get("nli_contradiction"),
                })
        if (i + 1) % 10 == 0:
            elapsed = time.time() - t0
            print(f"  [{i+1}/{len(eps)}] supersedes={listener.stats['n_supersedes_edges']}  "
                  f"nli_checks={listener.stats['n_nli_checks']}  "
                  f"contradictions={listener.stats['n_nli_contradictions']}  "
                  f"elapsed={elapsed:.0f}s", flush=True)

    elapsed = time.time() - t0
    chain_lens = [
        len(listener.graph.lineage(n))
        for n in listener.graph.nodes
    ]
    chain_dist = Counter(chain_lens)

    print("\n" + "=" * 70)
    print(f"AUDIT-LEDGER VALIDATION  —  {sample_id} ({len(eps)} turns)")
    print("=" * 70)
    print(f"  Wall time:               {elapsed:.0f} s")
    print(f"  Mem0 events:")
    print(f"    ADD:                   {listener.stats['n_add_events']}")
    print(f"    UPDATE (Mem0-emitted): {listener.stats['n_update_events']}")
    print(f"    DELETE (Mem0-emitted): {listener.stats['n_delete_events']}")
    print(f"    NOOP:                  {listener.stats['n_noop_events']}")
    print(f"  NLI:")
    print(f"    Checks performed:      {listener.stats['n_nli_checks']}")
    print(f"    Contradictions:        {listener.stats['n_nli_contradictions']}")
    print(f"  Graph topology:")
    print(f"    Total nodes:           {listener.graph.num_nodes}")
    print(f"    Supersedes edges:      {listener.stats['n_supersedes_edges']}")
    print(f"    Chain length dist:     {dict(sorted(chain_dist.items()))}")
    print("=" * 70)

    if supersession_events:
        print(f"\nFirst {min(5, len(supersession_events))} NLI-triggered "
              "supersessions (illustrative):")
        for sup in supersession_events[:5]:
            new_t = (sup['new_text'] or '')[:90]
            anc_t = (sup['ancestor_text'] or '')[:90]
            print(f"  turn {sup['turn']} (p={sup['contradiction_p']:.3f})")
            print(f"    new      : {new_t}")
            print(f"    supersedes: {anc_t}")

    out = HERE / f"audit_validation_{sample_id}.json"
    out.write_text(json.dumps({
        "sample_id": sample_id,
        "n_turns": len(eps),
        "wall_seconds": elapsed,
        "stats": listener.stats,
        "chain_length_distribution": dict(chain_dist),
        "supersession_events": supersession_events,
    }, indent=2), encoding="utf-8")
    print(f"\nFull results -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--convo-idx", type=int, default=0, dest="convo_idx",
                    help="Which LoCoMo conversation to use (0..9).")
    ap.add_argument("--max-turns", type=int, default=50, dest="max_turns",
                    help="Cap turn count (LoCoMo conversations are long).")
    ap.add_argument("--judge", default="nli", choices=["nli", "ollama"],
                    help="Verifier for the SDR-similarity gate.")
    ap.add_argument("--ollama-model", default="llama3.1:8b",
                    dest="ollama_model")
    main(ap.parse_args())
