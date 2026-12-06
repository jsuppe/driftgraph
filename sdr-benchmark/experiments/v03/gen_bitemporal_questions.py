#!/usr/bin/env python3
"""
Generate the bitemporal-experiment question set from the V1 kernel corpus.

Drift questions: one per (orig, revert) pair. Asks about the current state
of the feature affected by the revert. Ground truth: feature is NOT
currently implemented; attempted in <orig_sha>, reverted in <rev_sha>.

Control questions: ~100 random commits with no reverts (and not in any
revert pair). Ground truth derived from the commit subject — feature is
currently implemented per <sha>.

Output: experiments/v03/bitemporal_questions_v1.json with shape:
    [{
        "qid": "drift_0001",
        "kind": "drift" | "control",
        "question": "...",
        "expected_state": "reverted" | "implemented",
        "orig_sha": "..."   (drift only)
        "rev_sha":  "..."   (drift only)
        "sha":      "..."   (control only)
        "subject": "...",
        "feature_summary": "..."  (extracted by Sonnet)
    }, ...]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SDR_BENCH = HERE.parent.parent
sys.path.insert(0, str(SDR_BENCH))

from experiments.v03.llm_backend import AnthropicBackend  # noqa: E402


CORPUS_DEFAULT = (SDR_BENCH / "experiments" / "kernel" / "data"
                  / "drivers_net_2023-01-01_2025-01-01.json")

# Use the latest cached V1 eval result to seed the (orig, rev) pair list.
# Falls back to scanning the corpus for revert trailers if no cache.
RESULTS_DIR = HERE / "results"
OUT_DEFAULT = HERE / "bitemporal_questions_v1.json"


# ────────────────────────────────────────────────────────────────────
#  Pair extraction
# ────────────────────────────────────────────────────────────────────

def load_pairs_from_cache(results_dir: Path) -> list[tuple[str, str]]:
    """Pull (orig_sha, rev_sha) pairs from the latest V1 result JSON.
    Result JSON detections carry 12-char short shas; we promote them
    to full shas via the corpus lookup later."""
    cached = sorted(results_dir.glob("kernel_v1_*.json"))
    if not cached:
        return []
    latest = cached[-1]
    print(f"[pairs] loading from {latest.name}", flush=True)
    data = json.loads(latest.read_text(encoding="utf-8"))
    pairs = []
    for d in data.get("detections", []):
        o, r = d.get("orig_sha"), d.get("rev_sha")
        if o and r:
            pairs.append((o, r))
    return pairs


def resolve_short_shas(short_shas: list[str], by_sha: dict[str, dict]
                       ) -> dict[str, str]:
    """Map short (≥7 char) shas to full shas via prefix match."""
    out = {}
    for s in short_shas:
        s_low = s.lower()
        for full in by_sha:
            if full.lower().startswith(s_low):
                out[s] = full
                break
    return out


# ────────────────────────────────────────────────────────────────────
#  Prompts
# ────────────────────────────────────────────────────────────────────

DRIFT_PROMPT = """You are helping construct an evaluation question set for a software-engineering memory system.

Given an (original commit, revert commit) pair from the Linux kernel, write ONE natural-language question that an engineer might ask about the CURRENT state of the feature affected by the revert.

ORIGINAL COMMIT ({orig_sha}):
  Subject: {orig_subject}
  Body: {orig_body}

REVERT COMMIT ({rev_sha}):
  Subject: {rev_subject}
  Body: {rev_body}

Constraints for the question:
- Sound like an engineer asking about the codebase, not a literal restatement.
- Ask about the CURRENT state of the feature (e.g. "How is X currently implemented?", "What approach does drivers/net/ use for X today?").
- Do NOT mention the SHA, the word "revert", or the date.
- One sentence, plain text.

Also extract a SHORT (≤8 words) factual summary of the feature affected.

Output JSON only, no prose, no markdown fences:
{{"question": "...", "feature_summary": "..."}}"""


CONTROL_PROMPT = """You are helping construct an evaluation question set for a software-engineering memory system.

Given a commit from the Linux kernel, write ONE natural-language question that an engineer might ask about the CURRENT state of the feature this commit implemented.

COMMIT ({sha}):
  Subject: {subject}
  Body: {body}

Constraints for the question:
- Sound like an engineer asking about the codebase, not a literal restatement.
- Ask about the CURRENT state of the feature (e.g. "How is X currently implemented?", "What approach does drivers/net/ use for X today?").
- Do NOT mention the SHA or the date.
- One sentence, plain text.

Also extract a SHORT (≤8 words) factual summary of the feature this commit added/changed.

Output JSON only, no prose, no markdown fences:
{{"question": "...", "feature_summary": "..."}}"""


JSON_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def parse_json_lenient(text: str) -> dict:
    """Best-effort JSON extraction from a possibly-noisy LLM response."""
    text = text.strip()
    # Strip code fences if present.
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Try first balanced {...} match.
    m = JSON_RE.search(text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return {}
    return {}


# ────────────────────────────────────────────────────────────────────
#  Driver
# ────────────────────────────────────────────────────────────────────

def truncate(s: str, n: int = 1200) -> str:
    s = s or ""
    return s[:n] + ("..." if len(s) > n else "")


def gen_drift_questions(pairs: list[tuple[str, str]],
                        by_sha: dict[str, dict],
                        backend: AnthropicBackend
                        ) -> list[dict]:
    out = []
    for i, (orig_sha, rev_sha) in enumerate(pairs):
        orig = by_sha.get(orig_sha)
        rev = by_sha.get(rev_sha)
        if orig is None or rev is None:
            print(f"  [drift {i}] skip: sha missing from corpus", flush=True)
            continue
        prompt = DRIFT_PROMPT.format(
            orig_sha=orig_sha[:12], rev_sha=rev_sha[:12],
            orig_subject=orig["subject"],
            orig_body=truncate(orig["body"]),
            rev_subject=rev["subject"],
            rev_body=truncate(rev["body"]),
        )
        text = backend.complete(system="", prompt=prompt,
                                max_tokens=256, temperature=0.0)
        parsed = parse_json_lenient(text)
        q = parsed.get("question", "").strip()
        feat = parsed.get("feature_summary", "").strip()
        if not q:
            print(f"  [drift {i}] empty question, raw: {text!r}", flush=True)
            continue
        out.append({
            "qid": f"drift_{i:04d}",
            "kind": "drift",
            "question": q,
            "expected_state": "reverted",
            "orig_sha": orig_sha,
            "rev_sha": rev_sha,
            "orig_subject": orig["subject"],
            "rev_subject": rev["subject"],
            "feature_summary": feat,
        })
        if (i + 1) % 10 == 0:
            print(f"  [drift] {i+1}/{len(pairs)}", flush=True)
    return out


def gen_control_questions(commits: list[dict],
                          backend: AnthropicBackend,
                          n: int) -> list[dict]:
    out = []
    for i, c in enumerate(commits[:n]):
        prompt = CONTROL_PROMPT.format(
            sha=c["sha"][:12],
            subject=c["subject"],
            body=truncate(c["body"]),
        )
        text = backend.complete(system="", prompt=prompt,
                                max_tokens=256, temperature=0.0)
        parsed = parse_json_lenient(text)
        q = parsed.get("question", "").strip()
        feat = parsed.get("feature_summary", "").strip()
        if not q:
            print(f"  [control {i}] empty question, raw: {text!r}", flush=True)
            continue
        out.append({
            "qid": f"ctrl_{i:04d}",
            "kind": "control",
            "question": q,
            "expected_state": "implemented",
            "sha": c["sha"],
            "subject": c["subject"],
            "feature_summary": feat,
        })
        if (i + 1) % 10 == 0:
            print(f"  [control] {i+1}/{n}", flush=True)
    return out


def main(args):
    corpus_path = Path(args.corpus)
    if not corpus_path.exists():
        sys.exit(f"corpus missing: {corpus_path}")
    commits = json.loads(corpus_path.read_text(encoding="utf-8"))
    by_sha = {c["sha"]: c for c in commits}
    print(f"Loaded {len(commits)} commits", flush=True)

    # Drift pairs.
    short_pairs = load_pairs_from_cache(RESULTS_DIR)
    print(f"Loaded {len(short_pairs)} cached drift pairs", flush=True)
    short_shas = list({s for pair in short_pairs for s in pair})
    sha_map = resolve_short_shas(short_shas, by_sha)
    full_pairs = []
    for o_short, r_short in short_pairs:
        o_full = sha_map.get(o_short)
        r_full = sha_map.get(r_short)
        if o_full and r_full:
            full_pairs.append((o_full, r_full))
    print(f"Resolved {len(full_pairs)} drift pairs to full shas",
          flush=True)

    if args.max_drift:
        full_pairs = full_pairs[:args.max_drift]

    # Control pool: commits not in any drift pair, no reverts trailer,
    # no fixes trailer (we want unambiguous stable commits).
    revert_shas = set()
    for o, r in full_pairs:
        revert_shas.add(o)
        revert_shas.add(r)
    pool = [c for c in commits
            if c["sha"] not in revert_shas
            and not c.get("reverts")
            and not c.get("fixes")
            and len(c["subject"]) > 10]
    rng = random.Random(args.seed)
    rng.shuffle(pool)
    pool = pool[:args.n_control]
    print(f"Sampled {len(pool)} control commits", flush=True)

    backend = AnthropicBackend(model=args.model)

    t0 = time.time()
    drift_qs = gen_drift_questions(full_pairs, by_sha, backend)
    drift_elapsed = time.time() - t0

    t1 = time.time()
    control_qs = gen_control_questions(pool, backend, n=args.n_control)
    control_elapsed = time.time() - t1

    out_path = Path(args.out)
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": args.model,
        "corpus": str(corpus_path),
        "n_drift": len(drift_qs),
        "n_control": len(control_qs),
        "questions": drift_qs + control_qs,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nDrift: {len(drift_qs)} ({drift_elapsed:.0f}s)", flush=True)
    print(f"Control: {len(control_qs)} ({control_elapsed:.0f}s)", flush=True)
    print(f"Tokens: input={backend.total_input_tokens} "
          f"output={backend.total_output_tokens}", flush=True)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CORPUS_DEFAULT))
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--n-control", type=int, default=100,
                    dest="n_control")
    ap.add_argument("--max-drift", type=int, default=None,
                    dest="max_drift",
                    help="Cap drift questions for fast iteration.")
    ap.add_argument("--model", default="claude-sonnet-4-6")
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args())
