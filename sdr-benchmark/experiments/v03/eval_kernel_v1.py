#!/usr/bin/env python3
"""
V1-day eval harness: kernel V1 revert pairs.

Drives the v0.3 ingest pipeline (Neo4j-backed) over the same corpus as
sdr-benchmark/experiments/hybrid/validate_audit_kernel_v1.py
(drivers/net 2023-2025, ~84 labeled revert pairs). For each pair we
ingest the original commit then the revert commit; we expect the
episode-level gate to fire a SUPERSEDES edge between a claim from the
revert and a claim from the original.

Metrics:
  - per-pair precision  : pairs where AT LEAST ONE supersession edge
                          links a revert-episode claim back to an
                          original-episode claim.
  - per-unique-revert   : same metric collapsed over the originals
                          (multiple reverts of the same original count
                          once).
  - extract / embed / judge timing breakdown.

Output: experiments/v03/results/kernel_v1_<run_id>.json.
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

from experiments.v03.schema import connect, drop_all, init_schema   # noqa
from experiments.v03.embed import Embedder                          # noqa
from experiments.v03.extract import ClaimExtractor                  # noqa
from experiments.v03.conflict import (                              # noqa
    EpisodeOllamaJudge,
    StructuralPlusOllama,
)
from experiments.v03.ingest import Ingestor                         # noqa
from experiments.v03.sdr_gate import SDRGate                        # noqa
from experiments.v03.structured_judge import StructuredJudge        # noqa
from experiments.v03.kernel_adapter import KernelTrailerAdapter     # noqa


CORPUS = (SDR_BENCH / "experiments" / "kernel" / "data"
          / "drivers_net_2023-01-01_2025-01-01.json")

RESULTS_DIR = HERE / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def commit_text(c: dict, max_body: int = 4000) -> str:
    """Build the episode text. We bumped max_body from 1024 to 4000 in
    v0.4 H2 because multi-target reverts cite many `This reverts commit
    XXX` lines in the body, and the 1024-char cutoff was eating most of
    them — so the kernel trailer adapter saw only a fraction of the
    available trailers.
    """
    body = (c.get("body") or "")[:max_body]
    return (f"{c.get('author', '')} committed: {c.get('subject', '')}. "
            f"{body}")


def resolve_revert_pairs(commits: list[dict]) -> list[tuple[dict, dict]]:
    by_sha: dict[str, dict] = {c["sha"]: c for c in commits}
    pairs: list[tuple[dict, dict]] = []
    for c in commits:
        for prefix in (c.get("reverts") or []):
            target = None
            p = prefix.lower()
            for full in by_sha:
                if full.lower().startswith(p):
                    target = by_sha[full]
                    break
            if target is not None and target["sha"] != c["sha"]:
                pairs.append((target, c))
    return pairs


def main(args):
    corpus_path = Path(args.corpus) if args.corpus else CORPUS
    if not corpus_path.exists():
        sys.exit(f"corpus missing: {corpus_path}")
    commits = json.loads(corpus_path.read_text(encoding="utf-8"))
    pairs = resolve_revert_pairs(commits)
    print(f"Loaded {len(commits)} commits, {len(pairs)} revert pairs",
          flush=True)
    if args.max_pairs:
        pairs = pairs[:args.max_pairs]
        print(f"  capped to {len(pairs)} pairs", flush=True)

    project = args.project
    drv = connect()
    drop_all(drv, project)
    init_schema(drv, project)

    # OLLAMA_URL override lets the eval run on the Windows host pointed at a
    # remote Ollama (e.g. <linux-host> over Tailscale). Falls back to
    # localhost.
    ollama_url = args.ollama_url or os.environ.get(
        "OLLAMA_URL", "http://localhost:11434"
    )
    print(f"Ollama endpoint: {ollama_url}")
    embedder = Embedder(endpoint=ollama_url)
    extractor = ClaimExtractor(model=args.extract_model,
                               endpoint=ollama_url)
    judge = StructuralPlusOllama(endpoint=ollama_url)
    if args.structured_judge:
        ep_judge = StructuredJudge(model=args.judge_model,
                                   endpoint=ollama_url)
        print(f"Episode judge: StructuredJudge ({args.judge_model})",
              flush=True)
    else:
        ep_judge = EpisodeOllamaJudge(model=args.judge_model,
                                      endpoint=ollama_url)
        print(f"Episode judge: EpisodeOllamaJudge ({args.judge_model})",
              flush=True)

    sdr_gate = None
    if args.sdr_gate:
        print("Pre-fitting SDR gate on corpus texts...", flush=True)
        sdr_gate = SDRGate(embedder=embedder)
        # Fit on the texts we'll be ingesting (both originals and
        # reverts), so the encoder's whitening reflects the corpus.
        # In a streaming production setting this would warm up over
        # the first N episodes; for the eval we have everything.
        fit_texts = []
        for orig, rev in pairs:
            fit_texts.append(commit_text(orig))
            fit_texts.append(commit_text(rev))
        sdr_gate.fit(fit_texts)
        print(f"  SDR encoder fitted on {len(fit_texts)} texts", flush=True)

    domain_adapter = None
    if args.kernel_adapter:
        domain_adapter = KernelTrailerAdapter()
        print(f"Domain adapter: KernelTrailerAdapter "
              f"(min_prefix_len={domain_adapter.min_prefix_len})", flush=True)

    ing_kwargs = dict(
        conflict_judge=judge, episode_judge=ep_judge,
        sdr_gate=sdr_gate,
        domain_adapter=domain_adapter,
        episode_gate_min_score=args.gate_min_score,
        episode_gate_topk=args.gate_topk,
        episode_gate_winner_takes_all=not args.no_wta,
        database=project,
    )
    if args.entity_tau is not None:
        ing_kwargs["entity_tau"] = args.entity_tau
        print(f"ENTITY_MERGE_TAU override: {args.entity_tau:.3f}",
              flush=True)
    ing = Ingestor(drv, embedder, extractor, **ing_kwargs)

    # Dedupe: ingest each unique SHA exactly once, regardless of how
    # many pairs it participates in. A multi-target revert that reverts
    # commits {A, B, C} would otherwise be ingested 3 times, creating
    # duplicate Episode nodes that match each other at cosine 1.0 and
    # inflate the false-positive count.
    sha_to_episode_id: dict[str, str] = {}
    sha_to_ingest_result: dict[str, "IngestResult"] = {}

    def _ingest_once(commit: dict, *, role: str,
                     reverts_sha: Optional[str] = None):
        sha = commit["sha"]
        if sha in sha_to_episode_id:
            return sha_to_episode_id[sha], sha_to_ingest_result[sha]
        meta = {"sha": sha[:12], "role": role}
        if reverts_sha:
            meta["reverts"] = reverts_sha[:12]
        r = ing.ingest_episode(
            text=commit_text(commit),
            source="kernel_commit",
            metadata=meta,
            source_id=sha,
        )
        sha_to_episode_id[sha] = r.episode_id
        sha_to_ingest_result[sha] = r
        return r.episode_id, r

    # Two-pass ingestion order: ALL unique originals first, then ALL
    # unique reverts. Required for correctness — the gate only fires
    # edges from the new episode to prior episodes. If a multi-target
    # revert's other originals aren't yet in the graph at the moment
    # the revert is ingested, we miss those edges.
    print("Pass 1: ingesting unique originals...", flush=True)
    by_sha: dict[str, dict] = {}
    orig_shas: list[str] = []
    rev_shas: list[str] = []
    for orig, rev in pairs:
        if orig["sha"] not in by_sha:
            by_sha[orig["sha"]] = orig
            orig_shas.append(orig["sha"])
        if rev["sha"] not in by_sha:
            by_sha[rev["sha"]] = rev
    # Reverts may also appear as originals of other pairs; collect from
    # the de-duped list, excluding shas we already classified as orig.
    orig_set = set(orig_shas)
    rev_seen: set[str] = set()
    for orig, rev in pairs:
        if rev["sha"] in orig_set or rev["sha"] in rev_seen:
            continue
        rev_seen.add(rev["sha"])
        rev_shas.append(rev["sha"])

    for sha in orig_shas:
        _ingest_once(by_sha[sha], role="original")
    print(f"  {len(orig_shas)} originals ingested", flush=True)

    print("Pass 2: ingesting unique reverts...", flush=True)
    for sha in rev_shas:
        rev = by_sha[sha]
        _ingest_once(rev, role="revert")
    print(f"  {len(rev_shas)} reverts ingested", flush=True)

    detections = []
    t0 = time.time()
    for i, (orig, rev) in enumerate(pairs):
        t = time.time()
        # Both should already be in the cache from the two-pass; this
        # just looks them up.
        orig_episode_id, r_orig = _ingest_once(orig, role="original")
        rev_episode_id, r_rev = _ingest_once(rev, role="revert",
                                             reverts_sha=orig["sha"])
        per_pair_secs = time.time() - t

        # Did any of the revert's supersedes_edges point back to the
        # original episode? Count either claim-level (via :SUPERSEDES)
        # or episode-level (:SUPERSEDES_EP) edges.
        with drv.session(graph=project) as sess:
            claim_edges = sess.run(
                """
                MATCH (epRev:Episode {episode_id: $rev_id})
                      -[:OBSERVED]->(newc:Claim)
                      -[:SUPERSEDES]->(oldc:Claim)
                      <-[:OBSERVED]-(epOrig:Episode {episode_id: $orig_id})
                RETURN count(*) AS n
                """,
                rev_id=r_rev.episode_id, orig_id=r_orig.episode_id,
            ).single()["n"]
            ep_edges = sess.run(
                """
                MATCH (epRev:Episode {episode_id: $rev_id})
                      -[:SUPERSEDES_EP]->(epOrig:Episode {episode_id: $orig_id})
                RETURN count(*) AS n
                """,
                rev_id=r_rev.episode_id, orig_id=r_orig.episode_id,
            ).single()["n"]
            n_rev_to_orig = claim_edges + ep_edges

        # Diagnostics: was the original in the revert's gate candidate
        # list at all (recall), and if so what did the judge say (judge)?
        rev_cands = list(r_rev.gate_candidates or [])
        orig_in_cands = next(
            (c for c in rev_cands if c["episode_id"] == r_orig.episode_id),
            None,
        )
        if orig_in_cands is None:
            # Recall failure: gate did not return the original episode
            # in topk above the cosine threshold.
            failure_mode = "recall"
        elif not orig_in_cands["verdict_supersedes"]:
            # Judge said no on the right candidate.
            failure_mode = "judge"
        elif n_rev_to_orig == 0:
            # Judge said yes on the right candidate but no edge was
            # written (shouldn't happen — log it).
            failure_mode = "writeback"
        else:
            failure_mode = "ok"

        detections.append({
            "pair_idx": i,
            "orig_sha": orig["sha"][:12],
            "rev_sha": rev["sha"][:12],
            "orig_episode_id": r_orig.episode_id,
            "rev_episode_id": r_rev.episode_id,
            "n_orig_claims": r_orig.n_claims,
            "n_rev_claims": r_rev.n_claims,
            "n_rev_supersedes_total": r_rev.n_supersedes,
            "fired_correctly": n_rev_to_orig > 0,
            "claim_edges_to_orig": claim_edges,
            "episode_edges_to_orig": ep_edges,
            "failure_mode": failure_mode,
            "rev_gate_candidates": rev_cands,
            "orig_in_rev_candidates": orig_in_cands is not None,
            "orig_cosine_in_rev_cands": (orig_in_cands["cosine"]
                                         if orig_in_cands else None),
            "orig_judge_verdict": (orig_in_cands["verdict_supersedes"]
                                   if orig_in_cands else None),
            "wall_seconds": round(per_pair_secs, 2),
        })

        if (i + 1) % 5 == 0 or i == len(pairs) - 1:
            n_fired = sum(1 for d in detections if d["fired_correctly"])
            print(f"  [{i+1}/{len(pairs)}] correct={n_fired}/{i+1}  "
                  f"wall={time.time()-t0:.0f}s  "
                  f"avg_pair={(time.time()-t0)/(i+1):.1f}s",
                  flush=True)

    elapsed = time.time() - t0
    n_fired = sum(1 for d in detections if d["fired_correctly"])
    n_pairs = len(detections)

    # per-unique-revert: collapse by REVERT sha. Matches the
    # audit-listener metric (52/55 = 94.5%): for each unique revert
    # commit, was at least ONE of its (revert, original) pairs detected?
    by_rev: dict[str, bool] = {}
    for d in detections:
        s = d["rev_sha"]
        by_rev[s] = by_rev.get(s, False) or d["fired_correctly"]
    n_unique = len(by_rev)
    n_unique_correct = sum(1 for v in by_rev.values() if v)

    # Total supersedes edges in the graph (all kinds), and how many of
    # them link a recorded revert sha to its labelled original sha.
    correct_orig_episode_ids = {d["orig_episode_id"]: d["rev_episode_id"]
                                for d in detections}
    rev_episode_ids = {d["rev_episode_id"] for d in detections}
    with drv.session(graph=project) as sess:
        all_ep_edges = sess.run(
            """
            MATCH (newep:Episode)-[:SUPERSEDES_EP]->(oldep:Episode)
            RETURN newep.episode_id AS rev_id, oldep.episode_id AS orig_id
            """).data()
        all_claim_edges = sess.run(
            """
            MATCH (newep:Episode)-[:OBSERVED]->(:Claim)
                  -[:SUPERSEDES]->(:Claim)<-[:OBSERVED]-(oldep:Episode)
            RETURN newep.episode_id AS rev_id, oldep.episode_id AS orig_id
            """).data()
    all_edges = all_ep_edges + all_claim_edges
    fp_edges = []
    tp_edges = []
    for e in all_edges:
        rev_id, orig_id = e["rev_id"], e["orig_id"]
        # Only count edges where the new episode is one of our reverts.
        if rev_id not in rev_episode_ids:
            continue
        if (orig_id in correct_orig_episode_ids and
                correct_orig_episode_ids[orig_id] == rev_id):
            tp_edges.append(e)
        else:
            fp_edges.append(e)
    total = len(tp_edges) + len(fp_edges)
    precision_edges = len(tp_edges) / total if total else 0.0

    print("\n" + "=" * 70)
    print(f"KERNEL V1 EVAL — extract={args.extract_model}, "
          f"judge={args.judge_model}")
    print("=" * 70)
    print(f"  Wall time:                  {elapsed:.0f} s "
          f"({elapsed / max(1, n_pairs):.1f} s/pair)")
    print(f"  Pairs:                      {n_pairs}")
    print(f"  Per-pair correct-target:    {n_fired}/{n_pairs}  "
          f"({n_fired / max(1, n_pairs):.1%})")
    print(f"  Per-unique-revert correct:  {n_unique_correct}/{n_unique}  "
          f"({n_unique_correct / max(1, n_unique):.1%})")
    print(f"  Edge precision (TP/total):  {len(tp_edges)}/{total}  "
          f"({precision_edges:.1%})  "
          f"[FP={len(fp_edges)}]")
    fm_counts: dict[str, int] = {}
    for d in detections:
        fm_counts[d["failure_mode"]] = fm_counts.get(
            d["failure_mode"], 0) + 1
    print(f"  Failure mode breakdown:     {fm_counts}")
    print(f"  Episode gate candidates:    "
          f"{ing.stats['episode_gate_candidates']}")
    print(f"  Episode gate yeses:         "
          f"{ing.stats['episode_gate_yeses']}")
    print(f"  Trailer targets parsed:     "
          f"{ing.stats.get('trailer_targets_parsed', 0)}")
    print(f"  Trailer targets resolved:   "
          f"{ing.stats.get('trailer_targets_resolved', 0)}")
    print(f"  Trailer edges written:      "
          f"{ing.stats.get('trailer_edges_written', 0)}")
    print(f"  Total claims written:       {ing.stats['claims']}")
    print(f"  Total supersedes edges:     {ing.stats['supersedes_edges']}")
    print(f"  Extract seconds:            "
          f"{ing.stats['extract_seconds']:.1f}")
    print(f"  Embed seconds:              "
          f"{ing.stats['embed_seconds']:.1f}")
    print(f"  Judge seconds:              "
          f"{ing.stats['judge_seconds']:.1f}")
    print(f"  Embedder cache stats:       {embedder.stats()}")
    print("=" * 70)

    # Persist
    run_id = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"kernel_v1_{run_id}.json"
    out_path.write_text(json.dumps({
        "run_id": run_id,
        "extract_model": args.extract_model,
        "judge_model": args.judge_model,
        "gate_min_score": args.gate_min_score,
        "n_pairs": n_pairs,
        "n_fired": n_fired,
        "per_pair_precision": n_fired / max(1, n_pairs),
        "n_unique_originals": n_unique,
        "n_unique_correct": n_unique_correct,
        "per_unique_precision": n_unique_correct / max(1, n_unique),
        "wall_seconds": elapsed,
        "ingest_stats": ing.stats,
        "embedder_stats": embedder.stats(),
        "edge_precision": precision_edges,
        "n_tp_edges": len(tp_edges),
        "n_fp_edges": len(fp_edges),
        "detections": detections,
    }, indent=2), encoding="utf-8")
    print(f"\nFull results -> {out_path}")
    drv.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract-model", default="llama3.1:8b",
                    dest="extract_model")
    ap.add_argument("--judge-model", default="llama3.1:8b",
                    dest="judge_model")
    ap.add_argument("--max-pairs", type=int, default=None,
                    dest="max_pairs")
    ap.add_argument("--project", default="kernel_v1_eval",
                    help="AGE graph / Postgres schema name to use.")
    ap.add_argument("--corpus", default=None,
                    help="Override path to the kernel commits JSON.")
    ap.add_argument("--ollama-url", default=None,
                    dest="ollama_url",
                    help="Ollama base URL (default: localhost:11434 "
                         "or $OLLAMA_URL). Set to http://<linux-host>:11434 "
                         "to run from the Windows host against the remote daemon.")
    ap.add_argument("--gate-min-score", type=float, default=0.70,
                    dest="gate_min_score")
    ap.add_argument("--gate-topk", type=int, default=3,
                    dest="gate_topk")
    ap.add_argument("--sdr-gate", action="store_true",
                    dest="sdr_gate",
                    help="Use SDR-overlap gate instead of cosine.")
    ap.add_argument("--structured-judge", action="store_true",
                    dest="structured_judge",
                    help="Use the v0.4 H1 structured judge "
                         "(extract target identity, then verify match).")
    ap.add_argument("--no-wta", action="store_true",
                    dest="no_wta",
                    help="Disable winner-takes-all on episode-level "
                         "supersession (write every yes-verdict edge).")
    ap.add_argument("--kernel-adapter", action="store_true",
                    dest="kernel_adapter",
                    help="Enable the kernel-domain Reverts: trailer "
                         "adapter (resolves explicit revert references "
                         "by SHA prefix before the LLM gate runs).")
    ap.add_argument("--entity-tau", type=float, default=None,
                    dest="entity_tau",
                    help="Override ENTITY_MERGE_TAU (cosine threshold "
                         "for entity resolution). Default reads the "
                         "ingest.py constant. Useful for calibrating "
                         "against new embedders.")
    main(ap.parse_args())
