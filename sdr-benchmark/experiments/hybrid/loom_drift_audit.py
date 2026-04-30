#!/usr/bin/env python3
"""
Loom drift-audit sidecar.

Reads a Loom project's ChromaDB (requirements collection), runs
content-aware drift detection over the stored requirements using
SDR similarity + a local Ollama judge, and emits a structured
report of supersession events Loom would benefit from recording.

This does NOT modify Loom. It's a read-only sidecar that produces
a JSON report; a follow-up step (or a Loom plugin) can apply the
detected supersessions to update `superseded_at` fields.

The architecture:
    Loom requirements (ChromaDB)
            │
            ▼
     SDR encoder (whitened MiniLM → 2048-bit codes)
            │
            ▼
    SDR graph + supersession edges (in-memory)
            │  ┌────────────────────────────┐
            ├──┤  for each new requirement: │
            │  │    SDR-nearest existing    │
            │  │    Ollama judge contradiction
            │  │    fire supersession edge  │
            │  └────────────────────────────┘
            ▼
    JSON report: { detected_supersessions: [...] }

Typical Loom project location:
    ~/.openclaw/loom/<project>/chroma.sqlite3

Usage:
    python loom_drift_audit.py --loom-db ~/.openclaw/loom/myproj/
    python loom_drift_audit.py --loom-db <path> --judge llama3.1:8b
    python loom_drift_audit.py --loom-db <path> --include-superseded
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

HERE = Path(__file__).resolve().parent
SDR_BENCH = HERE.parent.parent
sys.path.insert(0, str(SDR_BENCH))
sys.path.insert(0, str(HERE))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from encoder import ContrastiveSDREncoder         # noqa: E402
from graph_memory import SDRGraphMemory           # noqa: E402
from nli_predictor import OllamaJudge             # noqa: E402


# ────────────────────────────────────────────────────────────────────
#  Loom data shape (mirrors src/store.py:Requirement; we don't import
#  Loom directly so this script runs with only chromadb installed)
# ────────────────────────────────────────────────────────────────────

@dataclass
class LoomRequirement:
    id: str
    domain: str
    value: str
    timestamp: str
    source_msg_id: str = ""
    source_session: str = ""
    superseded_at: Optional[str] = None
    rationale: Optional[str] = None
    status: str = "pending"
    raw_metadata: dict = field(default_factory=dict)


def load_requirements(loom_db: Path,
                      include_superseded: bool = False
                      ) -> list[LoomRequirement]:
    """Open a Loom ChromaDB persistence directory and return all
    requirement records as plain dataclasses."""
    try:
        import chromadb
    except ImportError:
        sys.exit("pip install chromadb (required to read Loom's store)")

    if not loom_db.exists():
        sys.exit(f"Loom DB not found: {loom_db}")

    client = chromadb.PersistentClient(path=str(loom_db))
    try:
        col = client.get_collection("requirements")
    except Exception as e:
        sys.exit(f"Loom 'requirements' collection not found in {loom_db}: {e}")

    result = col.get(include=["metadatas", "documents"])
    ids = result.get("ids") or []
    metas = result.get("metadatas") or []
    docs = result.get("documents") or []

    out: list[LoomRequirement] = []
    for rid, meta, doc in zip(ids, metas, docs):
        meta = meta or {}
        if (not include_superseded) and meta.get("superseded_at"):
            continue
        out.append(LoomRequirement(
            id=rid,
            domain=meta.get("domain", ""),
            value=doc or meta.get("value", ""),
            timestamp=meta.get("timestamp", ""),
            source_msg_id=meta.get("source_msg_id", ""),
            source_session=meta.get("source_session", ""),
            superseded_at=meta.get("superseded_at"),
            rationale=meta.get("rationale"),
            status=meta.get("status", "pending"),
            raw_metadata=meta,
        ))
    return out


# ────────────────────────────────────────────────────────────────────
#  Drift audit
# ────────────────────────────────────────────────────────────────────

def load_embedder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        sys.exit("pip install sentence-transformers")
    return SentenceTransformer(model_name)


def audit(requirements: list[LoomRequirement], judge: OllamaJudge,
          sdr_anchor_threshold: float = 0.15,
          contradiction_threshold: float = 0.5,
          anchor_topk: int = 3,
          embedder=None,
          progress_every: int = 25,
          gate: str = "cosine",
          cosine_threshold: float = 0.5) -> dict:
    """Build an SDR graph from requirements (sorted by timestamp) and
    run the SDR+Ollama drift pipeline over them. Returns a structured
    report of detected supersession events."""
    if not requirements:
        return {"n_requirements": 0, "detections": []}

    embedder = embedder or load_embedder()

    # Deterministic ingest order: by timestamp ascending.
    requirements = sorted(requirements, key=lambda r: (r.timestamp, r.id))
    texts = [r.value for r in requirements]
    print(f"  Embedding {len(texts)} requirements...", flush=True)
    feats = embedder.encode(
        texts, convert_to_numpy=True, normalize_embeddings=False,
        show_progress_bar=False,
    ).astype(np.float32)

    enc = ContrastiveSDREncoder(
        input_dim=feats.shape[1], sdr_dim=2048, num_active=200,
        whiten_components=min(256, feats.shape[1] - 1),
        contrastive_lr=0.0, online_whitening=False, seed=42,
    )
    enc.fit(feats)

    graph = SDRGraphMemory(
        sdr_dim=2048, match_threshold=0.05, novelty_threshold=0.30,
        max_neighbors=10, learning_rate=0.005, spawn_connect_k=5,
        confusion_penalty=0.05,
        prune_after=10**9, prune_min_hits=1, seed=42,
        enable_withdrawal=True,
    )

    # graph node_id -> requirement (for back-resolution at audit-event time)
    node_to_req: dict[int, LoomRequirement] = {}
    # Pre-normalize features once for cosine gating.
    feat_norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9
    feats_norm = feats / feat_norms
    detections = []
    nli_calls = 0

    t0 = time.time()
    for i, req in enumerate(requirements):
        sdr = enc.encode(feats[i])

        # Build candidate list. ``cosine`` is the recommended gate for
        # small heterogeneous corpora (e.g. typical Loom requirement
        # sets ~20-200 entries). ``sdr`` is preferred at much larger
        # scale where PCA has enough data to learn meaningful axes.
        if gate == "cosine":
            scores_vec = feats_norm[:i] @ feats_norm[i]  # only prior items
            order = np.argsort(-scores_vec)[:anchor_topk]
            candidates = [(int(j), float(scores_vec[j])) for j in order]
            gate_threshold = cosine_threshold
        else:
            candidates = graph._find_nearest(sdr, k=anchor_topk)
            gate_threshold = sdr_anchor_threshold

        anchor_node_id = None
        anchor_contradiction_p = 0.0
        anchor_req: Optional[LoomRequirement] = None

        for cand_id, cand_score in candidates:
            if cand_score < gate_threshold:
                continue
            if gate == "cosine":
                # cand_id here is the sorted feature index; map to graph
                # node via the requirement object we ingested at that
                # position (positions == graph node_ids in this audit).
                cand_req = (node_to_req.get(cand_id)
                            if cand_id < len(requirements) else None)
                graph_cand_id = cand_id
            else:
                cand_req = node_to_req.get(cand_id)
                graph_cand_id = cand_id
            if cand_req is None:
                continue
            scores = judge.predict(
                premise=cand_req.value, hypothesis=req.value)
            nli_calls += 1
            p = scores["contradiction"]
            if p > anchor_contradiction_p:
                anchor_contradiction_p = p
                anchor_node_id = graph_cand_id
                anchor_req = cand_req

        # Spawn this requirement as a graph node regardless.
        new_node = graph._create_node(sdr, label=None,
                                      raw_feature=feats[i])
        new_node.text = req.value
        node_to_req[new_node.node_id] = req

        # If contradiction exceeded threshold, record a supersession.
        if (anchor_node_id is not None
                and anchor_contradiction_p >= contradiction_threshold
                and anchor_req is not None):
            graph.timestep += 1
            graph.supersedes_graph.add_edge(
                new_node.node_id, anchor_node_id,
                kind="supersedes",
                at_step=graph.timestep,
                withdrawn=False,
            )
            detections.append({
                "new_req_id": req.id,
                "new_req_text": req.value,
                "new_req_timestamp": req.timestamp,
                "superseded_req_id": anchor_req.id,
                "superseded_req_text": anchor_req.value,
                "superseded_req_timestamp": anchor_req.timestamp,
                "contradiction_probability": anchor_contradiction_p,
                "loom_status_already_superseded":
                    bool(anchor_req.superseded_at),
            })

        if (i + 1) % progress_every == 0:
            elapsed = time.time() - t0
            print(f"  [{i+1}/{len(requirements)}] "
                  f"detections={len(detections)} "
                  f"nli_calls={nli_calls} "
                  f"elapsed={elapsed:.0f}s", flush=True)

    return {
        "n_requirements": len(requirements),
        "n_detections": len(detections),
        "n_nli_calls": nli_calls,
        "wall_seconds": time.time() - t0,
        "detections": detections,
    }


# ────────────────────────────────────────────────────────────────────
#  Reporting
# ────────────────────────────────────────────────────────────────────

def render_report(report: dict, max_show: int = 10):
    print()
    print("=" * 76)
    print(f"LOOM DRIFT AUDIT  —  {report['n_requirements']} requirements"
          f", {report['n_detections']} supersession events detected")
    print("=" * 76)
    print(f"  Wall time:                      {report['wall_seconds']:.1f}s")
    print(f"  Ollama-judge calls:             {report['n_nli_calls']}")
    print(f"  Supersession events detected:   {report['n_detections']}")

    new_events = [d for d in report["detections"]
                  if not d["loom_status_already_superseded"]]
    print(f"  ... NEW (not already in Loom):  {len(new_events)}")
    print(f"  ... already known (Loom marked): "
          f"{report['n_detections'] - len(new_events)}")
    print("=" * 76)

    if not report["detections"]:
        print("\nNo supersession events detected. Either there are no "
              "contradictions in this Loom project, or the SDR/judge "
              "thresholds are too strict.")
        return

    print(f"\nFirst {min(max_show, len(report['detections']))} events "
          "(sorted by detection order):")
    for d in report["detections"][:max_show]:
        new_t = (d["new_req_text"] or "")[:90]
        old_t = (d["superseded_req_text"] or "")[:90]
        marker = "(NEW)" if not d["loom_status_already_superseded"] \
                 else "(known)"
        print(f"\n  {marker} p={d['contradiction_probability']:.2f}")
        print(f"    new ({d['new_req_id']}): {new_t}")
        print(f"    old ({d['superseded_req_id']}): {old_t}")


# ────────────────────────────────────────────────────────────────────
#  Main
# ────────────────────────────────────────────────────────────────────

def main(args):
    loom_db = Path(args.loom_db).expanduser()
    print(f"Loading Loom requirements from {loom_db}", flush=True)
    reqs = load_requirements(
        loom_db, include_superseded=args.include_superseded)
    print(f"  {len(reqs)} requirements", flush=True)
    if not reqs:
        sys.exit("No requirements found. Check --loom-db path.")

    judge = OllamaJudge(model=args.judge,
                        endpoint=args.ollama_endpoint)
    report = audit(
        reqs, judge,
        sdr_anchor_threshold=args.sdr_threshold,
        contradiction_threshold=args.contradiction_threshold,
        anchor_topk=args.anchor_topk,
        gate=args.gate,
        cosine_threshold=args.cosine_threshold,
    )
    render_report(report)

    out_path = HERE / f"loom_drift_audit_{loom_db.name}.json"
    out_path.write_text(json.dumps(report, indent=2),
                        encoding="utf-8")
    print(f"\nFull report -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--loom-db", required=True, dest="loom_db",
                    help="Path to a Loom project's persistence dir "
                         "(usually ~/.openclaw/loom/<project>/).")
    ap.add_argument("--judge", default="llama3.1:8b",
                    help="Ollama model used as the contradiction judge.")
    ap.add_argument("--ollama-endpoint", default="http://localhost:11434",
                    dest="ollama_endpoint")
    ap.add_argument("--sdr-threshold", type=float, default=0.15,
                    dest="sdr_threshold",
                    help="Minimum SDR overlap to invoke the judge.")
    ap.add_argument("--contradiction-threshold", type=float, default=0.5,
                    dest="contradiction_threshold")
    ap.add_argument("--anchor-topk", type=int, default=3,
                    dest="anchor_topk")
    ap.add_argument("--include-superseded", action="store_true",
                    dest="include_superseded",
                    help="Also include requirements Loom has already "
                         "marked as superseded (for re-validation).")
    ap.add_argument("--gate", default="cosine", choices=["cosine", "sdr"],
                    help="Candidate-similarity gate. 'cosine' uses raw "
                         "embedding similarity (recommended for small "
                         "heterogeneous corpora); 'sdr' uses the bit-"
                         "packed graph index (faster at very large scale).")
    ap.add_argument("--cosine-threshold", type=float, default=0.5,
                    dest="cosine_threshold",
                    help="Minimum cosine similarity to invoke the judge "
                         "(when --gate=cosine).")
    main(ap.parse_args())
