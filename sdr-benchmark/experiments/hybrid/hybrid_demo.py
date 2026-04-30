#!/usr/bin/env python3
"""
Hybrid Mem0 + SDR-graph deployment prototype.

Runs both memory systems on the same write stream and demonstrates how
they compose into one drift-aware, retrieval-strong layer. Three
augmentation paths are exercised:

  1. Annotated retrieval — Mem0 returns the answer; graph annotates each
     result with supersession lineage (`history_length`, `superseded`,
     `withdrawn_at`). Mem0 alone has no notion that a memory was ever
     contradicted.

  2. Mem0-anchored drift check — when Mem0 surfaces a candidate match
     for a new write, that match informs the graph's drift check. Goal:
     improve correct-target precision (the kernel V1 metric) by using
     LLM-extracted semantic anchoring instead of raw-text SDR matching.

  3. Cascade gating — the graph runs first and answers "is this a
     drift event?" If no, the new write is added to Mem0 with no LLM
     extraction (cheap upsert). If yes, Mem0's LLM extraction runs to
     judge UPDATE vs ADD. Cuts Mem0 cost on stable streams.

Two corpora drive the validation:
  • Scripted scenarios — 4 controlled drift patterns, each with the
    expected behavior labelled.
  • Real data — slices from LoCoMo conversations and the k8s revert
    pair corpus. Same pipeline, real noise.

Usage
-----
    export OPENAI_API_KEY=sk-proj-...
    python hybrid_demo.py                       # full run (synthetic + real)
    python hybrid_demo.py --no-real             # synthetic only (cheap)
    python hybrid_demo.py --no-cascade          # skip cascade-mode comparison
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SDR_BENCH = HERE.parent.parent
sys.path.insert(0, str(SDR_BENCH))
sys.path.insert(0, str(SDR_BENCH / "experiments" / "locomo"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from encoder import ContrastiveSDREncoder        # noqa: E402
from graph_memory import SDRGraphMemory          # noqa: E402


# ────────────────────────────────────────────────────────────────────
#  Item & system wiring
# ────────────────────────────────────────────────────────────────────

@dataclass
class Item:
    """A unit being added to memory."""
    text: str
    label: int = 0
    label_str: str = "default"  # human-readable for the demo
    pid: str = ""               # external identifier (PR number, dia_id, etc.)
    role: str = "user"


@dataclass
class HybridConfig:
    cascade: bool = False
    annotate_retrieval: bool = True
    drift_threshold: float = 0.05  # match score for graph drift check
    # Mem0-anchored drift mode: query Mem0 at write time to choose the
    # match anchor instead of relying on raw SDR similarity. Improves
    # correct-target precision when many same-subsystem nodes exist.
    # Adds ~50-100 ms per write (one extra Mem0 search call).
    mem0_anchor: bool = False


@dataclass
class HybridStats:
    n_writes: int = 0
    n_mem0_calls: int = 0
    n_drift_events: int = 0
    n_withdrawals: int = 0
    mem0_seconds: float = 0.0
    graph_seconds: float = 0.0
    n_mem0_anchor_queries: int = 0
    n_mem0_anchor_hits: int = 0  # anchor was resolvable to a graph node
    n_mem0_anchor_drifts: int = 0  # anchor + label mismatch fired drift


def require_mem0():
    try:
        from mem0 import Memory
    except ImportError:
        print("ERROR: pip install mem0ai", file=sys.stderr)
        sys.exit(1)
    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY not set", file=sys.stderr)
        sys.exit(1)
    return Memory


def fresh_mem0(user_id: str, llm_model: str, embedder_model: str):
    """One isolated Mem0 instance per scenario so state doesn't leak."""
    Memory = require_mem0()
    qdrant_path = Path(tempfile.gettempdir()) / f"hybrid_{uuid.uuid4().hex[:8]}"
    cfg = {
        "llm": {"provider": "openai", "config": {"model": llm_model}},
        "embedder": {
            "provider": "huggingface",
            "config": {"model": embedder_model},
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": f"hybrid_{user_id}",
                "path": str(qdrant_path),
                "embedding_model_dims": 384,
            },
        },
    }
    return Memory.from_config(cfg)


# ────────────────────────────────────────────────────────────────────
#  HybridMemory — the wrapper that exposes the augmentation paths
# ────────────────────────────────────────────────────────────────────

class HybridMemory:
    """Mem0 + SDR-graph composed under a single add()/query() API.

    The graph carries the supersession primitive (drift detection,
    Option A withdrawal, lineage walks). Mem0 carries fact extraction
    and semantic retrieval. Augmentations are toggled via HybridConfig.
    """

    def __init__(self, embedder, encoder: ContrastiveSDREncoder,
                 mem0_factory, config: HybridConfig, user_id: str):
        self.embedder = embedder
        self.encoder = encoder
        self.config = config
        self.user_id = user_id
        self.mem0 = mem0_factory(user_id)
        self.graph = SDRGraphMemory(
            sdr_dim=2048,
            match_threshold=config.drift_threshold,
            novelty_threshold=0.30,
            max_neighbors=10,
            learning_rate=0.005,
            spawn_connect_k=5,
            confusion_penalty=0.05,
            prune_after=10**9,
            prune_min_hits=1,
            seed=42,
            enable_withdrawal=True,
        )
        # External identifier → graph node_id (for lineage queries)
        self.pid_to_node: dict[str, int] = {}
        self.stats = HybridStats()

    # ---- write path ----

    def _mem0_anchor(self, text: str) -> int | None:
        """Ask Mem0 for the nearest existing memory and resolve back to
        a graph node via pid_to_node. Returns None when Mem0 has nothing
        relevant or the top match's pid isn't in our mapping (e.g. no
        prior writes have been made yet)."""
        try:
            res = self.mem0.search(
                query=text,
                filters={"user_id": self.user_id},
                limit=1,
            )
        except Exception:
            return None
        items = res.get("results", res) if isinstance(res, dict) else res
        if not items:
            return None
        top = items[0]
        if not isinstance(top, dict):
            return None
        meta = top.get("metadata") or {}
        pid = meta.get("pid")
        if not pid:
            return None
        return self.pid_to_node.get(pid)

    def add(self, item: Item) -> dict:
        """Returns a write result with structural drift info."""
        feat = self.embedder.encode([item.text], convert_to_numpy=True,
                                    normalize_embeddings=False,
                                    show_progress_bar=False).astype(np.float32)[0]
        sdr = self.encoder.encode(feat)

        # --- Mem0-anchored drift pre-check (opt-in) ---
        # When enabled, ask Mem0 for the nearest existing memory; if it
        # resolves to a graph node with a different label, treat that as
        # the drift event directly (skip graph.learn's own SDR-nearest
        # decision). Falls through to the normal path on any failure.
        gres = None
        if self.config.mem0_anchor:
            self.stats.n_mem0_anchor_queries += 1
            anchor = self._mem0_anchor(item.text)
            if anchor is not None:
                self.stats.n_mem0_anchor_hits += 1
                anchor_node = self.graph.nodes.get(anchor)
                if (anchor_node is not None
                        and anchor_node.label is not None
                        and item.label is not None
                        and anchor_node.label != item.label):
                    t0 = time.time()
                    gres = self.graph.spawn_with_supersession(
                        sdr, label=item.label,
                        supersede_node_id=anchor,
                        raw_feature=feat)
                    self.stats.graph_seconds += time.time() - t0
                    self.stats.n_mem0_anchor_drifts += 1

        # --- graph add (always, microsecond cost) ---
        if gres is None:
            t0 = time.time()
            gres = self.graph.learn(sdr, label=item.label, raw_feature=feat)
            self.stats.graph_seconds += time.time() - t0

        # Prefer to map this pid to the most semantically-current node
        # in the graph. For an Option-A withdrawal, that's the
        # re-validated ancestor (the new write IS that ancestor's
        # restated reading). Otherwise fall back to nearest match.
        if gres.get("action") == "withdraw" and \
                gres.get("revalidated_ancestor") is not None:
            self.pid_to_node[item.pid] = gres["revalidated_ancestor"]
        else:
            best = self.graph._find_nearest(sdr, k=1)
            if best:
                self.pid_to_node[item.pid] = best[0][0]

        is_drift = gres.get("action") in ("spawn_confused", "withdraw")
        if is_drift:
            self.stats.n_drift_events += 1
        if gres.get("action") == "withdraw":
            self.stats.n_withdrawals += 1

        # --- Mem0 add (always, OR gated by cascade) ---
        # Cascade rule: skip Mem0 only when the graph absorbed the new
        # write as a pure near-duplicate ("update" action — same label,
        # low novelty, just shifts the existing node's SDR slightly).
        # First-write-in-topic ("spawn") and drift events
        # ("spawn_confused" / "withdraw") still hit Mem0, so retrieval
        # never loses an originally-novel fact.
        skipped_mem0 = False
        if self.config.cascade and gres.get("action") == "update":
            skipped_mem0 = True
        else:
            t0 = time.time()
            try:
                self.mem0.add(
                    [{"role": item.role, "content": item.text}],
                    user_id=self.user_id,
                    metadata={"pid": item.pid,
                              "label_str": item.label_str},
                )
                self.stats.n_mem0_calls += 1
            except Exception as e:
                msg = str(e)
                if "rate_limit" in msg.lower():
                    time.sleep(20)
                    try:
                        self.mem0.add(
                            [{"role": item.role, "content": item.text}],
                            user_id=self.user_id,
                            metadata={"pid": item.pid,
                                      "label_str": item.label_str},
                        )
                        self.stats.n_mem0_calls += 1
                    except Exception:
                        pass
            self.stats.mem0_seconds += time.time() - t0

        self.stats.n_writes += 1
        return {
            "graph_action": gres.get("action"),
            "drift_detected": is_drift,
            "supersedes": gres.get("supersedes"),
            "withdrew_supersedor": gres.get("withdrew_supersedor"),
            "revalidated_ancestor": gres.get("revalidated_ancestor"),
            "skipped_mem0": skipped_mem0,
        }

    # ---- read path ----

    def query(self, question: str, k: int = 5) -> dict:
        """Return Mem0's results plus optional graph annotations.

        Each result carries:
          - memory:        Mem0's extracted fact
          - pid:           original identifier
          - history_len:   length of supersession chain on this pid (1 = no drift)
          - superseded_by: node_id of any newer reading (None if current)
          - withdrawn_at:  step at which this reading was retracted (None if active)
        """
        try:
            res = self.mem0.search(query=question,
                                   filters={"user_id": self.user_id},
                                   limit=k)
        except Exception as e:
            return {"error": str(e), "results": []}

        items = res.get("results", res) if isinstance(res, dict) else res
        annotated = []
        for r in (items or []):
            meta = r.get("metadata") or {}
            pid = meta.get("pid", "")
            node_id = self.pid_to_node.get(pid)
            history_len = 1
            superseded_by = None
            withdrawn_at = None
            if node_id is not None and self.config.annotate_retrieval:
                lineage = self.graph.lineage(node_id)
                history_len = len(lineage)
                # If the head of the chain isn't this node, it's been superseded.
                head = self.graph.current_of(node_id)
                if head != node_id:
                    superseded_by = head
                node = self.graph.nodes.get(node_id)
                if node is not None:
                    withdrawn_at = node.withdrawn_at
            annotated.append({
                "memory": r.get("memory", ""),
                "pid": pid,
                "score": r.get("score"),
                "history_len": history_len,
                "superseded_by": superseded_by,
                "withdrawn_at": withdrawn_at,
            })
        return {"results": annotated}


# ────────────────────────────────────────────────────────────────────
#  Embedder + encoder setup
# ────────────────────────────────────────────────────────────────────

def load_embedder(model_name="sentence-transformers/all-MiniLM-L6-v2"):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("pip install sentence-transformers", file=sys.stderr)
        sys.exit(1)
    return SentenceTransformer(model_name)


def fit_encoder_on_corpus(embedder, texts: list[str], seed: int = 42):
    feats = embedder.encode(texts, convert_to_numpy=True,
                            normalize_embeddings=False,
                            show_progress_bar=False).astype(np.float32)
    enc = ContrastiveSDREncoder(
        input_dim=feats.shape[1],
        sdr_dim=2048,
        num_active=200,
        whiten_components=min(256, feats.shape[1] - 1),
        contrastive_lr=0.0,
        online_whitening=False,
        seed=seed,
    )
    enc.fit(feats)
    return enc


# ────────────────────────────────────────────────────────────────────
#  Scripted scenarios
# ────────────────────────────────────────────────────────────────────

SCRIPTED_SCENARIOS = {
    "verbatim_repetition": {
        "description": ("Same fact written verbatim 5 times — "
                        "the canonical 'cascade saves cost' case."),
        "items": [
            Item(text="The deployment region is us-east-1.",
                 label=1, label_str="region", pid=f"s0.{i+1}")
            for i in range(5)
        ],
        "queries": ["What is the deployment region?"],
        "expected": ("First 'spawn' adds to Mem0; the 4 verbatim "
                     "repeats classify as 'update' and skip Mem0. "
                     "Cascade should hit Mem0 1/5 times."),
    },
    "stable_fact": {
        "description": ("Three paraphrasings of the same fact (not "
                        "verbatim) — should classify as 'refine' "
                        "and STILL hit Mem0 because each adds nuance."),
        "items": [
            Item(text="The deployment region is us-east-1.",
                 label=1, label_str="region", pid="s1.1"),
            Item(text="Confirmed: us-east-1 is our deployment region.",
                 label=1, label_str="region", pid="s1.2"),
            Item(text="Region remains us-east-1 for production.",
                 label=1, label_str="region", pid="s1.3"),
        ],
        "queries": ["What is the deployment region?"],
        "expected": ("Paraphrases are NOT duplicates — Mem0 still "
                     "called 3/3 times. Cascade savings only kick in "
                     "for the verbatim case above."),
    },
    "contested_fact": {
        "description": "Three increasingly different decisions on retention.",
        "items": [
            Item(text="Log retention period is 30 days.",
                 label=10, label_str="retention=30", pid="s2.1"),
            Item(text="Log retention period changed to 90 days.",
                 label=11, label_str="retention=90", pid="s2.2"),
            Item(text="Log retention extended to 365 days.",
                 label=12, label_str="retention=365", pid="s2.3"),
        ],
        "queries": ["How long do we retain logs?"],
        "expected": "Two supersession events; lineage reveals all three readings.",
    },
    "reassertion_x5_x6_x5": {
        "description": "Flip then revert. Option A should retract the middle.",
        "items": [
            Item(text="Database backup window is 02:00 UTC.",
                 label=20, label_str="backup=02UTC", pid="s3.1"),
            Item(text="Database backup window moved from 02:00 UTC "
                      "to 14:00 UTC.",
                 label=21, label_str="backup=14UTC", pid="s3.2"),
            # The re-assertion deliberately shares vocabulary with t2
            # (mentions both 02:00 UTC and 14:00 UTC, the move) so its
            # SDR best-matches t2 — that's the trigger condition for
            # Option A's ancestor-walk to find t1 and withdraw the
            # t2→t1 edge.
            Item(text="Reverting the move from 02:00 UTC to 14:00 UTC; "
                      "backup window stays at 02:00 UTC.",
                 label=20, label_str="backup=02UTC", pid="s3.3"),
        ],
        "queries": ["What time is the database backup?"],
        "expected": "One spawn_confused, one withdraw; net state matches first reading.",
    },
    "spec_violation": {
        "description": "Spec stored with author=architect; PR with author=dev.",
        "items": [
            Item(text="Architecture decision: all services use gRPC for "
                      "inter-service communication.",
                 label=30, label_str="author=architect", pid="s4.spec"),
            Item(text="PR #1234: adds a REST endpoint between order-service "
                      "and inventory-service for order placement.",
                 label=31, label_str="author=dev", pid="s4.pr"),
        ],
        "queries": ["What's our inter-service communication pattern?"],
        "expected": "PR triggers drift on the spec node (label mismatch).",
    },
}


# ────────────────────────────────────────────────────────────────────
#  Real-data scenarios
# ────────────────────────────────────────────────────────────────────

def real_locomo_subset() -> dict:
    """Take one short LoCoMo conversation and the QA items, formatted
    as Items. Tiny by design — full eval is in mem0_comparison.py."""
    locomo_path = (SDR_BENCH / "experiments" / "locomo" / "locomo10.json")
    if not locomo_path.exists():
        return {"description": "LoCoMo not present; skipping",
                "items": [], "queries": [], "expected": ""}
    data = json.loads(locomo_path.read_text(encoding="utf-8"))
    sample = data[0]
    convo = sample["conversation"]
    items = []
    for k, v in convo.items():
        if not k.startswith("session_") or k.endswith("_date_time"):
            continue
        if not isinstance(v, list):
            continue
        for turn in v[:8]:  # cap per session for the demo
            text = turn.get("text") or ""
            dia_id = turn.get("dia_id", "")
            speaker = turn.get("speaker", "")
            if not text or not dia_id:
                continue
            items.append(Item(text=f"{speaker}: {text}",
                              label=hash(speaker) % 100,
                              label_str=speaker, pid=dia_id))
        if len(items) >= 24:
            break
    queries = []
    for qa in (sample.get("qa") or [])[:3]:
        if qa.get("question"):
            queries.append(qa["question"])
    return {
        "description": f"LoCoMo conversation (first ~24 turns of {sample.get('sample_id')})",
        "items": items,
        "queries": queries,
        "expected": "Most turns stable; speaker-label channel may show drift.",
    }


def real_k8s_revert_pairs(n: int = 3) -> dict:
    """Take the first N revert pairs we scraped; ingest both in
    chronological order with author as the label channel."""
    corpus = (SDR_BENCH / "experiments" / "pr_drift" / "data"
              / "pr_kubernetes_kubernetes_2024-01-01_2025-01-01.jsonl")
    if not corpus.exists():
        return {"description": "k8s revert corpus not present; skipping",
                "items": [], "queries": [], "expected": ""}
    pairs = []
    with corpus.open(encoding="utf-8") as fh:
        for line in fh:
            pairs.append(json.loads(line))
            if len(pairs) >= n:
                break
    items = []
    for p in pairs:
        for kind in ("original_pr", "revert_pr"):
            pr = p[kind]
            label_key = pr.get("author", "") + "/" + kind
            items.append(Item(
                text=f"{pr.get('author','')} opened PR #{pr['number']}: "
                     f"{pr.get('title','')}. {(pr.get('body') or '')[:400]}",
                label=hash(label_key) % 1000,
                label_str=label_key,
                pid=str(pr["number"]),
            ))
    items.sort(key=lambda it: it.pid)
    queries = [
        f"What's the latest decision on PR #{pairs[0]['original_pr']['number']}?",
    ]
    return {
        "description": f"{n} k8s revert pairs (original then revert each)",
        "items": items,
        "queries": queries,
        "expected": "Revert PRs trigger drift on their original; lineage shows both.",
    }


# ────────────────────────────────────────────────────────────────────
#  Scenario runner
# ────────────────────────────────────────────────────────────────────

def run_scenario(name: str, scenario: dict, embedder, encoder,
                 mem0_factory, cascade: bool,
                 mem0_anchor: bool = False) -> dict:
    if not scenario.get("items"):
        return {"name": name, "skipped": True}
    suffix = "cascade" if cascade else "always"
    if mem0_anchor:
        suffix += "_anchor"
    user_id = f"{name}_{suffix}"
    cfg = HybridConfig(cascade=cascade, annotate_retrieval=True,
                       mem0_anchor=mem0_anchor)
    hybrid = HybridMemory(embedder, encoder,
                          mem0_factory=mem0_factory,
                          config=cfg, user_id=user_id)

    write_log = []
    for item in scenario["items"]:
        res = hybrid.add(item)
        write_log.append({
            "pid": item.pid, "label": item.label_str,
            "graph_action": res["graph_action"],
            "drift": res["drift_detected"],
            "skipped_mem0": res["skipped_mem0"],
        })

    queries = []
    for q in scenario.get("queries", []):
        ans = hybrid.query(q, k=3)
        queries.append({"question": q, "answer": ans})

    return {
        "name": name,
        "description": scenario.get("description", ""),
        "expected": scenario.get("expected", ""),
        "writes": write_log,
        "queries": queries,
        "stats": {
            "n_writes": hybrid.stats.n_writes,
            "n_mem0_calls": hybrid.stats.n_mem0_calls,
            "mem0_skipped": hybrid.stats.n_writes - hybrid.stats.n_mem0_calls,
            "n_drift_events": hybrid.stats.n_drift_events,
            "n_withdrawals": hybrid.stats.n_withdrawals,
            "mem0_seconds": hybrid.stats.mem0_seconds,
            "graph_seconds": hybrid.stats.graph_seconds,
        },
    }


# ────────────────────────────────────────────────────────────────────
#  Reporting
# ────────────────────────────────────────────────────────────────────

def render_console_report(results: list[dict]):
    print("\n" + "=" * 76)
    print(f"{'Scenario':<28}{'Mode':<10}{'Writes':>8}{'Mem0':>8}{'Drift':>8}{'With.':>8}")
    print("=" * 76)
    for r in results:
        if r.get("skipped"):
            continue
        mode = "cascade" if "cascade" in r["name"] else "always"
        base_name = r["name"].rsplit("_", 1)[0]
        s = r["stats"]
        print(f"{base_name:<28}{mode:<10}"
              f"{s['n_writes']:>8}{s['n_mem0_calls']:>8}"
              f"{s['n_drift_events']:>8}{s['n_withdrawals']:>8}")
    print("=" * 76)
    print("Mode 'always' = Mem0 called on every write.")
    print("Mode 'cascade' = Mem0 called only on graph 'update' actions.")
    print()


def render_query_report(results: list[dict]):
    """Per-scenario query results with graph-side annotations.

    For each query: print Mem0's top result(s) plus the graph's
    annotation. The annotation flags when Mem0's answer hides a
    superseded reading or a withdrawn one — the value-add over Mem0
    used alone.
    """
    shown = False
    for r in results:
        if r.get("skipped") or "always" in r["name"]:
            continue  # only show queries from the cascade run; queries
                      # are deterministic vs. mode for our setup
        queries = r.get("queries") or []
        if not queries:
            continue
        if not shown:
            print("\n" + "─" * 76)
            print("RETRIEVAL with graph annotations (Mem0 result + lineage info)")
            print("─" * 76)
            shown = True
        print(f"\n[{r['name'].rsplit('_', 1)[0]}]")
        for q in queries:
            print(f"  Q: {q['question']}")
            ans = q.get("answer", {}) or {}
            for hit in (ans.get("results") or [])[:3]:
                pid = hit.get("pid", "?")
                hl = hit.get("history_len", 1)
                sb = hit.get("superseded_by")
                wa = hit.get("withdrawn_at")
                memory = (hit.get("memory") or "").replace("\n", " ")
                if len(memory) > 80:
                    memory = memory[:77] + "..."
                tag_parts = []
                if hl > 1:
                    tag_parts.append(f"history={hl}")
                if sb is not None:
                    tag_parts.append(f"superseded_by_node={sb}")
                if wa is not None:
                    tag_parts.append(f"withdrawn_at={wa}")
                tag = (" [" + ", ".join(tag_parts) + "]") if tag_parts else ""
                print(f"    - pid={pid}{tag}")
                print(f"      mem0: {memory}")
            if not (ans.get("results") or []):
                err = ans.get("error", "(no results)")
                print(f"    {err}")
    if shown:
        print()


def main(args):
    print("Loading embedder + fitting encoder on combined corpus...",
          flush=True)
    embedder = load_embedder()

    # Fit the encoder on a representative mix so that scripted texts
    # share the same embedding space as the real data.
    fitting_texts = [it.text for sc in SCRIPTED_SCENARIOS.values()
                     for it in sc["items"]]
    if not args.no_real:
        loc = real_locomo_subset()
        k8s = real_k8s_revert_pairs(n=args.k8s_pairs)
        fitting_texts += [it.text for it in loc["items"]]
        fitting_texts += [it.text for it in k8s["items"]]
    print(f"  fitting on {len(fitting_texts)} texts...", flush=True)
    encoder = fit_encoder_on_corpus(embedder, fitting_texts)

    def mem0_factory(user_id: str):
        return fresh_mem0(user_id, args.llm_model,
                          "sentence-transformers/all-MiniLM-L6-v2")

    scenarios = list(SCRIPTED_SCENARIOS.items())
    if not args.no_real:
        scenarios.append(("real_locomo", loc))
        scenarios.append(("real_k8s_reverts", k8s))

    cascade_modes = [False] if args.no_cascade else [False, True]
    anchor_modes = [True] if args.mem0_anchor else [False]

    all_results = []
    for cascade in cascade_modes:
        for anchor in anchor_modes:
            for name, scenario in scenarios:
                suffix = "cascade" if cascade else "always"
                if anchor:
                    suffix += "_anchor"
                full_name = f"{name}_{suffix}"
                print(f"\n━━━ {full_name} ━━━", flush=True)
                print(f"  {scenario.get('description','')}", flush=True)
                r = run_scenario(name, scenario, embedder, encoder,
                                 mem0_factory, cascade=cascade,
                                 mem0_anchor=anchor)
                r["name"] = full_name
                all_results.append(r)
            if not r.get("skipped"):
                s = r["stats"]
                print(f"  writes={s['n_writes']}  "
                      f"mem0_calls={s['n_mem0_calls']}  "
                      f"drift={s['n_drift_events']}  "
                      f"withdrew={s['n_withdrawals']}",
                      flush=True)

    render_console_report(all_results)
    render_query_report(all_results)

    out = HERE / "hybrid_demo_results.json"
    out.write_text(json.dumps(all_results, indent=2, default=str),
                   encoding="utf-8")
    print(f"\nFull results -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-real", action="store_true",
                    help="Skip real-data scenarios (no LoCoMo / k8s).")
    ap.add_argument("--no-cascade", action="store_true",
                    help="Skip cascade-mode comparison; just run always-on.")
    ap.add_argument("--llm-model", default="gpt-4o-mini",
                    dest="llm_model")
    ap.add_argument("--k8s-pairs", type=int, default=3, dest="k8s_pairs",
                    help="How many k8s revert pairs to ingest.")
    ap.add_argument("--mem0-anchor", action="store_true",
                    dest="mem0_anchor",
                    help="Enable Mem0-anchored drift mode (extra Mem0 "
                         "search per write to choose the drift anchor).")
    main(ap.parse_args())
