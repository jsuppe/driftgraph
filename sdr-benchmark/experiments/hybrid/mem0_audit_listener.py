#!/usr/bin/env python3
"""
Mem0 audit-ledger listener.

Wraps Mem0 such that every event Mem0 emits (ADD / UPDATE / DELETE /
NOOP) is mirrored as structural state in an SDR graph:

  ADD     -> spawn a new graph node, record (mem0_id, node_id) bridge
  UPDATE  -> spawn a new graph node, supersedes-edge it to the old
             graph node that previously owned this mem0_id
  DELETE  -> mark the graph node as withdrawn_at the current step
  NOOP    -> nothing (Mem0 considered the input redundant)

The graph node stores the original memory text (when ``store_text=True``,
the default) so a later ``query_with_lineage()`` call can return both
the *current* fact via Mem0 and the *historical* readings via the
graph's supersession chain — feeding that history into an LLM's
context so it can decide whether prior versions are relevant to its
current generation.

Source / provenance becomes pure metadata on the node (passed via the
``metadata`` kwarg to ``add()``); it does NOT participate in the drift
decision. The drift signal here is whatever Mem0's LLM emits as
UPDATE/DELETE — we just structurally preserve it.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
SDR_BENCH = HERE.parent.parent
sys.path.insert(0, str(SDR_BENCH))
sys.path.insert(0, str(HERE))  # for nli_predictor sibling import

from encoder import ContrastiveSDREncoder        # noqa: E402
from graph_memory import SDRGraphMemory          # noqa: E402

# Local import — same package
from nli_predictor import NLIPredictor, OllamaJudge   # noqa: E402

try:
    from mem0 import Memory as _Mem0Memory
    _HAS_MEM0 = True
except ImportError:
    _Mem0Memory = None
    _HAS_MEM0 = False

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None  # type: ignore


# ────────────────────────────────────────────────────────────────────
#  Listener
# ────────────────────────────────────────────────────────────────────

class Mem0AuditListener:
    """Mirrors Mem0's event stream into an SDR graph as a permanent
    structural ledger. Mem0 stays the current-state surface; the graph
    becomes the how-it-got-here surface."""

    def __init__(self, mem0, graph: SDRGraphMemory, embedder,
                 encoder: ContrastiveSDREncoder, user_id: str,
                 store_text: bool = True,
                 nli: Optional[NLIPredictor] = None,
                 nli_contradiction_threshold: float = 0.5,
                 sdr_anchor_threshold: float = 0.15,
                 anchor_topk: int = 3,
                 debug: bool = False):
        """If ``nli`` is provided, the listener detects supersession
        itself by SDR-similarity + NLI contradiction check (rather
        than waiting for Mem0 to emit UPDATE/DELETE — empirically
        unreliable). When NLI fires, the new node is spawned with a
        ``supersedes`` edge to the matched anchor, capturing history.

        ``anchor_topk`` controls how many SDR-nearest candidates we
        run NLI against (we pick the highest contradiction prob).

        ``sdr_anchor_threshold`` is the minimum SDR overlap (fraction
        of the new sdr's bits also active in the candidate) required
        before we invoke NLI. Random pair overlap with 200 active
        bits out of 2048 is ~0.097, so the threshold must be set
        above that to filter for actual topic similarity. Default
        0.15 is above the random baseline; tune higher for stricter
        precision, lower for higher recall."""
        self.mem0 = mem0
        self.graph = graph
        self.embedder = embedder
        self.encoder = encoder
        self.user_id = user_id
        self.store_text = store_text
        self.nli = nli
        self.nli_contradiction_threshold = nli_contradiction_threshold
        self.sdr_anchor_threshold = sdr_anchor_threshold
        self.anchor_topk = anchor_topk
        self.debug = debug

        # Bridge: Mem0's opaque memory_id -> our graph node_id. Updated
        # on every ADD and UPDATE so the mapping always points at the
        # current head of the supersession chain for that mem0_id.
        self.mem0_id_to_node: dict[str, int] = {}

        # Cumulative event counters useful for the validation report.
        self.stats = {
            "n_add_events": 0,
            "n_update_events": 0,
            "n_delete_events": 0,
            "n_noop_events": 0,
            "n_unknown_events": 0,
            "n_mem0_calls": 0,
            "n_supersedes_edges": 0,
            # SDR + NLI trigger
            "n_nli_checks": 0,
            "n_nli_contradictions": 0,
            "n_sdr_triggered_supersessions": 0,
        }

    # ------------------------------------------------------------------

    def _encode(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        feat = self.embedder.encode(
            [text], convert_to_numpy=True, normalize_embeddings=False,
            show_progress_bar=False,
        ).astype(np.float32)[0]
        sdr = self.encoder.encode(feat)
        return sdr, feat

    def _spawn_node(self, sdr, feat, text: str):
        """Create a new graph node, optionally with the source text."""
        node = self.graph._create_node(sdr, label=None, raw_feature=feat)
        if self.store_text:
            node.text = text
        return node

    def _find_supersession_anchor(self, sdr, text: str
                                  ) -> tuple[Optional[int], Optional[float]]:
        """SDR-similarity gate + NLI contradiction check.

        Returns (anchor_node_id, contradiction_probability) when an
        existing node is found that the new text contradicts. Returns
        (None, None) when no candidate is similar enough or NLI says
        the candidate doesn't contradict.

        When ``self.nli`` is None (no NLI model available), returns
        (None, None) — no SDR-only supersession by default, because
        bare SDR overlap fires on agreeing content too. Callers can
        override by passing a sentinel NLI predictor that always
        returns 1.0 contradiction probability.
        """
        if self.nli is None:
            return None, None
        candidates = self.graph._find_nearest(sdr, k=self.anchor_topk)
        if not candidates:
            if self.debug:
                print(f"    [debug] no SDR candidates", flush=True)
            return None, None
        best_anchor = None
        best_contradiction = 0.0
        for cand_id, cand_score in candidates:
            if cand_score < self.sdr_anchor_threshold:
                if self.debug:
                    print(f"    [debug] cand {cand_id} score={cand_score:.3f}"
                          f" below threshold {self.sdr_anchor_threshold}",
                          flush=True)
                continue
            cand_node = self.graph.nodes.get(cand_id)
            if cand_node is None:
                continue
            cand_text = getattr(cand_node, "text", None)
            if not cand_text:
                # No text on candidate -> can't run NLI. Skip.
                continue
            scores = self.nli.predict(premise=cand_text, hypothesis=text)
            contradiction = scores["contradiction"]
            self.stats["n_nli_checks"] += 1
            if self.debug:
                print(f"    [debug] cand {cand_id} sdr={cand_score:.3f}"
                      f" nli={scores}", flush=True)
            if contradiction > best_contradiction:
                best_contradiction = contradiction
                best_anchor = cand_id
        if (best_anchor is not None
                and best_contradiction >= self.nli_contradiction_threshold):
            self.stats["n_nli_contradictions"] += 1
            return best_anchor, best_contradiction
        return None, None

    def _supersedes(self, new_node_id: int, old_node_id: int):
        self.graph.timestep += 1
        self.graph.supersedes_graph.add_edge(
            new_node_id, old_node_id,
            kind="supersedes",
            at_step=self.graph.timestep,
            withdrawn=False,
        )
        self.stats["n_supersedes_edges"] += 1

    # ------------------------------------------------------------------
    #  Write path
    # ------------------------------------------------------------------

    def add(self, messages, metadata: Optional[dict] = None) -> dict:
        """Forward a write to Mem0; mirror every emitted event into the
        graph. Returns ``{mem0: <mem0's raw response>, ledger: [...]}``
        where ``ledger`` is the structured list of graph mutations."""
        try:
            mem0_result = self.mem0.add(
                messages, user_id=self.user_id,
                metadata=metadata or {},
            )
            self.stats["n_mem0_calls"] += 1
        except Exception as e:
            return {"mem0_error": str(e), "ledger": []}

        events = self._unpack_events(mem0_result)
        ledger: list[dict] = []
        for r in events:
            ev = (r.get("event") or "").upper() if isinstance(r, dict) else ""
            mid = r.get("id") if isinstance(r, dict) else None
            text = (r.get("memory") if isinstance(r, dict) else None) or ""

            if ev == "ADD":
                if not text:
                    continue
                sdr, feat = self._encode(text)

                # Find SDR candidates BEFORE spawning the new node so
                # the new node isn't its own nearest neighbour.
                anchor_node_id, nli_contradiction = self._find_supersession_anchor(
                    sdr, text)

                node = self._spawn_node(sdr, feat, text)
                if mid:
                    self.mem0_id_to_node[mid] = node.node_id
                self.stats["n_add_events"] += 1

                if anchor_node_id is not None:
                    self._supersedes(node.node_id, anchor_node_id)
                    self.stats["n_sdr_triggered_supersessions"] += 1
                    ledger.append({
                        "event": "ADD+SDR_SUPERSEDES",
                        "node_id": node.node_id,
                        "mem0_id": mid,
                        "supersedes_node_id": anchor_node_id,
                        "nli_contradiction": nli_contradiction,
                        "text": text,
                    })
                else:
                    ledger.append({"event": "ADD", "node_id": node.node_id,
                                   "mem0_id": mid, "text": text})

            elif ev == "UPDATE":
                if not text:
                    continue
                old_node_id = self.mem0_id_to_node.get(mid) if mid else None
                sdr, feat = self._encode(text)
                node = self._spawn_node(sdr, feat, text)
                if old_node_id is not None:
                    self._supersedes(node.node_id, old_node_id)
                if mid:
                    self.mem0_id_to_node[mid] = node.node_id
                self.stats["n_update_events"] += 1
                ledger.append({
                    "event": "UPDATE",
                    "node_id": node.node_id,
                    "mem0_id": mid,
                    "supersedes_node_id": old_node_id,
                    "text": text,
                })

            elif ev == "DELETE":
                old_node_id = self.mem0_id_to_node.pop(mid, None) if mid else None
                if old_node_id is not None:
                    n = self.graph.nodes.get(old_node_id)
                    if n is not None:
                        n.withdrawn_at = self.graph.timestep
                self.stats["n_delete_events"] += 1
                ledger.append({"event": "DELETE",
                               "node_id": old_node_id, "mem0_id": mid})

            elif ev == "NOOP":
                self.stats["n_noop_events"] += 1
                ledger.append({"event": "NOOP", "mem0_id": mid})
            else:
                self.stats["n_unknown_events"] += 1
                ledger.append({"event": ev or "(none)", "mem0_id": mid})

        return {"mem0": mem0_result, "ledger": ledger}

    @staticmethod
    def _unpack_events(mem0_result):
        if not mem0_result:
            return []
        if isinstance(mem0_result, dict):
            return mem0_result.get("results", [])
        if isinstance(mem0_result, list):
            return mem0_result
        return []

    # ------------------------------------------------------------------
    #  Read path
    # ------------------------------------------------------------------

    def query_with_lineage(self, question: str, k: int = 5) -> dict:
        """Mem0 returns the current top-k facts; we annotate each with
        the supersession chain (text + timestamps) walked from its
        graph node. Drop into an LLM context to surface contested
        history alongside current state."""
        try:
            # Mem0 2.x signature.
            res = self.mem0.search(
                query=question,
                filters={"user_id": self.user_id},
                limit=k,
            )
        except Exception as e:
            return {"error": str(e), "results": []}

        items = res.get("results", res) if isinstance(res, dict) else res
        enriched = []
        for r in (items or []):
            if not isinstance(r, dict):
                continue
            mid = r.get("id", "")
            current_text = r.get("memory", "") or ""
            score = r.get("score")

            node_id = self.mem0_id_to_node.get(mid)
            history = []
            is_contested = False
            if node_id is not None:
                chain = self.graph.lineage(node_id)
                for nid in chain[1:]:  # skip the head; that's "current"
                    node = self.graph.nodes.get(nid)
                    if node is None:
                        continue
                    history.append({
                        "node_id": nid,
                        "text": getattr(node, "text", None),
                        "superseded_after_step": node.last_hit_at,
                        "withdrawn": node.withdrawn_at is not None,
                    })
                is_contested = len(history) > 0

            enriched.append({
                "current": current_text,
                "current_id": mid,
                "score": score,
                "history": history,
                "is_contested": is_contested,
                "graph_node_id": node_id,
            })
        return {"results": enriched}


# ────────────────────────────────────────────────────────────────────
#  Convenience constructor for selftest / scripts
# ────────────────────────────────────────────────────────────────────

def build_default_stack(
    user_id: str = "default",
    llm_model: str = "gpt-4o-mini",
    embedder_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    encoder_warmup_texts: Optional[list[str]] = None,
    store_text: bool = True,
    use_nli: bool = True,
    nli_model: str = "cross-encoder/nli-deberta-v3-base",
    nli_contradiction_threshold: float = 0.5,
    judge_kind: str = "nli",  # "nli" | "ollama"
    ollama_model: str = "llama3.1:8b",
    ollama_endpoint: str = "http://localhost:11434",
) -> Mem0AuditListener:
    """Build a fully-wired listener (Mem0 + graph + encoder + embedder).

    Caller-friendly: hides the boilerplate of fitting the SDR encoder
    on a warmup corpus and configuring Mem0 with a fresh local Qdrant
    directory. ``encoder_warmup_texts`` defaults to a small
    representative-style bag so SDR similarity is sensible from the
    first write."""
    if not _HAS_MEM0:
        raise RuntimeError("pip install mem0ai")
    if SentenceTransformer is None:
        raise RuntimeError("pip install sentence-transformers")
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not set")

    embedder = SentenceTransformer(embedder_model)

    qdrant_path = Path(tempfile.gettempdir()) / f"audit_{uuid.uuid4().hex[:8]}"
    cfg = {
        "llm": {"provider": "openai", "config": {"model": llm_model}},
        "embedder": {"provider": "huggingface",
                     "config": {"model": embedder_model}},
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": f"audit_{user_id}",
                "path": str(qdrant_path),
                "embedding_model_dims": 384,
            },
        },
    }
    mem0 = _Mem0Memory.from_config(cfg)

    warmup = encoder_warmup_texts or [
        "the user prefers dark mode",
        "the user prefers light mode",
        "the user lives in San Francisco",
        "the deployment region is us-east-1",
        "the deployment region is eu-west-2",
        "log retention is 30 days",
        "log retention is 90 days",
        "feature flag enabled in production",
        "feature flag disabled in production",
        "user uses Chrome as their browser",
        "user switched to Firefox",
    ]
    feats = embedder.encode(
        warmup, convert_to_numpy=True, normalize_embeddings=False,
        show_progress_bar=False,
    ).astype(np.float32)
    encoder = ContrastiveSDREncoder(
        input_dim=feats.shape[1], sdr_dim=2048,
        num_active=200,
        whiten_components=min(256, feats.shape[1] - 1),
        contrastive_lr=0.0, online_whitening=False, seed=42,
    )
    encoder.fit(feats)

    graph = SDRGraphMemory(
        sdr_dim=2048, match_threshold=0.05, novelty_threshold=0.30,
        max_neighbors=10, learning_rate=0.005, spawn_connect_k=5,
        confusion_penalty=0.05,
        prune_after=10**9, prune_min_hits=1, seed=42,
        enable_withdrawal=True,
    )

    if not use_nli:
        verifier = None
    elif judge_kind == "ollama":
        verifier = OllamaJudge(model=ollama_model, endpoint=ollama_endpoint)
    else:
        verifier = NLIPredictor(model_name=nli_model)
    return Mem0AuditListener(
        mem0=mem0, graph=graph,
        embedder=embedder, encoder=encoder,
        user_id=user_id, store_text=store_text,
        nli=verifier,
        nli_contradiction_threshold=nli_contradiction_threshold,
    )


# ────────────────────────────────────────────────────────────────────
#  Selftest
# ────────────────────────────────────────────────────────────────────

def selftest():
    """Walk through a scripted preference-update conversation and
    verify the audit ledger captures Mem0's events as graph topology
    with retrievable history."""
    print("Building listener (this loads SDR encoder + NLI on first use)...",
          flush=True)
    listener = build_default_stack(user_id="selftest")
    listener.debug = True  # show SDR scores + NLI probabilities
    print("[1] add: 'I prefer dark mode' (expect ADD)", flush=True)
    r1 = listener.add(
        [{"role": "user", "content": "I prefer dark mode."}],
    )
    print(f"  ledger: {r1['ledger']}", flush=True)

    print("[2] add: 'Actually, switch me to light mode' "
          "(may emit UPDATE)", flush=True)
    r2 = listener.add(
        [{"role": "user", "content":
          "Actually, switch me to light mode now."}],
    )
    print(f"  ledger: {r2['ledger']}", flush=True)

    print("[3] add: 'Going back to dark mode' (may UPDATE again)",
          flush=True)
    r3 = listener.add(
        [{"role": "user", "content":
          "Going back to dark mode, the light mode hurt my eyes."}],
    )
    print(f"  ledger: {r3['ledger']}", flush=True)

    print("\n[query] What's the user's display preference?", flush=True)
    q = listener.query_with_lineage(
        "What is the user's preferred display mode?", k=5)
    for hit in q["results"]:
        print(f"  current: {hit['current']!r}", flush=True)
        print(f"    contested={hit['is_contested']}, "
              f"history_length={len(hit['history'])}", flush=True)
        for h in hit["history"]:
            print(f"    - prior: {h['text']!r}", flush=True)

    print(f"\nstats: {listener.stats}", flush=True)


if __name__ == "__main__":
    selftest()
