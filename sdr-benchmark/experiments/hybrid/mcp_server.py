#!/usr/bin/env python3
"""
MCP server wrapping HybridMemory (Mem0 + SDR drift-graph).

Exposes the hybrid layer as an MCP server speaking JSON-RPC over
stdio, callable from Claude Desktop, Cursor, or any MCP-aware agent.

Tools
-----
- add(text, label, pid?, role?, metadata?)
    Ingest a new memory. Returns the graph action and any drift /
    withdrawal signal — so the calling agent can decide whether to
    surface a contradiction warning.

- query(question, k=5)
    Mem0 retrieval annotated with per-result lineage info:
    history_len, superseded_by, withdrawn_at. The agent can choose
    to display only current memories, or include the lineage chain
    in its response.

- lineage(pid)
    Walk the supersession chain forward (newest → oldest) starting
    from this pid. Returns a list of {pid, label_str, withdrawn_at}.

- current_of(pid)
    Walk supersession edges to the current head of this topic. Use
    when you want "the most recent reading" rather than "what was
    written under this pid."

- stats()
    Counters on writes / Mem0 calls / drift events / withdrawals
    (and time spent in each).

Usage
-----
Run as a Claude Desktop MCP server by adding to claude_desktop_config.json:

  {
    "mcpServers": {
      "hybrid-memory": {
        "command": "python",
        "args": ["<absolute path to this file>"],
        "env": {
          "OPENAI_API_KEY": "sk-...",
          "HYBRID_USER_ID": "default",
          "HYBRID_LLM_MODEL": "gpt-4o-mini"
        }
      }
    }
  }

Or run standalone for the sanity-check loop at the bottom of the
file (see `python mcp_server.py --selftest`).
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
SDR_BENCH = HERE.parent.parent
sys.path.insert(0, str(SDR_BENCH))

from encoder import ContrastiveSDREncoder    # noqa: E402
from graph_memory import SDRGraphMemory      # noqa: E402

# Optional dependency — Mem0 is required for the retrieval path. The
# server still loads if Mem0 is missing; query/add will raise.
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

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:
    FastMCP = None  # type: ignore


# ────────────────────────────────────────────────────────────────────
#  Server state — instantiated once on stdio handshake
# ────────────────────────────────────────────────────────────────────

class HybridServerState:
    def __init__(self):
        if SentenceTransformer is None:
            raise RuntimeError(
                "pip install sentence-transformers (required for embedder)")
        if not _HAS_MEM0:
            raise RuntimeError(
                "pip install mem0ai (required for retrieval path)")
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError(
                "OPENAI_API_KEY env var must be set for Mem0's LLM extraction")

        self.user_id = os.environ.get("HYBRID_USER_ID", "default")
        self.llm_model = os.environ.get("HYBRID_LLM_MODEL", "gpt-4o-mini")
        self.embedder_model = os.environ.get(
            "HYBRID_EMBEDDER", "sentence-transformers/all-MiniLM-L6-v2")
        # Opt-in: query Mem0 for the nearest existing memory at write
        # time and use that as the drift-detection anchor (instead of
        # the SDR-graph's own _find_nearest). Adds one extra Mem0
        # search per write but improves correct-target precision when
        # many same-subsystem nodes are present.
        self.mem0_anchor = os.environ.get(
            "HYBRID_MEM0_ANCHOR", "false").lower() in ("1", "true", "yes")

        self.embedder = SentenceTransformer(self.embedder_model)
        # Encoder isn't fitted up front — first add() will fit on a
        # tiny synthetic warmup so SDRs are stable from the start.
        self.encoder: Optional[ContrastiveSDREncoder] = None
        self.encoder_fitted = False

        self.mem0 = _build_mem0(self.user_id, self.llm_model,
                                self.embedder_model)
        self.graph = SDRGraphMemory(
            sdr_dim=2048, match_threshold=0.05, novelty_threshold=0.30,
            max_neighbors=10, learning_rate=0.005, spawn_connect_k=5,
            confusion_penalty=0.05,
            prune_after=10**9, prune_min_hits=1, seed=42,
            enable_withdrawal=True,
        )

        self.pid_to_node: dict[str, int] = {}
        self.pid_to_label: dict[str, str] = {}
        self._stats = {
            "n_writes": 0, "n_mem0_calls": 0,
            "n_drift_events": 0, "n_withdrawals": 0,
        }
        self._label_map: dict[str, int] = {}

    def _label_for(self, label_str: Optional[str]) -> Optional[int]:
        if not label_str:
            return None
        return self._label_map.setdefault(label_str, len(self._label_map))

    def _ensure_encoder(self, sample_text: str):
        """Lazy-fit encoder on the first write. We use a small bag of
        diverse warmup phrases plus the user's first text so the PCA
        whitening has a sensible basis. Refitting later would
        invalidate prior SDRs, so we fit once."""
        if self.encoder_fitted:
            return
        warmup = [
            "the deployment region is us-east-1",
            "log retention period is 30 days",
            "database backup window scheduled at 02:00 UTC",
            "service uses gRPC for inter-service communication",
            "PR adds a REST endpoint between two services",
            "user prefers dark mode",
            "user prefers light mode",
            "feature toggle is enabled in production",
            "feature toggle is disabled in production",
            "deployment cadence is weekly on Tuesday",
            "deployment cadence is daily",
            sample_text,
        ]
        feats = self.embedder.encode(
            warmup, convert_to_numpy=True, normalize_embeddings=False,
            show_progress_bar=False).astype(np.float32)
        self.encoder = ContrastiveSDREncoder(
            input_dim=feats.shape[1], sdr_dim=2048, num_active=200,
            whiten_components=min(256, feats.shape[1] - 1),
            contrastive_lr=0.0, online_whitening=False, seed=42,
        )
        self.encoder.fit(feats)
        self.encoder_fitted = True


def _build_mem0(user_id: str, llm_model: str, embedder_model: str):
    """One Mem0 instance per server lifetime. Persists in a temp
    qdrant directory so multiple server processes don't collide."""
    qdrant_path = Path(tempfile.gettempdir()) / f"mcp_hybrid_{uuid.uuid4().hex[:8]}"
    config = {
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
    return _Mem0Memory.from_config(config)


# ────────────────────────────────────────────────────────────────────
#  Tool implementations (called by the MCP wiring below or by selftest)
# ────────────────────────────────────────────────────────────────────

def _mcp_mem0_anchor(state: HybridServerState, text: str) -> int | None:
    """Same logic as HybridMemory._mem0_anchor — query Mem0 for the
    nearest memory and resolve to a graph node. Returns None on miss."""
    try:
        res = state.mem0.search(
            query=text,
            filters={"user_id": state.user_id},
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
    return state.pid_to_node.get(pid)


def tool_add(state: HybridServerState, text: str, label: str = "",
             pid: str = "", role: str = "user",
             metadata: Optional[dict] = None) -> dict:
    """Ingest a new memory. Returns the graph's drift verdict."""
    pid = pid or f"auto-{uuid.uuid4().hex[:8]}"
    state._ensure_encoder(text)
    feat = state.embedder.encode(
        [text], convert_to_numpy=True, normalize_embeddings=False,
        show_progress_bar=False).astype(np.float32)[0]
    sdr = state.encoder.encode(feat)  # type: ignore[union-attr]
    label_id = state._label_for(label or None)

    # Opt-in: Mem0-anchored drift pre-check.
    gres = None
    if state.mem0_anchor:
        anchor = _mcp_mem0_anchor(state, text)
        if anchor is not None:
            anchor_node = state.graph.nodes.get(anchor)
            if (anchor_node is not None
                    and anchor_node.label is not None
                    and label_id is not None
                    and anchor_node.label != label_id):
                gres = state.graph.spawn_with_supersession(
                    sdr, label=label_id,
                    supersede_node_id=anchor,
                    raw_feature=feat)
    if gres is None:
        gres = state.graph.learn(sdr, label=label_id, raw_feature=feat)

    if gres.get("action") == "withdraw" and \
            gres.get("revalidated_ancestor") is not None:
        state.pid_to_node[pid] = gres["revalidated_ancestor"]
    else:
        best = state.graph._find_nearest(sdr, k=1)
        if best:
            state.pid_to_node[pid] = best[0][0]
    state.pid_to_label[pid] = label

    is_drift = gres.get("action") in ("spawn_confused", "withdraw")
    if is_drift:
        state._stats["n_drift_events"] += 1
    if gres.get("action") == "withdraw":
        state._stats["n_withdrawals"] += 1

    md = dict(metadata or {})
    md.setdefault("pid", pid)
    if label:
        md.setdefault("label", label)
    try:
        state.mem0.add(
            [{"role": role, "content": text}],
            user_id=state.user_id,
            metadata=md,
        )
        state._stats["n_mem0_calls"] += 1
    except Exception as e:
        # Don't crash the agent's call on a Mem0 hiccup; surface in result.
        return {
            "pid": pid, "graph_action": gres.get("action"),
            "drift_detected": is_drift,
            "withdrew_supersedor": gres.get("withdrew_supersedor"),
            "revalidated_ancestor": gres.get("revalidated_ancestor"),
            "supersedes": gres.get("supersedes"),
            "mem0_error": str(e),
        }
    state._stats["n_writes"] += 1

    return {
        "pid": pid,
        "graph_action": gres.get("action"),
        "drift_detected": is_drift,
        "withdrew_supersedor": gres.get("withdrew_supersedor"),
        "revalidated_ancestor": gres.get("revalidated_ancestor"),
        "supersedes": gres.get("supersedes"),
    }


def tool_query(state: HybridServerState, question: str, k: int = 5) -> dict:
    try:
        res = state.mem0.search(
            query=question,
            filters={"user_id": state.user_id}, limit=k,
        )
    except Exception as e:
        return {"error": str(e), "results": []}
    items = res.get("results", res) if isinstance(res, dict) else res
    out = []
    for r in (items or []):
        meta = r.get("metadata") or {}
        pid = meta.get("pid", "")
        node_id = state.pid_to_node.get(pid)
        history_len = 1
        superseded_by = None
        withdrawn_at = None
        if node_id is not None:
            lineage = state.graph.lineage(node_id)
            history_len = len(lineage)
            head = state.graph.current_of(node_id)
            if head != node_id:
                superseded_by = head
            node = state.graph.nodes.get(node_id)
            if node is not None:
                withdrawn_at = node.withdrawn_at
        out.append({
            "memory": r.get("memory", ""),
            "pid": pid,
            "score": r.get("score"),
            "history_len": history_len,
            "superseded_by_node": superseded_by,
            "withdrawn_at": withdrawn_at,
        })
    return {"results": out}


def tool_lineage(state: HybridServerState, pid: str) -> dict:
    node_id = state.pid_to_node.get(pid)
    if node_id is None:
        return {"error": f"pid {pid} not found", "chain": []}
    chain_node_ids = state.graph.lineage(node_id)
    chain = []
    for nid in chain_node_ids:
        node = state.graph.nodes.get(nid)
        if node is None:
            continue
        # reverse lookup pid for this node (may be many pids per node)
        pids_here = [p for p, n in state.pid_to_node.items() if n == nid]
        chain.append({
            "node_id": nid,
            "pids": pids_here,
            "withdrawn_at": node.withdrawn_at,
        })
    return {"chain": chain}


def tool_current_of(state: HybridServerState, pid: str) -> dict:
    node_id = state.pid_to_node.get(pid)
    if node_id is None:
        return {"error": f"pid {pid} not found"}
    head_node = state.graph.current_of(node_id)
    head_pids = [p for p, n in state.pid_to_node.items() if n == head_node]
    return {"node_id": head_node, "pids": head_pids}


def tool_stats(state: HybridServerState) -> dict:
    return {
        **state._stats,
        "graph_nodes": state.graph.num_nodes,
        "supersedes_edges": state.graph.supersedes_graph.number_of_edges(),
    }


# ────────────────────────────────────────────────────────────────────
#  MCP server wiring (FastMCP — JSON-RPC over stdio)
# ────────────────────────────────────────────────────────────────────

def _make_mcp_server(state: HybridServerState):
    if FastMCP is None:
        raise RuntimeError("pip install mcp (Python MCP SDK)")

    server = FastMCP("hybrid-memory")

    @server.tool()
    def add(text: str, label: str = "", pid: str = "",
            role: str = "user", metadata: Optional[dict] = None) -> dict:
        """Ingest a memory. Returns graph's drift verdict (drift_detected,
        graph_action, supersedes, withdrew_supersedor)."""
        return tool_add(state, text, label, pid, role, metadata)

    @server.tool()
    def query(question: str, k: int = 5) -> dict:
        """Retrieve memories with graph-side annotations:
        history_len, superseded_by_node, withdrawn_at."""
        return tool_query(state, question, k)

    @server.tool()
    def lineage(pid: str) -> dict:
        """Walk the supersession chain forward from this pid (newest → oldest)."""
        return tool_lineage(state, pid)

    @server.tool()
    def current_of(pid: str) -> dict:
        """Resolve a pid to the current head of its supersession chain."""
        return tool_current_of(state, pid)

    @server.tool()
    def stats() -> dict:
        """Cumulative counters: writes, mem0 calls, drift events, withdrawals."""
        return tool_stats(state)

    return server


# ────────────────────────────────────────────────────────────────────
#  Selftest — exercises tools without running the MCP transport
# ────────────────────────────────────────────────────────────────────

def selftest():
    print("Initializing HybridServerState...", flush=True)
    state = HybridServerState()
    print("[1] add (spawn)", flush=True)
    print(" ", tool_add(state, "Deployment region is us-east-1.",
                        label="region", pid="t1"))
    print("[2] add (spawn_confused)", flush=True)
    print(" ", tool_add(state, "Switching deployment region to eu-west-2.",
                        label="region-eu", pid="t2"))
    print("[3] add (potential withdrawal)", flush=True)
    print(" ", tool_add(state,
                        "Reverting the move from us-east-1 to eu-west-2; "
                        "deployment region stays at us-east-1.",
                        label="region", pid="t3"))
    print("[4] query")
    res = tool_query(state, "What is the deployment region?", k=3)
    for r in res.get("results", []):
        print(" ", r)
    print("[5] lineage(t1)")
    print(" ", tool_lineage(state, "t1"))
    print("[6] current_of(t1)")
    print(" ", tool_current_of(state, "t1"))
    print("[7] stats")
    print(" ", tool_stats(state))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true",
                    help="Run the in-process selftest instead of stdio MCP.")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    state = HybridServerState()
    server = _make_mcp_server(state)
    # FastMCP.run() handles the stdio transport.
    server.run()


if __name__ == "__main__":
    main()
