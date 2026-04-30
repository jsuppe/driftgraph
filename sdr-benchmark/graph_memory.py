"""
SDR Graph Memory V4
====================
The core graph memory with spawn/update/refine actions,
confusion detection, per-bit importance, and lifecycle management.
"""

import numpy as np
import networkx as nx
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional
from sdr_index import SDRInvertedIndex


def sdr_match_score(a: np.ndarray, b: np.ndarray) -> float:
    active = np.sum(a)
    return int(np.sum(a & b)) / active if active > 0 else 0.0


def sdr_neighborhood_novelty(inp, neighbor_sdrs):
    if not neighbor_sdrs:
        return 1.0
    union = np.zeros_like(inp)
    for s in neighbor_sdrs:
        union |= s
    active = np.sum(inp)
    return int(np.sum(inp & ~union)) / active if active > 0 else 0.0


@dataclass
class MemoryNode:
    node_id: int
    sdr: np.ndarray
    label: Optional[int] = None
    hit_count: int = 0
    created_at: int = 0
    last_hit_at: int = 0
    parent_id: Optional[int] = None
    generation: int = 0
    local_threshold: float = 0.35
    confusion_count: int = 0
    raw_feature: Optional[np.ndarray] = None  # stored for re-encoding
    # Optional human-readable text. Populated by audit-ledger callers
    # that need to surface prior-reading content into LLM context (the
    # ``query_with_lineage'' use case). Can be left None for
    # privacy-conscious deployments that want the graph to store only
    # sparse codes; query_with_lineage() then returns history without
    # readable text. Default None preserves the original
    # privacy-by-design property when not opted in.
    text: Optional[str] = None
    # Per-bit EWC-style importance (lazy version): grown on each
    # _update_sdr call, decayed lazily on the same call (touched-node
    # only). The original implementation also ran a per-learn() loop
    # over ALL nodes — that O(N × sdr_dim) global decay was the
    # dominant cost at V3b scale and has been removed; the lazy
    # touched-only decay preserves the protection effect on actively-
    # updated nodes (which is where it actually matters for drift
    # detection — see kernel V1 bisect findings).
    bit_importance: Optional[np.ndarray] = None
    last_decayed_at: int = 0  # for catch-up decay; advanced inside _update_sdr
    # If set, this node was the supersedor in a supersession chain that
    # got withdrawn by a later re-assertion of an older ancestor.
    # Retrieval that filters for "current state" drops these.
    withdrawn_at: Optional[int] = None


class SDRGraphMemory:

    def __init__(self, sdr_dim=2048, match_threshold=0.35, novelty_threshold=0.30,
                 max_neighbors=10, learning_rate=0.005, spawn_connect_k=5,
                 importance_decay=0.9995, ripple_decay=0.15,
                 confusion_penalty=0.03, prune_after=50000, prune_min_hits=1,
                 consolidate_threshold=0.80, seed=42,
                 maintenance_interval=500,
                 enable_withdrawal=False):
        self.sdr_dim = sdr_dim
        self.match_threshold = match_threshold
        self.novelty_threshold = novelty_threshold
        self.max_neighbors = max_neighbors
        self.learning_rate = learning_rate
        self.spawn_connect_k = spawn_connect_k
        self.importance_decay = importance_decay
        self.ripple_decay = ripple_decay
        self.confusion_penalty = confusion_penalty
        self.prune_after = prune_after
        self.prune_min_hits = prune_min_hits
        self.consolidate_threshold = consolidate_threshold
        self.maintenance_interval = maintenance_interval
        # Option A: when True, spawn_confused first checks whether the
        # new observation re-asserts an ancestor in the matched node's
        # supersession chain; if so, the earlier supersession is
        # withdrawn and no new node is spawned. Default False so that
        # the confusion-detection behavior matches the published paper.
        self.enable_withdrawal = enable_withdrawal

        self.graph = nx.Graph()
        # Directed graph of supersession edges: supersedes_graph[new][old]
        # records "new supersedes old" with attributes {at_step, withdrawn}.
        # Kept separate from the similarity graph so existing callers and
        # existing edge-weight semantics are untouched.
        self.supersedes_graph = nx.DiGraph()
        self.nodes: dict[int, MemoryNode] = {}
        self.sdr_index = SDRInvertedIndex(sdr_dim)  # O(sparsity) lookup
        self.next_id = 0
        self.timestep = 0
        self.action_log = []
        self.rng = np.random.default_rng(seed)
        # Tracks the first node-id not yet considered by _consolidate.
        # Lets consolidation be incremental: each call only examines
        # nodes created since the previous call.
        self._consolidate_cursor = 0

    @property
    def num_nodes(self):
        return len(self.nodes)

    def _create_node(self, sdr, label=None, parent_id=None, generation=0,
                     raw_feature=None):
        n = MemoryNode(
            node_id=self.next_id, sdr=sdr.copy(), label=label,
            created_at=self.timestep, last_hit_at=self.timestep,
            parent_id=parent_id,
            generation=generation, local_threshold=self.match_threshold,
            bit_importance=np.zeros(self.sdr_dim, dtype=np.float32),
            raw_feature=raw_feature.copy() if raw_feature is not None else None)
        self.nodes[self.next_id] = n
        self.graph.add_node(self.next_id)
        self.sdr_index.add(self.next_id, sdr)
        self.next_id += 1
        return n

    def _find_nearest(self, sdr, k=5):
        return self.sdr_index.query(sdr, k=k, min_overlap=1)

    def _update_sdr(self, node, new_sdr, rate):
        # Catch-up decay: instead of decaying every node every learn()
        # call (the original O(N × sdr_dim) cost), apply
        # `decay ** steps_since_last_decayed` to the matched node only.
        # Algebraically equivalent to per-step decay for this node;
        # untouched nodes still drift to zero in steady state because
        # they get caught up the next time they're hit.
        if node.bit_importance is not None:
            gap = self.timestep - node.last_decayed_at
            if gap > 0:
                node.bit_importance *= self.importance_decay ** gap
                node.last_decayed_at = self.timestep
            prot = 1.0 - 0.9 * node.bit_importance
        else:
            prot = 1.0
        diff = new_sdr.astype(np.float32) - node.sdr.astype(np.float32)
        flip_p = np.abs(diff) * rate * prot
        flips = self.rng.random(self.sdr_dim) < flip_p
        u = node.sdr.copy()
        u[flips & (diff > 0)] = 1
        u[flips & (diff < 0)] = 0
        # Activity cap: if the node's active bit count drifts above 1.5x
        # the target, drop the WEAKEST bits by importance (falling back to
        # random selection when bit_importance isn't available).
        act = np.sum(u)
        tgt = np.sum(new_sdr)
        if act > tgt * 1.5:
            on = np.where(u == 1)[0]
            n_drop = int(act - tgt)
            if node.bit_importance is not None:
                weak = on[np.argsort(node.bit_importance[on])[:n_drop]]
                u[weak] = 0
            else:
                drop_idx = self.rng.choice(len(on), size=n_drop, replace=False)
                u[on[drop_idx]] = 0
        old_sdr = node.sdr.copy()
        node.sdr = u
        self.sdr_index.update(node.node_id, old_sdr, u)
        # Reinforce importance on bits that survived the update with a
        # value the new observation also wanted set.
        if node.bit_importance is not None:
            agree = (u == 1) & (new_sdr == 1)
            node.bit_importance[agree] = np.minimum(
                1.0, node.bit_importance[agree] + 0.02)

    def _ripple(self, center_id, sdr):
        clabel = self.nodes[center_id].label
        rate = self.learning_rate * self.ripple_decay
        if rate < 0.001:
            return
        for nb in self.graph.neighbors(center_id):
            n = self.nodes[nb]
            if n.label is not None and clabel is not None and n.label != clabel:
                continue
            self._update_sdr(n, sdr, rate)

    def _connect(self, nid, k):
        for mid, sc in self._find_nearest(self.nodes[nid].sdr, k + 1):
            if mid != nid:
                self.graph.add_edge(nid, mid, weight=sc)
        if self.graph.degree(nid) > self.max_neighbors:
            edges = sorted(self.graph.edges(nid, data=True),
                           key=lambda e: e[2].get('weight', 0))
            for u, v, _ in edges[:self.graph.degree(nid) - self.max_neighbors]:
                self.graph.remove_edge(u, v)

    # ------------------------------------------------------------------
    #  Temporal supersession
    # ------------------------------------------------------------------

    def _try_withdrawal(self, sdr, label, head_id):
        """Walk the supersession chain starting at `head_id`, looking for
        an ancestor whose SDR and label both match the new observation.
        If found, mark every supersedes edge on the path head→ancestor as
        `withdrawn=True`, flag the intermediate supersedor nodes as
        `withdrawn_at=timestep`, and bump the re-asserted ancestor's
        hit_count. Returns the ancestor node_id or None if no match.

        Rationale (Option A): when X=5 → X=6 → X=5 arrives, the middle
        supersedor B was a mistake — the new X=5 observation re-asserts
        the pre-supersedor A. Recording this as a second supersession
        would bury the fact that A is the stable reading.
        """
        if label is None or head_id not in self.supersedes_graph:
            return None
        # BFS along outgoing supersedes edges from head_id, collecting
        # the first same-label ancestor whose SDR matches above the
        # normal match threshold.
        visited = {head_id}
        # path_to[node] = predecessor on the BFS path; used to mark edges.
        path_to: dict[int, int] = {}
        frontier = [head_id]
        while frontier:
            next_frontier = []
            for nid in frontier:
                if nid not in self.supersedes_graph:
                    continue
                for anc_id in self.supersedes_graph.successors(nid):
                    if anc_id in visited:
                        continue
                    visited.add(anc_id)
                    path_to[anc_id] = nid
                    anc = self.nodes.get(anc_id)
                    if anc is None:
                        continue
                    score = sdr_match_score(sdr, anc.sdr)
                    if score >= self.match_threshold and anc.label == label:
                        # Re-assertion found. Withdraw every edge on the
                        # path head_id → ... → anc_id.
                        cur = anc_id
                        while cur != head_id:
                            prev = path_to[cur]
                            edge = self.supersedes_graph[prev][cur]
                            edge["withdrawn"] = True
                            edge["withdrawn_at_step"] = self.timestep
                            # The intermediate supersedor (`prev`) is the
                            # one whose reading is being retracted.
                            prev_node = self.nodes.get(prev)
                            if prev_node is not None:
                                prev_node.withdrawn_at = self.timestep
                            cur = prev
                        # Bump the re-asserted ancestor's evidence.
                        anc.hit_count += 1
                        anc.last_hit_at = self.timestep
                        return anc_id
                    next_frontier.append(anc_id)
            frontier = next_frontier
        return None

    def spawn_with_supersession(self, sdr, label, supersede_node_id,
                                raw_feature=None) -> dict:
        """Externally-driven spawn_confused: create a new node with this
        SDR + label and record a supersedes edge pointing at the given
        existing node. Used by Mem0-anchored drift mode where the
        anchor is chosen by an external retrieval step rather than by
        the graph's own SDR-nearest-neighbour.

        The returned dict mirrors what `learn()` would produce on a
        spawn_confused action so callers downstream of `learn()` can
        treat it identically.
        """
        if supersede_node_id not in self.nodes:
            raise ValueError(
                f"supersede_node_id {supersede_node_id} not in graph")
        self.timestep += 1
        bn = self.nodes[supersede_node_id]
        bn.confusion_count += 1
        bn.local_threshold = min(0.90,
            bn.local_threshold + self.confusion_penalty)
        new = self._create_node(sdr, label, raw_feature=raw_feature)
        self._connect(new.node_id, self.spawn_connect_k)
        self.supersedes_graph.add_edge(
            new.node_id, supersede_node_id,
            kind="supersedes",
            at_step=self.timestep,
            withdrawn=False,
        )
        self.action_log.append("spawn_confused")
        return {
            "action": "spawn_confused",
            "confused": True,
            "matched_sdr": bn.sdr.copy(),
            "matched_label": bn.label,
            "supersedes": supersede_node_id,
            "mem0_anchored": True,
        }

    def lineage(self, node_id: int) -> list[int]:
        """Return the non-withdrawn supersession chain starting at
        `node_id`, walking outgoing supersedes edges (most-recent first).
        A lone node with no outgoing supersedes edges returns [node_id].
        """
        result = [node_id]
        seen = {node_id}
        current = node_id
        while current in self.supersedes_graph:
            found_next = None
            for nxt in self.supersedes_graph.successors(current):
                edge = self.supersedes_graph[current][nxt]
                if edge.get("withdrawn"):
                    continue
                if nxt not in seen:
                    found_next = nxt
                    break
            if found_next is None:
                break
            seen.add(found_next)
            result.append(found_next)
            current = found_next
        return result

    def current_of(self, node_id: int) -> int:
        """Walk incoming non-withdrawn supersedes edges from `node_id`
        and return the terminal (current) node. If `node_id` itself has
        no one superseding it (via a non-withdrawn edge), return it
        unchanged.

        When multiple non-withdrawn supersedors point at the same node
        (a fork), pick the one with the highest `at_step` — i.e. the
        most recent supersession wins. This matches the informal
        intuition: the last word is the current state.
        """
        current = node_id
        seen = {node_id}
        while current in self.supersedes_graph:
            best_next = None
            best_step = -1
            for pred in self.supersedes_graph.predecessors(current):
                edge = self.supersedes_graph[pred][current]
                if edge.get("withdrawn"):
                    continue
                if pred in seen:
                    continue
                step = edge.get("at_step", 0)
                if step > best_step:
                    best_step = step
                    best_next = pred
            if best_next is None:
                break
            seen.add(best_next)
            current = best_next
        return current

    # ------------------------------------------------------------------

    def _spawn_refine(self, pid, sdr, label=None, raw_feature=None):
        p = self.nodes[pid]
        child = self._create_node(sdr, label, pid, p.generation + 1,
                                  raw_feature=raw_feature)
        self.graph.add_edge(child.node_id, pid,
                            weight=sdr_match_score(sdr, p.sdr))
        for nb in list(self.graph.neighbors(pid))[:self.spawn_connect_k - 1]:
            ov = sdr_match_score(sdr, self.nodes[nb].sdr)
            if ov > 0.1:
                self.graph.add_edge(child.node_id, nb, weight=ov)
        return child

    def _prune(self):
        # Count nodes per class — never prune below min_per_class
        min_per_class = 5
        class_counts = defaultdict(int)
        for n in self.nodes.values():
            if n.label is not None:
                class_counts[n.label] += 1

        rm = []
        for nid, n in self.nodes.items():
            if self.timestep - n.created_at <= self.prune_after:
                continue
            if n.hit_count >= self.prune_min_hits:
                continue
            # Never prune if this class would drop below minimum
            if n.label is not None and class_counts[n.label] <= min_per_class:
                continue
            rm.append(nid)
            if n.label is not None:
                class_counts[n.label] -= 1

        for nid in rm:
            self.sdr_index.remove(nid, self.nodes[nid].sdr)
            self.graph.remove_node(nid)
            del self.nodes[nid]
        return len(rm)

    def _consolidate(self):
        """
        Merge highly-overlapping same-label nodes.

        Incremental algorithm: only examine nodes created since the
        previous _consolidate call (`self._consolidate_cursor`). For each
        new node, query the inverted index for same-label candidates
        whose overlap is at or above the consolidate threshold. Merge if
        found.

        Work per call is bounded by the number of new nodes since last
        call × average candidate count (usually tiny at the 0.80 default
        threshold), independent of total graph size. Replaces the
        original O(N²) pairwise scan that re-examined already-settled
        pairs on every invocation — the dominant scaling wall at N>30k.
        """
        merged = 0
        drop: set[int] = set()

        new_cursor = self.next_id
        for node_id in range(self._consolidate_cursor, new_cursor):
            if node_id in drop:
                continue
            node = self.nodes.get(node_id)
            if node is None or node.label is None:
                continue
            active = int(np.sum(node.sdr))
            if active == 0:
                continue
            min_overlap = int(np.ceil(self.consolidate_threshold * active))
            # Ask the inverted index for high-overlap candidates; at
            # threshold 0.80 the candidate set is typically < 5.
            candidates = self.sdr_index.query(
                node.sdr, k=10, min_overlap=min_overlap)
            for cand_id, score in candidates:
                if cand_id == node_id or cand_id in drop:
                    continue
                other = self.nodes.get(cand_id)
                if other is None or other.label != node.label:
                    continue
                if score < self.consolidate_threshold:
                    continue
                if node.hit_count >= other.hit_count:
                    keep, disc = node, other
                else:
                    keep, disc = other, node
                for nb in list(self.graph.neighbors(disc.node_id)):
                    if nb != keep.node_id and nb not in drop:
                        w = self.graph[disc.node_id][nb].get("weight", 0.5)
                        if not self.graph.has_edge(keep.node_id, nb):
                            self.graph.add_edge(keep.node_id, nb, weight=w)
                keep.hit_count += disc.hit_count
                if (keep.bit_importance is not None
                        and disc.bit_importance is not None):
                    keep.bit_importance = np.maximum(
                        keep.bit_importance, disc.bit_importance)
                drop.add(disc.node_id)
                merged += 1
                if disc.node_id == node_id:
                    break   # this new node got absorbed; move to the next

        for nid in drop:
            if nid in self.nodes:
                self.sdr_index.remove(nid, self.nodes[nid].sdr)
                self.graph.remove_node(nid)
                del self.nodes[nid]

        # Advance cursor so the next call skips what we just examined.
        self._consolidate_cursor = new_cursor
        return merged

    def reencode_all(self, encode_fn):
        """
        Re-encode all graph nodes using a new encoder function.
        Call this after contrastive encoder updates to keep nodes in sync.
        encode_fn: callable(raw_feature) → sdr
        """
        reencoded = 0
        for nid, node in self.nodes.items():
            if node.raw_feature is not None:
                old_sdr = node.sdr.copy()
                new_sdr = encode_fn(node.raw_feature)
                node.sdr = new_sdr
                self.sdr_index.update(nid, old_sdr, new_sdr)
                reencoded += 1
        return reencoded

    def learn(self, sdr, label=None, raw_feature=None):
        self.timestep += 1
        result = {"action": None, "confused": False,
                  "matched_sdr": None, "matched_label": None}

        # (The per-learn O(N × sdr_dim) bit_importance decay loop was
        # removed — see MemoryNode. It was the dominant cost at scale
        # and the ablation showed it contributes ~0 accuracy.)

        nearest = self._find_nearest(sdr, self.spawn_connect_k)
        thresh = self.match_threshold
        if nearest:
            thresh = max(thresh, self.nodes[nearest[0][0]].local_threshold)

        if not nearest or nearest[0][1] < thresh:
            new = self._create_node(sdr, label, raw_feature=raw_feature)
            self._connect(new.node_id, self.spawn_connect_k)
            self._ripple(new.node_id, sdr)
            result["action"] = "spawn"
        else:
            bid, bsc = nearest[0]
            bn = self.nodes[bid]
            result["matched_sdr"] = bn.sdr.copy()
            result["matched_label"] = bn.label

            confused = (label is not None and bn.label is not None
                        and label != bn.label)
            result["confused"] = confused

            if confused:
                # Option A (opt-in via enable_withdrawal): before spawning
                # a new supersedor, check whether this observation
                # re-asserts an ancestor in bid's supersession chain. If
                # it does, the supersession that created bid was a
                # mistake — withdraw it instead of layering another
                # supersedor on top.
                withdrawn_anc = (
                    self._try_withdrawal(sdr, label, bid)
                    if self.enable_withdrawal else None
                )
                if withdrawn_anc is not None:
                    result["action"] = "withdraw"
                    result["withdrew_supersedor"] = bid
                    result["revalidated_ancestor"] = withdrawn_anc
                else:
                    bn.confusion_count += 1
                    bn.local_threshold = min(0.90,
                        bn.local_threshold + self.confusion_penalty)
                    new = self._create_node(sdr, label, raw_feature=raw_feature)
                    self._connect(new.node_id, self.spawn_connect_k)
                    # Record the supersession edge: new → bid. This
                    # always fires when confusion spawns; the
                    # withdrawal flag controls whether we'd *retract*
                    # a prior edge in the chain, not whether we record
                    # new ones.
                    self.supersedes_graph.add_edge(
                        new.node_id, bid,
                        kind="supersedes",
                        at_step=self.timestep,
                        withdrawn=False,
                    )
                    result["action"] = "spawn_confused"
                    result["supersedes"] = bid
            else:
                bn.hit_count += 1
                bn.last_hit_at = self.timestep
                nb_sdrs = [self.nodes[n].sdr for n in self.graph.neighbors(bid)]
                nb_sdrs.append(bn.sdr)
                novelty = sdr_neighborhood_novelty(sdr, nb_sdrs)

                if novelty > self.novelty_threshold:
                    self._update_sdr(bn, sdr, self.learning_rate * 0.5)
                    self._spawn_refine(bid, sdr, label, raw_feature=raw_feature)
                    self._ripple(bid, sdr)
                    result["action"] = "refine"
                else:
                    self._update_sdr(bn, sdr, self.learning_rate)
                    self._ripple(bid, sdr)
                    self._connect(bid, self.spawn_connect_k)
                    result["action"] = "update"

        self.action_log.append(result["action"])

        if self.maintenance_interval > 0 and \
           self.timestep % self.maintenance_interval == 0:
            self._prune()
            self._consolidate()

        return result

    def classify(self, sdr, k=7):
        nearest = self._find_nearest(sdr, k)
        if not nearest:
            return None
        votes = defaultdict(float)
        for nid, sc in nearest:
            n = self.nodes[nid]
            if n.label is None:
                continue
            cred = 1.0 + np.log1p(n.hit_count)
            votes[n.label] += sc * cred
            for nb_id in self.graph.neighbors(nid):
                nb = self.nodes[nb_id]
                if nb.label is None:
                    continue
                ew = self.graph[nid][nb_id].get('weight', 0.3)
                nbo = sdr_match_score(sdr, nb.sdr)
                votes[nb.label] += ew * nbo * 0.3
        return max(votes, key=votes.get) if votes else None

    def classify_batch(self, sdrs):
        return [self.classify(s) for s in sdrs]

    def summary(self):
        lc = defaultdict(int)
        gc = defaultdict(int)
        for n in self.nodes.values():
            if n.label is not None:
                lc[n.label] += 1
            gc[n.generation] += 1
        acts = defaultdict(int)
        for a in self.action_log:
            acts[a] += 1
        return {
            "nodes": self.num_nodes,
            "edges": self.graph.number_of_edges(),
            "nodes_per_class": dict(sorted(lc.items())),
            "generations": dict(sorted(gc.items())),
            "actions": dict(sorted(acts.items())),
        }
