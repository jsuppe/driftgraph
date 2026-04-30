"""Smoke test for temporal supersession edges + Option A withdrawal."""
from __future__ import annotations

import numpy as np

from graph_memory import SDRGraphMemory


def sparse_sdr(rng: np.random.Generator, on_bits: list[int],
               sdr_dim: int = 2048) -> np.ndarray:
    sdr = np.zeros(sdr_dim, dtype=np.uint8)
    sdr[on_bits] = 1
    return sdr


def test_supersession_edge_created_on_confusion():
    g = SDRGraphMemory(sdr_dim=2048, match_threshold=0.05,
                       novelty_threshold=0.30, prune_after=10**9, seed=0)
    rng = np.random.default_rng(0)
    # Two SDRs that share most active bits (high overlap) with different
    # labels — this fires spawn_confused.
    bits_a = list(rng.choice(2048, 100, replace=False))
    bits_b = bits_a[:80] + list(rng.choice(
        [i for i in range(2048) if i not in bits_a], 20, replace=False))

    r1 = g.learn(sparse_sdr(rng, bits_a), label=0)
    r2 = g.learn(sparse_sdr(rng, bits_b), label=1)
    assert r1["action"] == "spawn", r1
    assert r2["action"] == "spawn_confused", r2

    new_id = r2.get("supersedes")
    # r2 tells us which node got superseded (the old one)
    assert new_id is not None
    # Verify the directed edge exists
    edges = list(g.supersedes_graph.edges(data=True))
    assert len(edges) == 1, edges
    src, dst, attrs = edges[0]
    assert dst == new_id  # new-&gt;old, dst is the superseded
    assert attrs["kind"] == "supersedes"
    assert attrs["withdrawn"] is False
    print("  [ok]supersession edge created on spawn_confused")


def test_lineage_and_current_of():
    g = SDRGraphMemory(sdr_dim=2048, match_threshold=0.05,
                       novelty_threshold=0.30, prune_after=10**9, seed=0)
    rng = np.random.default_rng(1)
    # Three SDRs all overlapping strongly, three different labels —
    # chain of supersessions.
    base = list(rng.choice(2048, 100, replace=False))
    sdr_a = sparse_sdr(rng, base)
    sdr_b = sparse_sdr(rng, base[:85] + list(rng.choice(
        [i for i in range(2048) if i not in base], 15, replace=False)))
    sdr_c = sparse_sdr(rng, base[:80] + list(rng.choice(
        [i for i in range(2048) if i not in base], 20, replace=False)))

    g.learn(sdr_a, label=10)  # node 0
    g.learn(sdr_b, label=20)  # node 1 supersedes 0
    g.learn(sdr_c, label=30)  # node 2 supersedes 1 (or 0, BFS order)

    # lineage of head should walk back through chain
    head_lineage = g.lineage(2)
    assert head_lineage[0] == 2
    assert len(head_lineage) >= 2, head_lineage
    # current_of oldest node should return head
    oldest = head_lineage[-1]
    assert g.current_of(oldest) == 2
    print(f"  [ok]lineage(2) = {head_lineage}, current_of({oldest}) = 2")


def test_option_a_withdrawal():
    g = SDRGraphMemory(sdr_dim=2048, match_threshold=0.05,
                       novelty_threshold=0.30, prune_after=10**9, seed=0,
                       enable_withdrawal=True)
    rng = np.random.default_rng(2)
    # X=5 (label=5), X=6 (label=6), X=5 re-asserted with NEW wording
    # that looks more like the flip (B) than the original (A) — e.g.
    # a "revert-of-revert" PR that discusses B heavily. The SDR
    # match_best will be B (label=6), producing spawn_confused; Option
    # A's ancestor walk must then find A and retract.
    base = list(rng.choice(2048, 100, replace=False))
    off  = [i for i in range(2048) if i not in base]
    sdr_5a = sparse_sdr(rng, base)
    # B shares 80 with A's base, adds 20 new off-base bits.
    b_extra = list(rng.choice(off, 20, replace=False))
    sdr_6 = sparse_sdr(rng, base[:80] + b_extra)
    # C shares MORE with B than with A:
    #   - all 20 of B's new bits (100% of the "revert discussion")
    #   - only 60 of A's base bits
    c_extra = list(rng.choice(
        [i for i in off if i not in b_extra], 20, replace=False))
    sdr_5b = sparse_sdr(rng, base[:60] + b_extra + c_extra)

    r_a  = g.learn(sdr_5a, label=5)
    r_6  = g.learn(sdr_6,  label=6)
    r_5b = g.learn(sdr_5b, label=5)

    assert r_a["action"] == "spawn"
    assert r_6["action"] == "spawn_confused"
    assert r_5b["action"] == "withdraw", r_5b
    assert r_5b["revalidated_ancestor"] == 0
    assert r_5b["withdrew_supersedor"] == 1
    # Withdrawal bumped hit_count on node 0 (the re-asserted ancestor)
    assert g.nodes[0].hit_count >= 1
    # Middle node is flagged withdrawn
    assert g.nodes[1].withdrawn_at is not None
    # Edge from 1-&gt;0 is marked withdrawn
    assert g.supersedes_graph[1][0]["withdrawn"] is True
    # current_of(node 0) should ignore the withdrawn edge and return 0
    assert g.current_of(0) == 0
    print("  [ok]Option A withdrawal: X=5 -&gt; X=6 -&gt; X=5 retracts middle reading")


def test_no_withdrawal_on_different_label():
    """X=5 -&gt; X=6 -&gt; X=7 should NOT withdraw; the third is a new
    supersession, not a re-assertion."""
    g = SDRGraphMemory(sdr_dim=2048, match_threshold=0.05,
                       novelty_threshold=0.30, prune_after=10**9, seed=0)
    rng = np.random.default_rng(3)
    base = list(rng.choice(2048, 100, replace=False))
    sdr_5 = sparse_sdr(rng, base)
    sdr_6 = sparse_sdr(rng, base[:80] + list(rng.choice(
        [i for i in range(2048) if i not in base], 20, replace=False)))
    sdr_7 = sparse_sdr(rng, base[:80] + list(rng.choice(
        [i for i in range(2048) if i not in base], 20, replace=False)))

    g.learn(sdr_5, label=5)
    g.learn(sdr_6, label=6)
    r_7 = g.learn(sdr_7, label=7)
    assert r_7["action"] == "spawn_confused", r_7  # new supersession
    # Neither of the first two nodes should be marked withdrawn
    assert g.nodes[0].withdrawn_at is None
    assert g.nodes[1].withdrawn_at is None
    print("  [ok]three distinct labels produce stacked supersession, no withdrawal")


if __name__ == "__main__":
    test_supersession_edge_created_on_confusion()
    test_lineage_and_current_of()
    test_option_a_withdrawal()
    test_no_withdrawal_on_different_label()
    print("\nAll supersession tests passed.")
