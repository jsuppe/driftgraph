"""
Theoretical Analysis
=====================
Formal bounds for the SDR Graph Memory system.
This module provides the math for Section 3.7 of the paper.

While we don't have the full Bayesian justification of EWC or the
no-forgetting guarantee of Progressive Networks, we CAN provide:

1. SDR capacity bound — how many distinct concepts the graph can store
2. Forgetting bound — worst-case accuracy degradation per task
3. Ripple convergence — when the update propagation stabilizes
"""

import numpy as np
from math import comb, log2


# =============================================================================
# 1. SDR Capacity Bound
# =============================================================================

def sdr_capacity(n: int, k: int, theta: int) -> float:
    """
    How many distinct SDR patterns can be stored such that any
    query with ≥ theta overlapping bits uniquely identifies its match?

    Args:
        n: SDR dimension (e.g. 2048)
        k: number of active bits (e.g. 80)
        theta: minimum overlap threshold for a match (e.g. 28)

    Returns:
        (capacity, p_false_match)

    Based on Kanerva (1988) and Ahmad & Hawkins (2016).
    Uses binomial approximation to the hypergeometric distribution.
    """
    p = k / n
    # P(overlap >= theta) using binomial CDF complement
    # P(X >= theta) = sum_{i=theta}^{k} C(k,i) * p^i * (1-p)^(k-i)
    # Use log-space to avoid overflow
    p_false = 0.0
    for i in range(theta, k + 1):
        # log(C(k,i)) + i*log(p) + (k-i)*log(1-p)
        log_term = (log_comb(k, i) + i * np.log(p) + (k - i) * np.log(1 - p))
        p_false += np.exp(log_term)

    if p_false > 0:
        M = 0.01 / p_false
    else:
        M = float('inf')

    return M, p_false


def log_comb(n, k):
    """Log of binomial coefficient using lgamma for numerical stability."""
    from math import lgamma
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)


def print_capacity_analysis():
    """Print capacity bounds for typical parameters."""
    print("SDR Capacity Analysis")
    print("=" * 60)
    print(f"{'n':>6} {'k':>4} {'theta':>6} {'P(false)':>12} {'Capacity':>12}")
    print("-" * 60)

    for n, k in [(2048, 40), (2048, 80), (4096, 80), (4096, 160)]:
        for theta_frac in [0.3, 0.35, 0.4, 0.5]:
            theta = int(k * theta_frac)
            try:
                M, pf = sdr_capacity(n, k, theta)
                print(f"{n:>6} {k:>4} {theta:>6} {pf:>12.2e} {M:>12,.0f}")
            except Exception:
                print(f"{n:>6} {k:>4} {theta:>6} {'N/A':>12} {'N/A':>12}")


# =============================================================================
# 2. Forgetting Bound
# =============================================================================

def forgetting_bound(
    importance_decay: float,
    learning_rate: float,
    steps_between_revisits: int,
    num_protected_bits: int,
    total_active_bits: int,
) -> dict:
    """
    Worst-case forgetting analysis for a single node.

    After learning task A, the node's important bits have high importance
    scores. When task B is learned (if it matches this node), the
    importance-weighted update limits how much the SDR can drift.

    Args:
        importance_decay: per-step decay of importance (e.g. 0.9995)
        learning_rate: base learning rate for SDR updates (e.g. 0.005)
        steps_between_revisits: how many steps before task A is seen again
        num_protected_bits: bits with high importance (e.g. 30 out of 80)
        total_active_bits: total active bits in the SDR (e.g. 80)

    Returns:
        Dict with theoretical max bit-flip probability and expected
        overlap retention after the gap.
    """
    # After T steps, importance has decayed to: imp * decay^T
    # For a bit with initial importance 1.0:
    decayed_importance = importance_decay ** steps_between_revisits

    # Effective learning rate on protected bits:
    # rate * (1 - 0.9 * importance)
    effective_rate_protected = learning_rate * (1.0 - 0.9 * decayed_importance)

    # Per-step probability of flipping a protected bit:
    # P(flip) = effective_rate (since diff is at most 1 for binary)
    p_flip_per_step = effective_rate_protected

    # After T steps of potentially-wrong-class updates,
    # P(bit survives) = (1 - p_flip)^T
    p_survive = (1.0 - p_flip_per_step) ** steps_between_revisits

    # Expected bits that survive
    expected_surviving = num_protected_bits * p_survive

    # Overlap retention = surviving / total_active
    overlap_retention = expected_surviving / total_active_bits

    # But the confusion detection PREVENTS cross-class updates!
    # So the actual forgetting is much lower than this worst case.
    # The bound above assumes every step is a wrong-class update.

    return {
        "decayed_importance": decayed_importance,
        "effective_rate_protected": effective_rate_protected,
        "p_flip_per_step": p_flip_per_step,
        "p_bit_survives": p_survive,
        "expected_surviving_bits": expected_surviving,
        "overlap_retention": overlap_retention,
        "note": "Worst case — assumes no confusion detection. "
                "Actual forgetting is lower because cross-class "
                "updates are blocked.",
    }


def print_forgetting_analysis():
    """Print forgetting bounds for typical scenarios."""
    print("\nForgetting Bound Analysis (worst case, no confusion detection)")
    print("=" * 60)

    scenarios = [
        ("5-task gap", 0.9995, 0.005, 2500, 60, 80),
        ("10-task gap", 0.9995, 0.005, 5000, 60, 80),
        ("20-task gap", 0.9995, 0.005, 10000, 60, 80),
        ("Weak protection", 0.999, 0.01, 5000, 60, 80),
        ("Strong protection", 0.9999, 0.002, 5000, 60, 80),
    ]

    for name, decay, lr, gap, prot, total in scenarios:
        result = forgetting_bound(decay, lr, gap, prot, total)
        print(f"\n  {name} (gap={gap} steps, decay={decay}, lr={lr}):")
        print(f"    Decayed importance:  {result['decayed_importance']:.4f}")
        print(f"    Effective LR (prot): {result['effective_rate_protected']:.6f}")
        print(f"    P(bit survives):     {result['p_bit_survives']:.4f}")
        print(f"    Expected surviving:  {result['expected_surviving_bits']:.1f}/{total}")
        print(f"    Overlap retention:   {result['overlap_retention']:.1%}")


# =============================================================================
# 3. Ripple Convergence
# =============================================================================

def ripple_convergence(
    ripple_decay: float,
    max_degree: int,
    hops: int = 1,
) -> dict:
    """
    Show that ripple updates converge (total update energy is bounded).

    The ripple propagates with decay factor d per hop.
    At hop h, the update magnitude is lr * d^h.
    Max nodes affected at hop h = degree^h.
    Total update energy = sum_{h=1}^{H} degree^h * d^h = sum (degree*d)^h

    This is a geometric series that converges iff degree * d < 1.

    Args:
        ripple_decay: decay factor per hop (e.g. 0.15)
        max_degree: maximum node degree in the graph
        hops: number of hops

    Returns:
        Dict with convergence analysis.
    """
    ratio = max_degree * ripple_decay
    converges = ratio < 1.0

    total_energy = sum(ratio ** h for h in range(1, hops + 1))
    if ratio < 1.0:
        infinite_sum = ratio / (1.0 - ratio)
    else:
        infinite_sum = float('inf')

    return {
        "degree_times_decay": ratio,
        "converges_infinite": converges,
        "total_energy_at_hops": total_energy,
        "interpretation": (
            f"With decay={ripple_decay} and max_degree={max_degree}, "
            f"ratio={ratio:.2f}. "
            f"At {hops} hop(s), total ripple energy = {total_energy:.2f}x "
            f"the direct update. "
            f"{'Infinite series converges.' if converges else 'Infinite series diverges, but bounded to ' + str(hops) + ' hops, so energy is finite and bounded.'}"
        ),
    }


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    try:
        print_capacity_analysis()
    except ImportError:
        print("(scipy needed for capacity analysis — pip install scipy)")

    print_forgetting_analysis()

    print("\n\nRipple Convergence Analysis")
    print("=" * 60)
    for decay, degree in [(0.15, 10), (0.15, 8), (0.4, 10), (0.4, 5)]:
        r = ripple_convergence(decay, degree, hops=3)
        print(f"\n  decay={decay}, max_degree={degree}:")
        print(f"    {r['interpretation']}")
