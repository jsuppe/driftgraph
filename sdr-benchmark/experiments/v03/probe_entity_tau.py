"""
Calibrate ENTITY_MERGE_TAU for nomic-embed-text against the
mxbai-embed-large-0.92 reference behavior.

Run:
    OLLAMA_URL=http://localhost:11435 \\
        python -m experiments.v03.probe_entity_tau

Background: the Apr-29 V1 kernel eval hit 92.9% per-pair correct
under mxbai-embed-large + ENTITY_MERGE_TAU=0.92. After the substrate
migration the embedder switched to nomic-embed-text:latest (8K
context) but tau stayed at 0.92. The May-25 eval dropped to 50.0%
per-pair correct, with entities_reused halving (554 -> 275) and the
gate-candidate pool collapsing 80% (1181 -> 238). Working hypothesis:
0.92 is far too strict in nomic's 768-d cosine space for the
kernel-domain entity paraphrases we see in commit messages.

This probe compares the cosine distributions of curated positive
pairs (same kernel entity, different surface forms) and negative
pairs (different subsystems) under both embedders. It then picks a
nomic tau that admits the same fraction of positives that mxbai-0.92
admits in mxbai space.
"""
from __future__ import annotations

import math
import os
from typing import Iterable

import requests


OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")


def _embed(model: str, text: str) -> tuple[float, ...]:
    """Call Ollama /api/embed directly so we don't have to negotiate
    with the production Embedder's hard-coded EMB_DIM=768."""
    r = requests.post(
        f"{OLLAMA_URL.rstrip('/')}/api/embed",
        json={"model": model, "input": text, "keep_alive": "60m"},
        timeout=180.0,
    )
    r.raise_for_status()
    data = r.json()
    emb = (data.get("embeddings") or [[]])[0]
    if not emb:
        raise RuntimeError(f"empty embedding from {model} for {text!r}")
    return tuple(emb)


# Positive pairs: each pair should resolve to the same Entity. These
# mirror the kind of surface variation the kernel-V1 corpus produces
# (file path vs short name, file path vs prose, abbreviation vs
# expansion). Hand-curated from drivers/net and netdev terminology.
POSITIVE_PAIRS: list[tuple[str, str]] = [
    # Path vs short name
    ("drivers/net/ethernet/intel/ice/ice_main.c", "ice_main.c"),
    ("drivers/net/ethernet/intel/ice/ice_lib.c", "ice_lib.c"),
    ("drivers/net/ethernet/mellanox/mlx5/core/en_main.c", "en_main.c"),
    ("net/core/dev.c", "dev.c"),
    ("net/ipv4/tcp.c", "tcp.c"),
    ("drivers/net/ethernet/broadcom/bnxt/bnxt.c", "bnxt.c"),
    # Path vs subsystem prose
    ("drivers/net/ethernet/intel/ice/ice_main.c",
     "Intel ICE Ethernet driver"),
    ("drivers/net/ethernet/mellanox/mlx5/core/en_main.c",
     "Mellanox mlx5 core driver"),
    ("net/core/dev.c", "core network device handling"),
    ("net/ipv4/tcp.c", "TCP IPv4 implementation"),
    # Short name vs prose
    ("ice_main.c", "Intel ICE driver"),
    ("bnxt.c", "Broadcom NetXtreme driver"),
    ("en_main.c", "mlx5 Ethernet driver"),
    # Function name vs file
    ("ice_vsi_setup", "drivers/net/ethernet/intel/ice/ice_lib.c"),
    ("mlx5e_open", "drivers/net/ethernet/mellanox/mlx5/core/en_main.c"),
    ("tcp_v4_connect", "net/ipv4/tcp_ipv4.c"),
    # Abbreviation pairs
    ("XDP", "eXpress Data Path"),
    ("RSS", "Receive Side Scaling"),
    ("TSO", "TCP Segmentation Offload"),
    ("NAPI", "New API"),
    ("PHY", "physical layer"),
    ("MDIO", "Management Data Input/Output"),
    # Bug-report style
    ("ice driver crash on probe", "drivers/net/ethernet/intel/ice/ice_main.c"),
    ("mlx5 RX hang under load",
     "drivers/net/ethernet/mellanox/mlx5/core/en_main.c"),
    # Maintainer vs subsystem
    ("Tony Nguyen", "Intel Wired LAN"),
    ("Jakub Kicinski", "Networking subsystem maintainer"),
    # Tag variants
    ("CVE-2024-12345", "CVE 2024 12345"),
    ("commit abc1234", "abc1234567890"),
]

# Negative pairs: different entities. Should NOT resolve. Cover the
# easy case (different subsystems) and the harder case (same subsystem,
# different files / drivers).
NEGATIVE_PAIRS: list[tuple[str, str]] = [
    # Different subsystems entirely
    ("drivers/net/ethernet/intel/ice/ice_main.c", "fs/ext4/inode.c"),
    ("net/core/dev.c", "mm/slab.c"),
    ("net/ipv4/tcp.c", "drivers/gpu/drm/i915/i915_drv.c"),
    ("XDP", "VFS"),
    ("TCP", "ext4"),
    # Same parent subsystem, different vendor
    ("drivers/net/ethernet/intel/ice/ice_main.c",
     "drivers/net/ethernet/mellanox/mlx5/core/en_main.c"),
    ("drivers/net/ethernet/broadcom/bnxt/bnxt.c",
     "drivers/net/ethernet/intel/ice/ice_main.c"),
    # Same vendor, different driver
    ("drivers/net/ethernet/intel/ice/ice_main.c",
     "drivers/net/ethernet/intel/e1000e/netdev.c"),
    ("drivers/net/ethernet/intel/ice/ice_main.c",
     "drivers/net/ethernet/intel/i40e/i40e_main.c"),
    # Networking but conceptually distinct
    ("net/ipv4/tcp.c", "net/ipv4/udp.c"),
    ("net/core/dev.c", "net/sched/sch_generic.c"),
    # Different protocols
    ("TCP", "UDP"),
    ("IPv4", "IPv6"),
    ("XDP", "TC"),
    # Different abbreviations that look superficially similar
    ("RSS", "RPS"),
    ("TSO", "GSO"),
    ("NAPI", "GRO"),
    # Different people
    ("Tony Nguyen", "Jakub Kicinski"),
    ("Linus Torvalds", "David S. Miller"),
    # Different bug-report style
    ("ice driver crash on probe", "mlx5 RX hang under load"),
    ("CVE-2024-12345", "CVE-2023-99999"),
]


def cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Cosine similarity between two equal-length float tuples."""
    num = sum(x * y for x, y in zip(a, b))
    da = math.sqrt(sum(x * x for x in a))
    db = math.sqrt(sum(y * y for y in b))
    if da == 0.0 or db == 0.0:
        return 0.0
    return num / (da * db)


def _quantiles(xs: list[float], qs: Iterable[float]) -> list[float]:
    xs = sorted(xs)
    out: list[float] = []
    for q in qs:
        if not xs:
            out.append(float("nan"))
            continue
        idx = q * (len(xs) - 1)
        lo = int(idx)
        hi = min(lo + 1, len(xs) - 1)
        frac = idx - lo
        out.append(xs[lo] * (1 - frac) + xs[hi] * frac)
    return out


def summarize(name: str, values: list[float]) -> None:
    if not values:
        print(f"  {name}: empty")
        return
    q = _quantiles(values, [0.05, 0.25, 0.5, 0.75, 0.95])
    mean = sum(values) / len(values)
    print(f"  {name}: n={len(values)} mean={mean:.3f} "
          f"p5={q[0]:.3f} p25={q[1]:.3f} p50={q[2]:.3f} "
          f"p75={q[3]:.3f} p95={q[4]:.3f} "
          f"min={min(values):.3f} max={max(values):.3f}")


def pick_equivalent_tau(
    *,
    ref_positives: list[float],
    ref_tau: float,
    nomic_positives: list[float],
) -> float:
    """Pick the nomic tau that admits the same fraction of positives
    that mxbai_tau admits in mxbai space."""
    admitted = sum(1 for c in ref_positives if c >= ref_tau)
    target_frac = admitted / max(len(ref_positives), 1)
    # Pick the largest nomic tau such that admit-fraction >= target.
    nomic_sorted = sorted(nomic_positives, reverse=True)
    n_target = int(round(target_frac * len(nomic_sorted)))
    if n_target == 0:
        return nomic_sorted[0]
    n_target = min(n_target, len(nomic_sorted))
    return nomic_sorted[n_target - 1]


def best_separating_tau(
    positives: list[float],
    negatives: list[float],
    *,
    tau_min: float = 0.30,
    tau_max: float = 0.99,
    step: float = 0.01,
) -> tuple[float, float]:
    """Sweep tau; return (best_tau, best_f1). F1 against the "positive
    means same entity" labeling. Used as a sanity check that the
    embedder *can* separate same/different at all."""
    best = (tau_min, -1.0)
    tau = tau_min
    while tau <= tau_max + 1e-9:
        tp = sum(1 for c in positives if c >= tau)
        fn = len(positives) - tp
        fp = sum(1 for c in negatives if c >= tau)
        tn = len(negatives) - fp
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if f1 > best[1]:
            best = (tau, f1)
        tau += step
    return best


def probe(model: str) -> dict:
    print(f"\n=== Embedder: {model} ===")
    cache: dict[str, tuple[float, ...]] = {}

    def embed(text: str) -> tuple[float, ...]:
        if text not in cache:
            cache[text] = _embed(model, text)
        return cache[text]

    pos = []
    for a, b in POSITIVE_PAIRS:
        pos.append(cosine(embed(a), embed(b)))
    neg = []
    for a, b in NEGATIVE_PAIRS:
        neg.append(cosine(embed(a), embed(b)))
    summarize("positive cosines", pos)
    summarize("negative cosines", neg)
    best_tau, best_f1 = best_separating_tau(pos, neg)
    print(f"  best-F1 tau (separation): {best_tau:.3f} (F1={best_f1:.3f})")
    return {"model": model, "positives": pos, "negatives": neg,
            "best_tau": best_tau, "best_f1": best_f1}


def main() -> None:
    print(f"positive pairs: {len(POSITIVE_PAIRS)}, "
          f"negative pairs: {len(NEGATIVE_PAIRS)}")
    mxbai = probe("mxbai-embed-large:latest")
    nomic = probe("nomic-embed-text:latest")

    print("\n=== Equivalent-recall tau for nomic ===")
    ref_tau = 0.92
    eq_tau = pick_equivalent_tau(
        ref_positives=mxbai["positives"],
        ref_tau=ref_tau,
        nomic_positives=nomic["positives"],
    )
    mxbai_admit = sum(1 for c in mxbai["positives"] if c >= ref_tau)
    nomic_admit = sum(1 for c in nomic["positives"] if c >= eq_tau)
    mxbai_fp = sum(1 for c in mxbai["negatives"] if c >= ref_tau)
    nomic_fp = sum(1 for c in nomic["negatives"] if c >= eq_tau)
    print(f"  mxbai tau={ref_tau:.3f}: positives admitted "
          f"{mxbai_admit}/{len(mxbai['positives'])}, "
          f"negatives leaked {mxbai_fp}/{len(mxbai['negatives'])}")
    print(f"  nomic tau={eq_tau:.3f}: positives admitted "
          f"{nomic_admit}/{len(nomic['positives'])}, "
          f"negatives leaked {nomic_fp}/{len(nomic['negatives'])}")
    print(f"\nRecommended ENTITY_MERGE_TAU for nomic-embed-text: "
          f"{eq_tau:.3f}")
    print("(Picked to match mxbai-0.92's positive-admit rate. Cross-check "
          "against nomic's best-F1 tau above — if they disagree wildly, the "
          "probe set may be unrepresentative.)")


if __name__ == "__main__":
    main()
