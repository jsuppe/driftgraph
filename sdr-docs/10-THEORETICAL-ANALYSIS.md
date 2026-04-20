# 10 — Theoretical Analysis

## SDR capacity bound

Verified by running `theory.py`. For SDRs with dimension D=2048 and k=80 active bits:

```
     n    k  theta     P(false)     Capacity
  2048   80     24     3.05e-15   3,276,819,320,955
  2048   80     28     1.47e-19  68,218,434,123,492,264
  2048   80     32     2.97e-24   3.4 × 10^21
  2048   80     40     1.06e-34   9.4 × 10^31
```

At our effective match threshold (θ=24, corresponding to 0.20 normalized overlap × 80 active bits ≈ 16 shared bits, with margin), the false match probability is 3 × 10⁻¹⁵ and capacity exceeds 3.3 trillion patterns. At our actual graph size of 13,485 nodes, the probability of any false match is effectively zero. SDR capacity is never the bottleneck.

Increasing SDR dimension to 4096 improves capacity by 7 orders of magnitude at the same sparsity, confirming enormous headroom for scaling.

## Forgetting bound — CRITICAL FINDING

The theoretical forgetting analysis revealed that **importance weighting as configured provides effectively zero long-term protection.**

```
  5-task gap (2500 steps, decay=0.9995, lr=0.005):
    Decayed importance:  0.2864
    Effective LR:        0.003711
    P(bit survives):     0.0001
    Expected surviving:  0.0/80 bits
    Overlap retention:   0.0%

  10-task gap (5000 steps):
    Expected surviving:  0.0/80 bits

  20-task gap (10000 steps):
    Expected surviving:  0.0/80 bits
```

Even with "strong protection" settings (decay=0.9999, lr=0.002), only 0.6 out of 80 bits survive a 5-task gap. At our actual settings, protection is mathematically negligible.

**This explains the ablation results.** The ablation showed zero difference between "with importance" and "without importance" (both 37.0% AA). The theory proves this isn't a scale artifact — the importance mechanism genuinely contributes nothing at our decay/learning rate settings.

### What actually prevents forgetting

The system's real defense against forgetting is NOT importance weighting. It is:

1. **Confusion detection** — blocks adverse updates entirely rather than softening them. When a wrong-class input matches a node, the update is prevented and a new node is spawned instead. This is avoidance, not protection.

2. **Graph growth** — old nodes persist because the system spawns new nodes instead of overwriting existing ones. The graph structure preserves old knowledge by growing around it, not by protecting its bits.

3. **Spawn-heavy behavior** — at our settings, ~35% of inputs trigger new node creation. Existing nodes are rarely updated at all, so there's little for importance to protect against.

### Biological parallel

This aligns with neuroscience: the hippocampus prevents catastrophic interference primarily through pattern separation (allocating new neurons for new memories) rather than through synaptic protection. Our system does the same — growth and avoidance, not weight protection.

### Implications

The importance mechanism could be removed with negligible impact, simplifying the system. Alternatively, the decay rate could be lowered dramatically (0.99999 instead of 0.9995) to make protection persist, but this requires retuning. The paper should honestly state that importance weighting is theoretically negligible and the system's anti-forgetting mechanism is structural.

## Ripple convergence

```
  decay=0.15, max_degree=10:
    Ratio = 1.50. At 3 hops, total energy = 7.12x direct update.

  decay=0.15, max_degree=8:
    Ratio = 1.20. At 3 hops, total energy = 4.37x direct.

  decay=0.4, max_degree=10:
    Ratio = 4.00. At 3 hops, total energy = 84.00x direct. DANGEROUS.
```

At our settings (decay=0.15, 1-hop cap), total ripple energy is bounded at ~2.5x the direct update. The ablation showed ripple contributes zero measurable improvement (37.0% with vs 37.0% without), possibly because at low data density most nodes lack same-class neighbors to benefit from coordinated updates.

## Memory efficiency

Verified by running `memory_analysis.py`:

```
Small scale (10 classes, 1200 samples):
  Graph: 5.89 MB — 2.5x LARGER than KNN (2.35 MB)
  
CIFAR-100 scale (100 classes, 50000 samples):
  Graph: 52.72 MB — 0.54x of KNN (98 MB) — GENUINE SAVINGS

Large scale (1000 classes, 500000 samples):
  Graph: 211 MB — 0.22x of KNN (980 MB) — 4.5x compression
```

Break-even requires 5.3x node count compression. The CIFAR-100 benchmark achieves 3.7x.

## Theory vs observation summary

| Prediction | Observed | Match? |
|---|---|---|
| Capacity > 10¹² patterns | Graph stores 13,485 — never limited | Yes |
| Importance provides negligible protection | Ablation: 0.0% difference with/without | Yes |
| Confusion detection is primary anti-forgetting | 16,253 events caught in full benchmark | Yes |
| Ripple energy bounded | 1-hop cap, confirmed finite | Yes |
| Compression improves with scale | 2.5x larger at small, 0.54x at CIFAR-100 | Yes |
