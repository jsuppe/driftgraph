# 08 — Hyperparameters

## Complete parameter inventory (12 total)

### HIGH SENSITIVITY (must tune carefully)

**`match_threshold`** (CIFAR: 0.20, digits: 0.35-0.55)
Minimum normalized SDR overlap to consider a "match." Controls the spawn rate — below threshold, every input creates a new node; above threshold, inputs match existing nodes. This is the single most sensitive parameter (sensitivity analysis: 10.1% std, 23.6% range on digits). Too low: everything matches, nodes get corrupted by wrong-class data. Too high: everything spawns, no generalization, graph explodes. Interacts strongly with `num_active`.

**`num_active`** (default: 80)
Number of active bits in each SDR. Controls sparsity level (80/2048 = 3.9%). Too low (20): patterns too sparse, nothing overlaps, no matching. Too high (200): patterns too dense, wrong classes overlap. Sweet spot: 2-5% of sdr_dim. The match_threshold × num_active interaction determines the effective spawn rate.

**`learning_rate`** (default: 0.005)
How aggressively matched nodes drift toward new inputs, modulated by per-bit importance. Too low: nodes rigid, no generalization within a class. Too high: old patterns overwritten (forgetting). Note: showed near-zero sensitivity on digits (0.2% std) but expected to be more sensitive at CIFAR-100 scale where 100 classes compete for SDR space.

### FOOTGUN (just needs to be "big enough")

**`prune_after`** (default: 50000)
Timesteps before a node is eligible for pruning. Set to at least total_samples × 0.5. The original default of 1000 broke the CIFAR-100 benchmark by killing early-task nodes. Should be replaced with a memory-budget policy.

### MEDIUM SENSITIVITY

**`novelty_threshold`** (default: 0.30)
Fraction of novel bits needed to trigger refinement spawning vs simple update. Low: more refinement children, graph grows faster. High: fewer children, more reliance on updates. Sensitivity: 0.8% std on digits.

**`confusion_penalty`** (default: 0.03)
How much a confused node's local threshold rises per confusion event. At 0.03, a node needs ~20 confusions to reach the 0.90 maximum (effective retirement). Too low: confused nodes keep accepting wrong-class inputs. Too high: one confusion permanently isolates a node.

**`importance_decay`** (default: 0.9995)
Per-timestep multiplicative decay of bit importance. Half-life ~1,400 steps. After one task (2,500 steps), importance drops to 29% of peak. Controls tradeoff between protecting old patterns and allowing adaptation.

### LOW SENSITIVITY (safe defaults work)

**`sdr_dim`** (default: 2048)
Total bits in each SDR. Safe range: 1024-4096. Larger = more capacity but slower.

**`whiten_components`** (default: 256)
PCA dimensions to keep during whitening. Safe range: 128-384.

**`ripple_decay`** (default: 0.15)
Dampening factor for neighbor updates. At 0.15, neighbors get 15% of the direct learning rate. Ablation showed ripple helps only slightly. Sensitivity: 0.4% std.

**`max_neighbors`** (default: 10)
Maximum edges per node. Safe range: 6-15.

**`spawn_connect_k`** (default: 5)
Number of nearest nodes to wire new spawns to. Safe range: 3-8.

## Sensitivity analysis results

### Digits dataset (quick mode)

```
Parameter                  Mean AA   Std AA    Range
────────────────────────────────────────────────────
match_threshold             85.1%   10.1%   23.6%
novelty_threshold           89.3%    0.8%    2.0%
learning_rate               88.9%    0.2%    0.6%
ripple_decay                89.7%    0.4%    1.0%
```

Only `match_threshold` shows high sensitivity on digits. The other three have ranges below 2%.

### CIFAR-100 (10 tasks, 500 samples/task)

```
Parameter                  Mean AA   Std AA    Range
────────────────────────────────────────────────────
match_threshold             46.8%    0.4%    1.0%
novelty_threshold           46.2%    0.7%    1.6%
learning_rate               46.6%    0.1%    0.3%
ripple_decay                46.7%    0.2%    0.4%
```

At CIFAR-100 scale with reduced samples, NO parameter is sensitive (all ranges ≤1.6%). This is because at 500 samples/task, the graph spawns ~4.7 nodes per input with almost no matching, so threshold settings don't matter. At full density (2500 samples/task), match_threshold would show higher sensitivity as more inputs match existing nodes.

### Interpretation

Sensitivity is scale- and density-dependent. At low data density, the graph degrades gracefully to near-KNN behavior (store everything) regardless of parameter settings. At high density, match_threshold becomes the critical knob controlling the spawn-vs-update balance.

## Key parameter interactions

**match_threshold × num_active:** Together determine spawn rate. More active bits → more overlap between any two SDRs → lower threshold still produces matches. Change one, adjust the other.

**learning_rate × importance_decay:** Opponents. LR pushes nodes to change, importance_decay controls how fast protection wears off. At current settings, a strongly protected bit has ~1,400 step half-life.

## CIFAR-100 vs digits parameter differences

The digits dataset uses match_threshold 0.35-0.55; CIFAR-100 uses 0.20. This is because ResNet features are much more discriminative than raw 8×8 pixels — SDRs from different classes have less natural overlap, so a lower threshold still produces correct matches.
