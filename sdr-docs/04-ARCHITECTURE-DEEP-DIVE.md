# 04 — Architecture Deep Dive

## System overview

Input → Feature extractor → SDR encoder → Graph memory → Classification output

The system has three stages: encoding (converting raw input to a sparse binary vector), memory (storing and organizing SDR patterns in a graph), and retrieval (classifying new inputs by finding matches in the graph).

## Stage 1: Encoding pipeline

### Feature extraction (ResNet-18, frozen)

Raw images pass through a pretrained ResNet-18 (ImageNet weights, final classification layer removed). This produces 512-dimensional dense feature vectors. The ResNet is frozen — it never updates during continual learning. All systems under comparison receive identical features, so performance differences reflect only the continual learning mechanism.

For the digits dataset (phases 1-4), raw 8×8 pixel values (64 dimensions) were used directly.

### PCA whitening (512d → 256d)

PCA decomposition decorrelates the features, then each component is scaled by 1/sqrt(eigenvalue) so the covariance becomes identity. This is biologically analogous to decorrelation in the retina and lateral geniculate nucleus.

Two modes: batch whitening (fit on a random sample of 2000 training images, then frozen) or online whitening (Welford's algorithm, incremental update with each new sample). Batch whitening is used for reported results; online whitening exists as a `--online-whitening` flag for experiments requiring no data peeking.

### Random projection (256d → 2048d)

A fixed random Gaussian matrix projects from the whitened space to a high-dimensional SDR space. Each column is L2-normalized. This mirrors the sparse random connectivity in the fly olfactory circuit, where ~50 projection neurons fan out to ~2000 Kenyon cells via sparse random connections (Dasgupta et al., 2017).

### Winner-take-all (2048d → 80 active bits)

The top 80 activations are set to 1, all others to 0. This produces a 2048-bit SDR with 3.9% sparsity. This is lateral inhibition — the computational equivalent of inhibitory interneurons suppressing all but the most active cells.

### Properties of the resulting SDR

Two inputs with similar features produce SDRs with high bit overlap. The overlap between two random SDRs is approximately zero (expected overlap ≈ 80²/2048 ≈ 3.1 bits). At a match threshold of 0.20 (16 shared bits out of 80), the probability of a false match between random SDRs is approximately 3 × 10⁻¹⁵. This gives a theoretical capacity exceeding 10¹² distinct patterns.

## Stage 2: Graph memory

### Node structure

Each node in the graph stores:
- `sdr`: 2048-bit binary pattern (the node's "identity")
- `bit_importance`: 2048-element float vector tracking how important each bit is (EWC analogue)
- `label`: class label (for supervised evaluation)
- `local_threshold`: adaptive match threshold (starts at global default, rises on confusion)
- `hit_count`: how many times this node has been matched
- `created_at`, `last_hit_at`: timestamps for lifecycle management
- `parent_id`: which node spawned this one (if any)
- `generation`: depth in the refinement tree (0 = root, 1 = child, 2 = grandchild...)
- `raw_feature`: original dense feature vector (stored for re-encoding if encoder changes)
- `confusion_count`: how many times a wrong-class input matched this node

### Edge structure

Edges carry a `weight` equal to the SDR overlap score between the two connected nodes. Edges encode topological proximity in SDR space — strongly connected nodes represent closely related patterns.

### Inverted index (`sdr_index.py`)

For scalable lookup, an inverted index maps each bit position to the set of node IDs with that bit active. A query SDR with k=80 active bits requires 80 dict lookups and a counter aggregation over the result sets, then returns the top-scoring nodes. Measured 6-7x speedup over linear scan at 50,000 nodes.

Operations: `add(node_id, sdr)`, `remove(node_id, sdr)`, `update(node_id, old_sdr, new_sdr)`, `query(sdr, k)`.

### Three-action learning

When a new SDR `s` arrives with label `l`:

1. Query the inverted index for the k nearest nodes by normalized overlap
2. Determine the effective threshold: max(global_threshold, best_node.local_threshold)
3. Select action:

**SPAWN** (best overlap < threshold): The input is sufficiently novel. Create a new node with the input SDR as its pattern, wire it to its k nearest neighbors. This is neurogenesis.

**UPDATE** (best overlap ≥ threshold, low novelty): A good match exists and the input doesn't contain much new information. Update the matched node's SDR via importance-modulated Hebbian learning:

```
For each bit i:
  protection = 1.0 - 0.9 * importance[i]
  effective_rate = learning_rate * protection
  if random() < |s[i] - node_sdr[i]| * effective_rate:
    flip bit i toward the input
```

Bits with high importance resist change. After update, importance of agreeing bits increases by 0.02 (capped at 1.0).

**REFINE** (best overlap ≥ threshold, high novelty): A good match exists but the input contains novel bits not present in the matched node or its graph neighborhood. The matched node is gently updated (at 50% learning rate), and a child node is spawned with the full input SDR. The child inherits the parent's graph neighborhood. This captures within-class variation without overwriting the parent.

### Confusion detection

Before any update, the system checks if the matched node's label differs from the input's label. If so:
- The node's `confusion_count` is incremented
- The node's `local_threshold` is raised by `confusion_penalty` (0.03), up to a maximum of 0.90
- Instead of updating the mismatched node, a new node is spawned for the correct class
- The original node is preserved (not destroyed) — it's effectively "retired" from matching as its threshold rises

In the CIFAR-100 benchmark, 16,253 confusion events were detected and corrected across 50,000 training samples.

### Ripple updates

When a node is updated, its graph neighbors receive a dampened version of the same update signal:

```
neighbor_learning_rate = learning_rate * ripple_decay^hop_distance
```

At the default ripple_decay of 0.15, neighbors get 15% of the direct learning rate. Updates are blocked across class boundaries — if a neighbor has a different label, the ripple skips it. This prevents cross-class contamination through the graph. Capped at 1 hop in practice.

### Importance decay

Every timestep, all nodes' importance vectors are multiplied by `importance_decay` (0.9995). This means importance has a half-life of ~1,400 timesteps. After one full task (2,500 steps), importance drops to 29% of its peak.

**Critical finding from theory.py:** At our settings, the probability of a protected bit surviving a 5-task gap is 0.0001 — effectively zero. The importance mechanism as configured provides no meaningful long-term protection. The ablation study confirmed this: removing importance weighting changed accuracy by 0.0%. The system's actual anti-forgetting mechanisms are confusion detection (avoidance of cross-class updates) and graph growth (spawning new nodes rather than overwriting old ones). This is biologically consistent — the hippocampus prevents interference through pattern separation more than synaptic protection.

### Pruning

Nodes older than `prune_after` timesteps with fewer than `prune_min_hits` matches are candidates for removal. A per-class floor of 5 nodes prevents any class from being completely forgotten. Setting `prune_after` too low was a critical bug — at 1,000 with 2,500 samples per task, nodes from early tasks were destroyed before later tasks finished.

### Consolidation

Same-class nodes with SDR overlap above the consolidation threshold (0.80) are merged. The node with fewer hits is absorbed: its edges and importance scores transfer to the survivor. This compresses the graph by eliminating redundant representations.

## Stage 3: Classification

### Graph-walk classification

For a query SDR:

1. Find the k=7 nearest nodes by SDR overlap (via inverted index)
2. Each node votes for its label, weighted by `overlap × log(1 + hit_count)`
3. For each matched node, walk 1 hop to its graph neighbors
4. Each neighbor contributes a dampened vote: `edge_weight × overlap_with_query × 0.3`
5. Return the label with the highest total vote

This lets well-connected, frequently-validated nodes exert more influence than isolated, rarely-matched ones. The graph topology acts as a form of structural regularization — a single noisy node surrounded by nodes of a different class gets outvoted by its neighborhood.

### Batch classification

Simply applies single classification to each query independently. No batched optimizations (potential speedup opportunity).
