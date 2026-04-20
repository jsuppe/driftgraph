# 03 — Prototype Development (Phases 1-4)

All four phases were developed and tested on the sklearn digits dataset (8×8 pixel images, 10 classes, ~1800 samples). Classes were presented sequentially to simulate continual learning.

## Phase 1: Minimal proof of concept

**File:** `sdr_graph_memory.py`

**What was built:**
- Random projection SDR encoder (64d → 2048d, top-41 WTA)
- Graph memory using NetworkX with spawn and update actions
- Simple ripple updates to graph neighbors
- Sequential training: one class at a time, test after each

**Result:** 79% average accuracy after all 10 classes.

**What it proved:** A growing graph with SDR encoding can learn sequential classes without catastrophic forgetting. The basic mechanism works.

**Limitations identified:** No refinement mechanism (only spawn or update, nothing in between). No protection for important bits. Classification by raw overlap, ignoring graph structure.

## Phase 2: Refinement and baselines

**File:** `sdr_graph_memory_v2.py`

**What was added:**
- Refinement spawning: when a good match exists but the input has novel bits (active in the input but not in the match or its neighbors), spawn a child node to capture the variation. This is the "subtlety capture" mechanism.
- Per-bit importance (EWC-style): each bit tracks how important it is for existing patterns. Important bits resist being flipped during updates. Importance decays over time.
- Multi-hop ripple: learning signals propagate 2+ hops through the graph, dampened exponentially.
- Graph-aware classification: neighbor nodes contribute votes during classification.
- KNN baseline: store-all nearest neighbor for upper-bound comparison.

**Result:** 86% graph vs 98% KNN vs 79% EWC.

**Key insight:** Graph beats EWC by ~7 points, proving that graph structure adds value beyond just weight protection. The gap between graph and KNN (~12 points) shows room for improvement.

## Phase 3: Adaptive intelligence

**File:** `sdr_graph_memory_v3.py`

**What was added:**
- Whitened PCA encoder: PCA decorrelation before random projection. This was the single biggest improvement — Phase 2's random projection couldn't separate visually similar digits (8 vs 3, 9 vs 4) because their raw pixel patterns are correlated. Whitening removes those correlations before projection.
- Confusion detection with adaptive local thresholds: when a node matches an input of the wrong class, its local match threshold is raised. Confused nodes become pickier over time, eventually "retiring" from matching. This prevents cross-class contamination.
- Node lifecycle: pruning of dead nodes (old nodes that never get matched) and consolidation of redundant nodes (same-class nodes with high overlap get merged).
- Graph-walk classification: BFS from best match, aggregate votes weighted by overlap × credibility × proximity. The graph structure influences classification.

**Result:** 88% graph vs 96% KNN vs 79% EWC.

**Key insight:** Confusion detection is critical. Without it, cross-class matches slowly corrupt the graph. With it, confused regions self-heal by spawning dedicated nodes for the correct class while isolating the contaminated node.

## Phase 4: Contrastive encoder

**File:** `sdr_graph_memory_v4.py`

**What was added:**
- Online contrastive encoder that adapts from graph feedback. When the graph matches an input to the correct class, strengthen the encoder's projection to produce similar SDRs (Hebbian). When it matches to the wrong class, weaken the projection (anti-Hebbian). The encoder learns what distinguishes classes from the graph's own feedback.
- This creates a feedback loop: encoder → SDR → graph → feedback → encoder.

**Result:** 87% graph vs 96% KNN vs 80% EWC (on digits).

**What happened at CIFAR-100 scale:** The contrastive encoder caused catastrophic drift. As the encoder changed, old graph nodes became unfindable — their SDRs were encoded with an older version of the encoder. T0 accuracy collapsed from 76% to 10% by task 3. This was the most important bug discovered during the project (see 07-BUGS-AND-FIXES.md).

**Key insight:** Encoder-graph feedback loops are powerful in principle but dangerous in practice. The encoder must either be frozen or the graph must be re-encoded after each encoder update.

## Phase progression summary

| Phase | Accuracy | Key addition | Key learning |
|---|---|---|---|
| 1 | 79% | Basic spawn/update | Core mechanism works |
| 2 | 86% | Refinement, importance | Graph structure adds value vs EWC |
| 3 | 88% | Whitened encoder, confusion detection | Decorrelation and adaptive thresholds matter most |
| 4 | 87% | Contrastive encoder | Feedback loops are double-edged |
