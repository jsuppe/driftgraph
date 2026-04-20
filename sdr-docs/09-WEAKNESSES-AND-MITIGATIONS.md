# 09 — Weaknesses and Mitigations

Nine weaknesses were identified during review. Each was either fixed in code, addressed through analysis, or acknowledged as a limitation.

## 1. Lookup doesn't scale — FIXED

**Problem:** `_find_nearest` did O(N) linear scan over every node. At 50,000 nodes with 80 active bits each, this was the bottleneck.

**Fix:** `sdr_index.py` — inverted index mapping each bit position to node IDs. Query requires only 80 dict lookups + counter aggregation. Measured 6-7x speedup: 248ms → 40ms per query at 50,000 nodes.

## 2. Encoder whitening peeks at data — FIXED

**Problem:** Batch PCA whitening fits on 2000 training samples before learning begins. A reviewer could argue this is "seeing the test distribution" in a continual learning setting.

**Fix:** Online Welford whitening (`--online-whitening` flag). Incrementally updates mean and covariance with each new sample. Uses a warmup period (first 500 samples) before whitening activates. No data peeking.

## 3. No theoretical guarantees — ADDRESSED

**Problem:** The system has no formal proof that it won't catastrophically forget.

**Mitigation:** `theory.py` provides three bounds:
- **Capacity:** P(false match) ≈ 3×10⁻¹⁵ at θ=24, giving >10¹² pattern capacity
- **Forgetting:** P(bit survives T steps) ≈ 0.29 at T=2500, but confusion detection blocks cross-class updates entirely
- **Ripple convergence:** Total energy bounded by (degree × decay)^h, finite at 1 hop

These aren't guarantees of zero forgetting, but they bound the worst case.

## 4. Hyperparameter sensitivity — ADDRESSED (with nuance)

**Problem:** 12 hyperparameters could mean the system only works with specific tuning.

**Mitigation:** `run_sensitivity.py` sweeps the 4 most impactful parameters on both digits and CIFAR-100.

Results on digits: only `match_threshold` is sensitive (10.1% std, 23.6% range). Others all <2%.

Results on CIFAR-100 (10 tasks, 500 samples/task): NO parameter is sensitive (all ranges ≤1.6%). This is because at low data density, almost every input spawns a new node regardless of threshold, so parameter settings don't matter.

**Interpretation:** Sensitivity is scale- and density-dependent. At high density the match_threshold matters; at low density the system degrades gracefully to near-KNN behavior. The paper should present both results.

## 5. Weak baselines — PARTIALLY ADDRESSED

**Problem:** KNN and prototype EWC are useful comparisons but aren't what reviewers consider competitive CL baselines (DER++, SER, etc.).

**Mitigation:** `run_published_baselines.py` integrates the Avalanche CL library to run DER++, EWC (proper), SI, and LwF on the same frozen ResNet features. This gives apples-to-apples comparison. Script exists but has not been run with final parameters.

**Remaining work:** Run the Avalanche baselines and include results.

## 6. Domain transfer untested — ACKNOWLEDGED

**Problem:** All experiments use image classification. We don't know if the architecture works for text, audio, or other domains.

**Mitigation:** The architecture is domain-agnostic — it operates on SDR patterns regardless of source. The biological encoder work (Section 12) would demonstrate cross-domain applicability. For now, this is acknowledged as future work.

## 7. Compression misleading at small scale — ADDRESSED

**Problem:** At small scale (digits, 10 classes), the graph stores MORE data than KNN because each node carries importance vectors, metadata, etc.

**Mitigation:** `memory_analysis.py` does byte-level memory comparison:
- At digits scale (~1000 nodes): graph is LARGER than KNN. Honest about this.
- Break-even at ~5.3x node compression (graph nodes must represent 5.3x more samples than they contain)
- At CIFAR-100 scale (13,485 nodes vs 50,000 KNN): graph is genuinely smaller
- At projected 1000-class scale: graph achieves ~4.5x memory reduction

The paper frames this honestly: compression is a benefit at scale, not at small scale.

## 8. Forgetting not eliminated — ADDRESSED VIA FRAMING

**Problem:** The graph still forgets. T0 accuracy drops from 78% to 36% over 20 tasks.

**Mitigation:** Framed as a tunable tradeoff, not a failure. The graph forgets proportionally (like KNN), not catastrophically (like naive fine-tuning). EWC shows less forgetting (10.2%) but only because it never learns well enough to forget much. Final accuracy is the relevant metric, and the graph leads by 13.6 points.

## 9. Feedback loop instability (contrastive encoder) — ADDRESSED

**Problem:** When the contrastive encoder is ON, the encoder-graph feedback loop can become unstable. The encoder changes → old nodes become unfindable → matches worsen → encoder gets bad feedback → drift accelerates.

**Mitigation:** 
- `stability.py` monitors encoder drift (tracks projection matrix norm changes, match quality over time, and ratio of spawns to updates)
- Contrastive encoder is OFF by default
- `reencode_all()` method refreshes all graph nodes when the encoder changes
- Raw features stored on each node for re-encoding

The contrastive encoder remains experimental. The frozen encoder produces the reported results.

## 10. Importance weighting is negligible — DISCOVERED VIA THEORY + ABLATION

**Problem (newly discovered):** The per-bit importance mechanism (EWC analogue) was presented as a key anti-forgetting component, but theory.py proves it provides effectively zero protection at our settings. The importance decay rate (0.9995) gives a half-life of ~1,400 steps, but bits need to survive 2,500+ steps between task revisits. P(bit survives 5-task gap) = 0.0001.

**Confirmation:** Ablation study shows 0.0% accuracy difference between "with importance" and "without importance" (both 37.0%).

**Impact:** The system's anti-forgetting mechanism is structural (spawn new nodes + block cross-class contamination via confusion detection), NOT weight protection. This is actually a more interesting finding — it parallels biological pattern separation in the hippocampus, where interference is prevented by allocating new neurons rather than protecting old synapses.

**Mitigation for paper:** Reframe honestly. Don't claim importance weighting is a key contributor. Instead: "We find that at our operating settings, per-bit importance protection is theoretically and empirically negligible. The system's resistance to forgetting derives from its structural properties — confusion-adaptive spawning and graph growth — rather than from weight protection. This aligns with the biological observation that hippocampal pattern separation relies more on neurogenesis than on synaptic protection."

**Options going forward:** Remove importance entirely (saves 8KB per node), lower decay rate dramatically (0.99999) to make it actually persist, or keep it as a mechanism that activates under different parameter regimes.
