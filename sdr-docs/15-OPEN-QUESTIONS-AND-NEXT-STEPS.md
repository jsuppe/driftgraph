# 15 — Open Questions and Next Steps

## Immediate priorities (paper submission)

- [x] ~~Run `run_ablation.py` on CIFAR-100~~ — DONE. Only refinement contributes at 500 samples/task. Importance, ripple, confusion detection show zero effect at this density.
- [x] ~~Run `run_sensitivity.py --cifar --tasks 10`~~ — DONE. No parameter is sensitive at CIFAR-100 scale (all ranges ≤1.6%).
- [x] ~~Run `theory.py`~~ — DONE. Capacity 3.3 trillion. Importance weighting proved mathematically negligible.
- [x] ~~Run `memory_analysis.py`~~ — DONE. Graph larger at small scale, genuinely smaller at CIFAR-100+.
- [ ] Rewrite paper discussion section — importance weighting doesn't help; anti-forgetting is structural (spawn + confusion detection)
- [ ] Run full-scale ablation (20 tasks, 2500 samples/task, ~35 hours) — would reveal whether confusion detection contributes at high data density
- [ ] Run 3-5 random seeds with different task orderings for mean ± std
- [ ] Generate figures: architecture diagram, accuracy-over-tasks line chart
- [ ] Run `run_published_baselines.py` for Avalanche comparison (DER++, SI, LwF on same features)
- [ ] Add author name and code repository URL to paper
- [ ] Verify middle authors on Kirkpatrick and Rusu references against actual PDFs
- [ ] Decide venue: CoLLAs, NeurIPS CL workshop, or arXiv first

## Unresolved technical questions

### Why does the graph forget more than KNN despite similar peak accuracy?

Graph BWT (-24.7%) is worse than KNN (-12.4%) even though both start from ~77% on T0. **Updated hypothesis given ablation results:** Since importance weighting is provably negligible, forgetting is caused by the update mechanism drifting old nodes without meaningful resistance. However, most forgetting may simply be due to SDR space crowding — as 100 classes compete for 2048 bits with 80 active, overlap between classes increases and classification accuracy degrades for all systems proportionally.

### Is importance weighting worth keeping?

Theory proves it contributes nothing at current settings. Ablation confirms zero effect. Three options: (1) remove it entirely, simplifying the system and saving memory (the importance vector is 8KB per node); (2) dramatically lower the decay rate (0.99999) to make protection persist; (3) keep it as a principled mechanism that would activate under different parameter regimes, and note honestly that it doesn't contribute at current settings.

### Is the contrastive encoder salvageable?

The re-encoding fix works but is expensive (re-encode all nodes after every task). Is there a way to make the encoder adapt without invalidating stored representations? Ideas: only adapt the last projection layer (keep whitening frozen), use an exponential moving average of encoder versions, or develop a "compatibility-aware" contrastive loss that penalizes drift.

### How does the system scale beyond 100 classes?

At 13,485 nodes with 100 classes, compression is 3.7x. At 1000 classes (projected), compression should improve to ~4.5x. But inverted index lookup scales with the number of active nodes per bit — at 1M nodes, even the index may need hierarchical structure (coarse-to-fine SDR matching).

### Does graph topology actually help classification?

Need an ablation: same graph nodes, classify with pure overlap KNN vs graph walk. This isolates whether the graph's edges contribute or just add noise. If graph walk doesn't help, the edges are wasted storage.

### Should pruning be memory-budget-based?

Current `prune_after` is a timestep threshold — nodes must survive N steps to avoid pruning. A memory-budget policy ("prune when total nodes exceed budget, removing lowest-hit-count nodes first") would be more principled and eliminate the footgun parameter.

## Research questions

### Can biological encoders match ResNet features?

If Gabor + gammatone encoders get within 5-10 points of ResNet on CIFAR-100, the entire pipeline is biologically inspired. This would be a strong standalone result and second paper.

### Does the architecture work for sequences?

All experiments are on single-frame classification. HTM's original domain was sequence learning. The graph should naturally handle sequences (temporal edges between consecutively activated nodes), but this hasn't been tested. Sequence prediction on time-series data would demonstrate this.

### What happens with unsupervised learning?

All current experiments provide class labels during training. In a continuous awareness scenario, there are no labels — the system must discover structure from temporal co-occurrence alone. Can the graph self-organize into meaningful clusters without supervision?

### Can the graph serve as transformer memory?

The "graph-augmented language model" concept needs a concrete experiment: inject graph context into a small language model's attention, train on sequential text, and measure whether the graph improves performance on tasks requiring long-range memory.

## Product and application questions

### What's the minimum viable continuous awareness demo?

A microphone feeding audio through gammatone → SDR → graph on <linux-host> for 24 hours. Success criteria: the graph develops distinct clusters for different environments (office vs kitchen), temporal patterns (doorbell → dog bark), and speaker identity. This validates the substrate for real-world streaming data.

### Does the SDR graph add value over a vector DB for log analysis?

Validation test: ingest one complete OLMo training run's logs. Then paste a new error. Does the graph return temporal precursors, related code paths, and past fixes — information that grep or vector search wouldn't surface? If yes, there's a product. If it just returns "similar log lines," it's not worth the complexity.

### Integration with existing infrastructure

The Zoekt/Gerrit MCP server, Claude Code workflows, and <linux-host> development server form the existing infrastructure. The SDR graph would slot in as a layer between log ingestion and code search — learning which log patterns correspond to which code regions over time.

## Strategic questions

### Paper first or product first?

Decision made: paper first. The paper validates the substrate. Without published validation, the larger vision (continuous awareness, audio-native LLM, brain architecture) has no credibility.

### One paper or a research arc?

The work naturally decomposes into multiple papers:
1. This paper: substrate validation on Split-CIFAR-100
2. Biological encoders: Gabor + gammatone achieving comparable performance without neural networks
3. Temporal learning: sequence prediction on streaming data
4. Multimodal: audio + video co-occurrence learning without explicit alignment
5. Graph-augmented LLM: transformer + SDR graph memory

Each builds on the previous one. The research arc could sustain multiple years.

### Independent researcher viability

Publishing without academic affiliation is harder but not impossible. Workshop papers and arXiv are accessible. The systems engineering background (real-time AV, AOSP, FDA-approved medical devices) is an asset — most CL researchers can't build production systems. An academic collaborator would help navigate the review process but isn't strictly necessary for workshop venues.
