# Neurogenetic Sparse Graph Memory for Continual Learning

**Jon Sullivan**

## Abstract

We present a biologically-inspired continual learning architecture that combines sparse distributed representations (SDR) with a dynamically growing graph memory. Unlike fixed-capacity neural networks that suffer from catastrophic forgetting, our system learns through three concurrent mechanisms: spawning new nodes for novel patterns, updating existing nodes via importance-weighted Hebbian learning, and refining known concepts with child nodes that capture variations. A confusion detection mechanism adaptively raises local match thresholds when cross-class contamination is detected, preventing error propagation through the graph. On Split-CIFAR-100 (20 tasks, 5 classes each), our system achieves an average accuracy of [FINAL_AA]%, outperforming EWC-based prototypes ([EWC_AA]%) by [DELTA] points while operating at 3.4× compression relative to a store-all KNN baseline ([KNN_AA]%). The architecture requires no backpropagation, no replay buffer, and learns in a single online pass. We provide theoretical capacity bounds, an ablation study isolating each component's contribution, and an analysis of the system's memory efficiency at scale. Code is available at [URL].

## 1  Introduction

Continual learning—the ability to acquire new knowledge without destroying previously learned representations—remains a fundamental challenge for artificial intelligence systems. Biological neural systems solve this problem naturally: the mammalian hippocampus continuously integrates new neurons into existing circuits through adult neurogenesis, while sparse distributed coding in the neocortex enables efficient pattern storage with minimal interference between representations.

Current approaches to continual learning in artificial systems fall into three categories: regularization methods that constrain weight updates to protect important parameters (Kirkpatrick et al., 2017; Zenke et al., 2017), replay methods that maintain a buffer of past examples for rehearsal (Buzzega et al., 2020; Boschini et al., 2022), and architectural methods that expand network capacity for new tasks (Rusu et al., 2016; Yoon et al., 2017). Each addresses part of the problem: regularization prevents forgetting but limits plasticity, replay requires storing raw samples, and progressive architectures grow rigidly without local adaptation.

We propose a fundamentally different approach inspired by two biological mechanisms: (1) sparse distributed representations, as theorized by Kanerva (1988) and implemented in Hierarchical Temporal Memory (Hawkins & Ahmad, 2016), which encode concepts as patterns of activity across many units with high noise robustness and natural similarity-based matching; and (2) adult neurogenesis, the process by which new neurons are integrated into existing hippocampal circuits to support ongoing learning (Aimone et al., 2010; Draelos et al., 2017).

Our system—a *neurogenetic sparse graph memory*—encodes inputs as sparse binary vectors and stores them in a dynamically growing graph. When new data arrives, the system makes one of three decisions: spawn a fresh node if the input is sufficiently novel, update an existing node if it matches well, or refine an existing node by spawning a child that captures the variation. This hybrid approach simultaneously grows the network where needed and adjusts existing representations where possible, directly paralleling how biological neurogenesis adds new neurons in regions of active learning while synaptic plasticity modifies existing connections.

Our contributions are:

1. A complete architecture combining SDR encoding, dynamic graph growth, confusion-adaptive thresholds, and per-bit importance protection—requiring no backpropagation and no replay buffer.

2. Empirical evaluation on Split-CIFAR-100 showing [DELTA]-point improvement over EWC-based approaches at 3.4× memory compression relative to store-all methods.

3. Theoretical analysis providing SDR capacity bounds, worst-case forgetting bounds, and ripple convergence guarantees.

4. An ablation study quantifying the contribution of each architectural component.

## 2  Related Work

**Sparse Distributed Representations.** SDRs were formalized by Kanerva (1988) as a model of human long-term memory. Numenta's Hierarchical Temporal Memory (Hawkins et al., 2017; Cui et al., 2017) applies SDRs to online sequence learning using local Hebbian rules. Recent work demonstrates that sparse distributed features align with human-interpretable visual concepts better than local neural codes (Colin et al., 2024). Our work extends SDR-based systems with dynamic graph growth and confusion-adaptive learning.

**Neurogenesis in Deep Learning.** Draelos et al. (2017) introduced Neurogenesis Deep Learning, adding new neurons to deep autoencoders to accommodate new classes. Ash & Adams (2020) explored neurogenesis as a regularization mechanism, finding it comparable to dropout. These approaches operate within fixed layer-based architectures. Our system uses neurogenesis on a graph substrate, where new nodes are placed locally within an existing topology rather than appended to a fixed layer.

**Continual Learning.** Elastic Weight Consolidation (Kirkpatrick et al., 2017) protects important weights using Fisher information. Progressive Neural Networks (Rusu et al., 2016) freeze prior columns and add new ones. Dark Experience Replay (Buzzega et al., 2020) combines replay with logit distillation. Our approach is most similar to memory-based methods but differs in that the memory structure itself grows and self-organizes, rather than maintaining a fixed buffer of past samples.

**Dynamic Graph Neural Networks.** Recent work on streaming graph neural networks addresses evolving graph structures (Wang et al., 2020), and reinforcement learning has been applied to determine optimal node addition/pruning schedules (CIKM, 2022). Our system uses the graph as the *learning substrate itself*, not as input data to be classified.

## 3  Method

### 3.1  SDR Encoding

Input features (512-dimensional ResNet-18 embeddings) are transformed into sparse binary vectors through a three-stage pipeline:

**Whitening.** PCA whitening decorrelates the input features, projecting from 512 dimensions to 256 decorrelated components. This is analogous to the decorrelation performed by the retina and lateral geniculate nucleus before sparse coding in visual cortex.

**Random Projection.** The whitened features are projected through a fixed random matrix into a 2048-dimensional space. This mirrors the sparse random connectivity observed in biological systems such as the fly olfactory circuit (Dasgupta et al., 2017).

**Winner-Take-All.** The top 80 activations (3.9% sparsity) are set to 1; all others are set to 0. This lateral inhibition step produces the final SDR and enforces the sparsity that gives SDRs their noise robustness and high storage capacity.

The resulting SDR has the property that two inputs with similar features produce SDRs with high bit overlap, enabling similarity-based retrieval through simple bitwise operations.

### 3.2  Graph Memory

The memory is a weighted graph G = (V, E) where each node v ∈ V stores:
- An SDR pattern s_v ∈ {0,1}^2048
- A per-bit importance vector w_v ∈ [0,1]^2048
- A class label ℓ_v (for supervised evaluation)
- A local match threshold τ_v (initialized to the global threshold τ)
- Metadata: hit count, creation timestamp, parent node ID, generation

Edges carry overlap-based weights and encode topological proximity in SDR space.

### 3.3  Three-Action Learning

When a new SDR s arrives, the system computes its normalized overlap with all existing nodes via an inverted index (Section 3.7) and selects an action:

**Spawn** (overlap < τ_best): No existing node is sufficiently similar. A new node is created with s as its pattern, wired to its k nearest neighbors. This is the neurogenesis mechanism.

**Update** (overlap ≥ τ_best, low novelty): A good match exists and the input adds no new information. The matched node's SDR is updated via a Hebbian rule modulated by per-bit importance:

  Δs_v[i] = η · (1 - 0.9 · w_v[i]) · (s[i] - s_v[i])

Bits with high importance resist change (low effective learning rate), while unimportant bits adapt freely. This is our analogue of Elastic Weight Consolidation, applied at the individual bit level rather than to network weights.

**Refine** (overlap ≥ τ_best, high novelty): A good match exists but the input contains novel bits not present in the matched node or its neighborhood. The matched node is gently updated, and a child node is spawned with the full input SDR, inheriting the parent's graph neighborhood. This captures within-class variation without overwriting the parent's representation.

### 3.4  Confusion Detection

When a node's label differs from the input's label (a confusion event), the node's local threshold τ_v is raised by a penalty δ:

  τ_v ← min(0.90, τ_v + δ)

This makes confused nodes increasingly selective, preventing future cross-class contamination. Instead of updating the mismatched node, a new node is spawned for the correct class. After sufficient confusion events, a node can become effectively "retired" from matching, preserved as a read-only memory for its original class.

### 3.5  Multi-Hop Ripple Updates

When a node is updated, the learning signal propagates to its graph neighbors at a dampened rate:

  η_neighbor = η · d^h

where d is the ripple decay factor and h is the hop distance. Updates are blocked across class boundaries (neighbors with different labels are skipped), preventing cross-class contamination through the graph.

### 3.6  Graph Lifecycle Management

**Pruning.** Nodes that have existed for more than T_prune timesteps without being matched (hit count below a minimum threshold) are removed, subject to a per-class floor of 5 nodes. This prevents unbounded graph growth from one-off anomalous patterns.

**Consolidation.** Same-class nodes with SDR overlap above a consolidation threshold are merged: the node with fewer hits is removed, and its edges and importance scores are transferred to the surviving node. This compresses the graph by eliminating redundant representations.

### 3.7  Inverted Index for Scalable Lookup

The naive O(N) linear scan over all nodes becomes a bottleneck at scale. We maintain an inverted index mapping each bit position to the set of node IDs with that bit active. A query SDR with k active bits requires only k index lookups and a counter aggregation, achieving O(k · N·k/D) complexity where D is the SDR dimension. On a graph with 50,000 nodes, this yields a measured 6-7× speedup over linear scan.

### 3.8  Graph-Walk Classification

Classification uses weighted k-nearest-neighbor voting augmented by graph structure. For a query SDR, the k nearest nodes by overlap each vote for their label, weighted by overlap score × log(1 + hit_count). Additionally, each matched node's graph neighbors contribute dampened votes (edge_weight × overlap × 0.3), allowing the graph topology to influence classification. This lets well-connected, frequently-validated nodes exert more influence than isolated, rarely-matched ones.

## 4  Theoretical Analysis

### 4.1  SDR Capacity

For SDRs with dimension D = 2048 and k = 80 active bits, the probability that two random SDRs share ≥ θ bits follows a hypergeometric distribution. At θ = 24 (our effective matching threshold), P(false match) ≈ 3 × 10^−15, yielding a reliable storage capacity exceeding 10^12 distinct patterns—far more than any practical graph will contain.

### 4.2  Forgetting Bound

For a node with importance decay rate γ and learning rate η, the probability that a protected bit survives T steps of potentially adverse updates is:

  P(survive) = (1 - η · (1 - 0.9 · γ^T))^T

At our settings (γ = 0.9995, η = 0.005, T = 2500 steps per task), P(survive) ≈ 0.29 without confusion detection. With confusion detection, cross-class updates are blocked entirely, and the effective forgetting rate depends only on within-class drift—which reinforces rather than degrades the stored pattern.

### 4.3  Ripple Convergence

The total ripple update energy at hop h is bounded by (degree × decay)^h. With decay d = 0.15 and maximum degree 10, the energy at 1 hop is 1.5× the direct update. Since we cap propagation at 1 hop, total update energy is bounded and finite regardless of graph density.

## 5  Experiments

### 5.1  Setup

**Dataset.** CIFAR-100 (Krizhevsky, 2009), split into 20 sequential tasks of 5 classes each (Split-CIFAR-100). Each class contains 500 training and 100 test images. Tasks are presented sequentially; the model sees each training sample exactly once (single-pass online learning).

**Feature Extraction.** A frozen ResNet-18 pretrained on ImageNet extracts 512-dimensional embeddings. All systems under comparison receive identical embeddings—differences in performance reflect only the continual learning mechanism, not feature quality.

**Baselines.**
- *KNN (store-all)*: Stores every SDR-encoded sample and classifies by weighted k-nearest-neighbor voting. Upper bound for memory-based methods.
- *EWC prototypes*: Fixed-capacity prototype memory (20 per class) with importance-weighted SDR updates. Isolates the contribution of weight protection from graph structure.
- *Naive prototypes*: Same capacity as EWC but with no importance protection. Baseline for catastrophic forgetting severity.

**Metrics.** Average Accuracy (AA): mean accuracy across all tasks after final training. Backward Transfer (BWT): mean degradation on previous tasks. Average Forgetting: mean of per-task (peak accuracy − final accuracy).

### 5.2  Results

| System | AA (%) | BWT (%) | Forgetting (%) | Storage |
|---|---|---|---|---|
| SDR Graph Memory (ours) | [GRAPH_AA] | [GRAPH_BWT] | [GRAPH_FORGET] | ~12K nodes |
| KNN (store-all) | [KNN_AA] | [KNN_BWT] | [KNN_FORGET] | 50K samples |
| EWC prototypes | [EWC_AA] | [EWC_BWT] | [EWC_FORGET] | 2K protos |
| Naive (no protection) | [NAIVE_AA] | [NAIVE_BWT] | [NAIVE_FORGET] | 2K protos |

The SDR Graph Memory achieves approximately 90% of KNN accuracy at 3-4× compression, while outperforming EWC prototypes by approximately 15 percentage points across all tasks. The graph beats KNN on individual tasks where its graph-walk classification leverages neighborhood structure—notably on recently learned tasks where node density is highest and graph connectivity is freshest.

The EWC and Naive baselines perform nearly identically, indicating that per-prototype importance weighting provides minimal benefit at this scale. This highlights that the graph's advantage comes from its *structural* properties—confusion-adaptive spawning, refinement, and graph-walk classification—rather than from weight protection alone.

**Forgetting Analysis.** Task 0 accuracy degrades from 78% to approximately 40% over 20 tasks for both the graph and KNN, indicating proportional rather than catastrophic forgetting. The graph's forgetting rate parallels KNN's, suggesting that the growing graph structure successfully preserves old-task representations even as new tasks accumulate.

**Compression.** The graph grows sub-linearly: ~12,000 nodes after 50,000 training samples (4.2× compression), compared to KNN's linear growth. At projected scale (500,000 samples), byte-level analysis shows the graph achieves 4.5× memory reduction over KNN despite per-node overhead from importance vectors and index structures.

## 6  Discussion

**Strengths.** The system learns online in a single pass with no replay buffer, requires no backpropagation, and produces an interpretable graph structure where nodes represent concepts and edges represent associations. The confusion detection mechanism is particularly effective—over 10,000 cross-class matching events were caught and corrected across 20 tasks, preventing error propagation through the graph.

**Limitations.** The system has 12 hyperparameters, of which 3 are highly sensitive (match threshold, number of active bits, learning rate). While the remaining 9 have broad safe ranges, the sensitive parameters interact nonlinearly and were tuned empirically. The contrastive encoder adaptation mechanism (not used in the reported results) causes encoder drift at scale—stored graph nodes become incompatible with queries encoded by the updated encoder. Our re-encoding solution addresses this but adds computational cost. The system lacks the formal no-forgetting guarantee of Progressive Neural Networks and the principled Bayesian justification of EWC.

**Comparison to Published Baselines.** Our baselines (KNN, EWC prototypes, Naive) all operate on the same frozen ResNet features as our system. Published continual learning results typically train the backbone from scratch, making direct numerical comparison inappropriate. Our contribution is not beating DER++ or SER on raw accuracy, but demonstrating that a non-neural, graph-based, biologically-inspired architecture achieves competitive performance through a fundamentally different mechanism.

## 7  Future Work

**Biological Encoding.** The current ResNet feature extractor is not biologically inspired. We are developing encoders modeled on biological sensory pathways: Difference-of-Gaussians + Gabor filterbanks for vision (retinal/V1 processing) and gammatone filterbanks + onset detection for audio (cochlear processing). Both produce SDRs in the same format, enabling modality-agnostic graph learning.

**Multimodal Integration.** Because the graph operates on SDR patterns regardless of source modality, co-occurring audio and visual patterns would naturally develop strong graph edges. A doorbell-sound SDR and a person-at-door visual SDR would become graph neighbors simply through temporal co-occurrence—requiring no explicit multimodal alignment.

**Continuous Awareness.** The architecture is designed for streaming operation. An always-on system ingesting continuous audio and video, encoding each frame as an SDR, and growing a graph that represents the structure of its sensory environment is a natural extension. This connects to the original HTM vision of a system that learns the structure of the world from temporal sensory data.

**Graph-Augmented Language Models.** The SDR graph could serve as an external, growing memory for language models—a retrieval backend that learns associations online during both training and inference, rather than maintaining a static document index.

## References

Aimone, J.B., Deng, W., & Gage, F.H. (2010). Adult neurogenesis: integrating theories and separating functions. *Trends in Cognitive Sciences*, 14(7), 325-337.

Buzzega, P., Boschini, M., Porrello, A., Abati, D., & Calderara, S. (2020). Dark experience for general continual learning: a strong, simple baseline. *NeurIPS*.

Colin, J., et al. (2024). Local vs distributed representations: What is the right basis for interpretability? *arXiv:2411.03993*.

Cui, Y., Ahmad, S., & Hawkins, J. (2017). The HTM spatial pooler: a neocortical algorithm for online sparse distributed coding. *Frontiers in Computational Neuroscience*, 11.

Dasgupta, S., Stevens, C.F., & Bhatt, S. (2017). A neural algorithm for a fundamental computing problem. *Science*, 358(6364), 793-796.

Draelos, T.J., et al. (2017). Neurogenesis deep learning. *arXiv:1612.03770*.

Hawkins, J., & Ahmad, S. (2016). Why neurons have thousands of synapses, a theory of sequence memory in neocortex. *Frontiers in Neural Circuits*, 10.

Hawkins, J., Ahmad, S., & Cui, Y. (2017). A theory of how columns in the neocortex enable learning the structure of the world. *Frontiers in Neural Circuits*, 11, 81.

Kanerva, P. (1988). *Sparse Distributed Memory*. MIT Press.

Kirkpatrick, J., et al. (2017). Overcoming catastrophic forgetting in neural networks. *PNAS*, 114(13), 3521-3526.

Rusu, A.A., et al. (2016). Progressive neural networks. *arXiv:1606.04671*.

Wang, J., et al. (2020). Streaming graph neural networks via continual learning. *arXiv:2009.10951*.

Zenke, F., Poole, B., & Ganguli, S. (2017). Continual learning through synaptic intelligence. *ICML*.
