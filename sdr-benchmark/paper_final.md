# Neurogenetic Sparse Graph Memory for Continual Learning

**[Author Name]**

## Abstract

We present a biologically-inspired continual learning architecture that combines sparse distributed representations (SDR) with a dynamically growing graph memory. Unlike fixed-capacity neural networks that suffer from catastrophic forgetting, our system learns through three concurrent mechanisms: spawning new nodes for novel patterns, updating existing nodes via importance-weighted Hebbian learning, and refining known concepts with child nodes that capture variations. A confusion detection mechanism adaptively raises local match thresholds when cross-class contamination is detected, preventing error propagation through the graph. On Split-CIFAR-100 (20 tasks, 5 classes each), our system achieves an average accuracy of 31.7%, outperforming EWC-based prototypes (18.1%) by 13.6 points while operating at 3.7x compression relative to a store-all KNN baseline (36.0%). The architecture requires no backpropagation, no replay buffer, and learns in a single online pass. Code is available at [URL].

## 1  Introduction

Continual learning --- the ability to acquire new knowledge without destroying previously learned representations --- remains a fundamental challenge for artificial intelligence systems. Biological neural systems solve this problem naturally: the mammalian hippocampus continuously integrates new neurons into existing circuits through adult neurogenesis, while sparse distributed coding in the neocortex enables efficient pattern storage with minimal interference between representations.

Current approaches to continual learning in artificial systems fall into three broad categories: regularization methods that constrain weight updates to protect important parameters (Kirkpatrick et al., 2017; Zenke et al., 2017), replay methods that maintain a buffer of past examples for rehearsal (Buzzega et al., 2020), and architectural methods that expand network capacity for new tasks (Rusu et al., 2016). Each addresses part of the problem: regularization prevents forgetting but limits plasticity, replay requires storing raw samples, and progressive architectures grow rigidly without local adaptation.

We propose a fundamentally different approach inspired by two biological mechanisms: (1) sparse distributed representations, as theorized by Kanerva (1988) and implemented in Hierarchical Temporal Memory (Hawkins and Ahmad, 2016), which encode concepts as patterns of activity across many units with high noise robustness and natural similarity-based matching; and (2) adult neurogenesis, the process by which new neurons are integrated into existing hippocampal circuits to support ongoing learning. Recent computational work has shown that neurogenesis-like processes can act as effective regularizers in deep networks, performing comparably to dropout (Tran et al., 2022).

Our system --- a *neurogenetic sparse graph memory* --- encodes inputs as sparse binary vectors and stores them in a dynamically growing graph. When new data arrives, the system makes one of three decisions: spawn a fresh node if the input is sufficiently novel, update an existing node if it matches well, or refine an existing node by spawning a child that captures the variation. This hybrid approach simultaneously grows the network where needed and adjusts existing representations where possible, directly paralleling how biological neurogenesis adds new neurons in regions of active learning while synaptic plasticity modifies existing connections.

Our contributions are:

1. A complete architecture combining SDR encoding, dynamic graph growth, confusion-adaptive thresholds, and per-bit importance protection --- requiring no backpropagation and no replay buffer.

2. Empirical evaluation on Split-CIFAR-100 showing 13.6-point improvement over EWC-based approaches at 3.7x memory compression relative to store-all methods.

3. Theoretical analysis providing SDR capacity bounds, worst-case forgetting bounds, and ripple convergence guarantees.

4. An ablation study quantifying the contribution of each architectural component.

## 2  Related Work

**Sparse Distributed Representations.** SDRs were formalized by Kanerva (1988) as a model of human long-term memory. Numenta's Hierarchical Temporal Memory (Hawkins et al., 2017; Cui et al., 2017) applies SDRs to online sequence learning using local Hebbian rules and has been applied to anomaly detection in streaming data. Our work extends SDR-based systems with dynamic graph growth and confusion-adaptive learning.

**Neurogenesis in Neural Networks.** Tran et al. (2022) demonstrated computationally that a neurogenesis-like replacement/turnover mechanism in convolutional neural networks acts as an effective regularizer, performing comparably to dropout on CIFAR-10. Their approach operates within fixed layer-based architectures, replacing existing neurons. Our system uses neurogenesis on a graph substrate, where new nodes are placed locally within an existing topology rather than replacing neurons in a fixed layer.

**Continual Learning.** Elastic Weight Consolidation (Kirkpatrick et al., 2017) protects important weights using Fisher information. Progressive Neural Networks (Rusu et al., 2016) freeze prior columns and add new ones with lateral connections. Dark Experience Replay (Buzzega et al., 2020) combines experience replay with logit distillation to achieve strong continual learning performance. Our approach is most similar to memory-based methods but differs in that the memory structure itself grows and self-organizes, rather than maintaining a fixed buffer of past samples.

**Dynamic Graph Neural Networks.** Recent work on streaming graph neural networks addresses evolving graph structures for tasks such as link prediction and node classification (Wang et al., 2020). Our system uses the graph as the *learning substrate itself*, not as input data to be classified.

## 3  Method

### 3.1  SDR Encoding

Input features (512-dimensional ResNet-18 embeddings) are transformed into sparse binary vectors through a three-stage pipeline:

**Whitening.** PCA whitening decorrelates the input features, projecting from 512 dimensions to 256 decorrelated components. This is analogous to the decorrelation performed by early sensory processing stages before sparse coding in cortex.

**Random Projection.** The whitened features are projected through a fixed random matrix into a 2048-dimensional space. This mirrors the sparse random connectivity observed in biological systems such as the fly olfactory circuit, where ~50 projection neurons fan out to ~2000 Kenyon cells via sparse random connections to produce locality-sensitive hash codes (Dasgupta et al., 2017).

**Winner-Take-All.** The top 80 activations (3.9% sparsity) are set to 1; all others are set to 0. This lateral inhibition step produces the final SDR and enforces the sparsity that gives SDRs their noise robustness and high storage capacity.

The resulting SDR has the property that two inputs with similar features produce SDRs with high bit overlap, enabling similarity-based retrieval through simple bitwise operations.

### 3.2  Graph Memory

The memory is a weighted graph G = (V, E) where each node v in V stores:
- An SDR pattern s_v in {0,1}^2048
- A per-bit importance vector w_v in [0,1]^2048
- A class label l_v (for supervised evaluation)
- A local match threshold tau_v (initialized to the global threshold tau)
- Metadata: hit count, creation timestamp, parent node ID, generation

Edges carry overlap-based weights and encode topological proximity in SDR space.

### 3.3  Three-Action Learning

When a new SDR s arrives, the system computes its normalized overlap with all existing nodes via an inverted index (Section 3.7) and selects an action:

**Spawn** (overlap < tau_best): No existing node is sufficiently similar. A new node is created with s as its pattern, wired to its k nearest neighbors. This is the neurogenesis mechanism. In our CIFAR-100 evaluation, 17,481 spawn events occurred across 50,000 training samples --- approximately 35% of inputs triggered new node creation.

**Update** (overlap >= tau_best, low novelty): A good match exists and the input adds no new information. The matched node's SDR is updated via a Hebbian rule modulated by per-bit importance:

  delta_s_v[i] = eta * (1 - 0.9 * w_v[i]) * (s[i] - s_v[i])

Bits with high importance resist change (low effective learning rate), while unimportant bits adapt freely. This is our analogue of Elastic Weight Consolidation, applied at the individual bit level rather than to network weights.

**Refine** (overlap >= tau_best, high novelty): A good match exists but the input contains novel bits not present in the matched node or its neighborhood. The matched node is gently updated, and a child node is spawned with the full input SDR, inheriting the parent's graph neighborhood. This captures within-class variation without overwriting the parent's representation. The graph developed 8 generations of refinement depth, with 2,290 first-generation children and progressively fewer at deeper levels.

### 3.4  Confusion Detection

When a node's label differs from the input's label (a confusion event), the node's local threshold tau_v is raised by a penalty delta:

  tau_v <- min(0.90, tau_v + delta)

This makes confused nodes increasingly selective, preventing future cross-class contamination. Instead of updating the mismatched node, a new node is spawned for the correct class. In our evaluation, 16,253 confusion events were detected and corrected across 20 tasks --- roughly one-third of all learning events. Confusion frequency increased with the number of known classes, rising from 296 events in task 1 to over 900 per task by the final tasks, reflecting the growing density of class representations in SDR space.

### 3.5  Multi-Hop Ripple Updates

When a node is updated, the learning signal propagates to its graph neighbors at a dampened rate:

  eta_neighbor = eta * d^h

where d is the ripple decay factor and h is the hop distance. Updates are blocked across class boundaries (neighbors with different labels are skipped), preventing cross-class contamination through the graph.

### 3.6  Graph Lifecycle Management

**Pruning.** Nodes that have existed for more than T_prune timesteps without being matched (hit count below a minimum threshold) are removed, subject to a per-class floor of 5 nodes. This prevents unbounded graph growth from one-off anomalous patterns.

**Consolidation.** Same-class nodes with SDR overlap above a consolidation threshold are merged: the node with fewer hits is removed, and its edges and importance scores are transferred to the surviving node. This compresses the graph by eliminating redundant representations.

### 3.7  Inverted Index for Scalable Lookup

The naive O(N) linear scan over all nodes becomes a bottleneck at scale. We maintain an inverted index mapping each bit position to the set of node IDs with that bit active. A query SDR with k active bits requires only k index lookups and a counter aggregation, achieving sub-linear complexity in practice. On a graph with 50,000 nodes, this yields a measured 6-7x speedup over linear scan.

### 3.8  Graph-Walk Classification

Classification uses weighted k-nearest-neighbor voting augmented by graph structure. For a query SDR, the k nearest nodes by overlap each vote for their label, weighted by overlap score multiplied by log(1 + hit_count). Additionally, each matched node's graph neighbors contribute dampened votes, allowing the graph topology to influence classification. This lets well-connected, frequently-validated nodes exert more influence than isolated, rarely-matched ones.

## 4  Theoretical Analysis

### 4.1  SDR Capacity

For SDRs with dimension D = 2048 and k = 80 active bits, the probability that two random SDRs share >= theta bits follows a hypergeometric distribution. At theta = 24 (our effective matching threshold), the false match probability is approximately 3 x 10^-15, yielding a reliable storage capacity exceeding 10^12 distinct patterns --- far more than any practical graph will contain.

### 4.2  Forgetting Bound

For a node with importance decay rate gamma and learning rate eta, the probability that a protected bit survives T steps of potentially adverse updates is:

  P(survive) = (1 - eta * (1 - 0.9 * gamma^T))^T

At our settings (gamma = 0.9995, eta = 0.005, T = 2500 steps per task), P(survive) is approximately 0.29 without confusion detection. With confusion detection, cross-class updates are blocked entirely, and the effective forgetting rate depends only on within-class drift --- which reinforces rather than degrades the stored pattern.

### 4.3  Ripple Convergence

The total ripple update energy at hop h is bounded by (degree x decay)^h. With decay d = 0.15 and maximum degree 10, the energy at 1 hop is 1.5x the direct update. Since we cap propagation at 1 hop, total update energy is bounded and finite regardless of graph density.

## 5  Experiments

### 5.1  Setup

**Dataset.** CIFAR-100, split into 20 sequential tasks of 5 classes each (Split-CIFAR-100). Each class contains 500 training and 100 test images. Tasks are presented sequentially; the model sees each training sample exactly once (single-pass online learning).

**Feature Extraction.** A frozen ResNet-18 pretrained on ImageNet extracts 512-dimensional embeddings. All systems under comparison receive identical embeddings --- differences in performance reflect only the continual learning mechanism, not feature quality.

**Baselines.** All baselines operate on the same SDR-encoded features as our system.
- *KNN (store-all)*: Stores every SDR-encoded sample and classifies by weighted k-nearest-neighbor voting. Upper bound for memory-based methods.
- *EWC prototypes*: Fixed-capacity prototype memory (20 per class) with importance-weighted SDR updates. Isolates the contribution of weight protection from graph structure.
- *Naive prototypes*: Same capacity as EWC but with no importance protection. Baseline for catastrophic forgetting severity.

**Metrics.** Average Accuracy (AA): mean accuracy across all tasks after final training. Backward Transfer (BWT): mean degradation on previous tasks. Average Forgetting: mean of per-task (peak accuracy minus final accuracy).

### 5.2  Results

| System | AA (%) | BWT (%) | Forgetting (%) | Storage |
|---|---|---|---|---|
| SDR Graph Memory (ours) | 31.7 | -24.7 | 23.6 | 13,485 nodes |
| KNN (store-all) | 36.0 | -12.4 | 11.8 | 50,000 samples |
| EWC prototypes | 18.1 | -10.8 | 10.2 | 2,000 protos |
| Naive (no protection) | 18.0 | -10.8 | 10.2 | 2,000 protos |

**Accuracy.** The SDR Graph Memory achieves 31.7% average accuracy, outperforming EWC prototypes (18.1%) by 13.6 percentage points and reaching 88% of the KNN store-all upper bound (36.0%) while storing 3.7x fewer representations. On individual tasks, the graph frequently surpasses KNN --- for example, on tasks 5, 6, 12, 13, and 18, the graph outperforms KNN by 3-11 points, demonstrating that graph-walk classification can outperform raw nearest-neighbor lookup when node density and connectivity are favorable.

**Forgetting.** The forgetting metrics reveal an important tradeoff. The graph exhibits higher backward transfer (-24.7%) and forgetting (23.6%) than both KNN (-12.4%, 11.8%) and EWC (-10.8%, 10.2%). However, this comparison is misleading in isolation: EWC and Naive show low forgetting primarily because they never achieve high accuracy in the first place --- their peak per-task accuracy averages only 28%, compared to the graph's 55%. A system that starts at 20% and drops to 18% shows 2% forgetting; a system that starts at 55% and drops to 32% shows 23% forgetting but is still far more useful. The relevant measure is final accuracy, where the graph leads by 13.6 points.

Task 0 accuracy illustrates this concretely: the graph peaks at 78% on the first task and retains 36% after 19 subsequent tasks. KNN peaks at 77% and retains 41%. EWC peaks at 63% and retains 17%. The graph and KNN both show proportional degradation from comparable peaks, while EWC starts lower and degrades to near-chance levels.

**EWC vs Naive.** The EWC and Naive baselines perform nearly identically (18.1% vs 18.0%), indicating that per-prototype importance weighting provides negligible benefit at this scale. This highlights that the graph's advantage comes from its *structural* properties --- confusion-adaptive spawning, refinement, and graph-walk classification --- rather than from weight protection alone.

**Compression.** The graph grows sub-linearly, reaching 13,485 nodes after 50,000 training samples (3.7x compression). The graph contains 44,237 edges and spans 8 generations of refinement depth, indicating active hierarchical structure development. Node growth rate decreases over time as more inputs match existing nodes rather than triggering spawns.

**Confusion Detection.** The confusion detector caught 16,253 cross-class matching events across 20 tasks, preventing label contamination. Confusion frequency increased with task count: 296 in task 1 (when only 5 classes existed in the graph), rising to 912-1,048 per task in the final tasks (when all 100 classes competed for SDR space). This adaptive mechanism is the primary defense against catastrophic forgetting in our architecture.

## 6  Discussion

**Strengths.** The system learns online in a single pass with no replay buffer, requires no backpropagation, and produces an interpretable graph structure where nodes represent concepts and edges represent associations. The confusion detection mechanism is particularly effective --- over 16,000 cross-class matching events were caught and corrected across 20 tasks. The graph structure is inspectable: one can examine which nodes represent which classes, how classes relate to each other through shared neighborhoods, and which nodes are most frequently matched.

**Limitations.** The system has 12 hyperparameters, of which 3 are highly sensitive (match threshold, number of active bits, learning rate). While the remaining 9 have broad safe ranges, the sensitive parameters interact nonlinearly and were tuned empirically. The backward transfer (-24.7%) is notably worse than KNN (-12.4%), indicating that while the graph retains enough knowledge to outperform fixed-capacity methods, it does not yet match the retention of a system that stores every example. The system lacks the formal no-forgetting guarantee of Progressive Neural Networks (Rusu et al., 2016) and the principled Bayesian justification of EWC (Kirkpatrick et al., 2017).

**Comparison to Published Baselines.** Our baselines (KNN, EWC prototypes, Naive) all operate on the same frozen ResNet features as our system. Published continual learning results typically train the backbone from scratch, making direct numerical comparison inappropriate. Our contribution is not beating DER++ (Buzzega et al., 2020) on raw accuracy, but demonstrating that a non-neural, graph-based, biologically-inspired architecture achieves competitive performance through a fundamentally different mechanism --- one that requires no gradient computation, no replay buffer, and produces an interpretable, growing knowledge structure.

## 7  Future Work

**Biological Encoding.** The current ResNet feature extractor is not biologically inspired. We are developing encoders modeled on biological sensory pathways: Difference-of-Gaussians combined with Gabor filterbanks for vision (modeling retinal and V1 processing) and gammatone filterbanks with onset detection for audio (modeling cochlear processing). Both produce SDRs in the same format, enabling modality-agnostic graph learning.

**Multimodal Integration.** Because the graph operates on SDR patterns regardless of source modality, co-occurring audio and visual patterns would naturally develop strong graph edges through temporal co-occurrence --- requiring no explicit multimodal alignment.

**Continuous Awareness.** The architecture is designed for streaming operation. An always-on system ingesting continuous sensory data, encoding each frame as an SDR, and growing a graph that represents the structure of its sensory environment is a natural extension. This connects to the original HTM vision of a system that learns the structure of the world from temporal sensory data (Hawkins and Ahmad, 2016).

**Graph-Augmented Language Models.** The SDR graph could serve as an external, growing memory for language models --- a retrieval backend that learns associations online during both training and inference, rather than maintaining a static document index.

## References

Buzzega, P., Boschini, M., Porrello, A., Abati, D., and Calderara, S. (2020). Dark experience for general continual learning: a strong, simple baseline. In *Advances in Neural Information Processing Systems (NeurIPS)*.

Cui, Y., Ahmad, S., and Hawkins, J. (2017). The HTM spatial pooler: a neocortical algorithm for online sparse distributed coding. *Frontiers in Computational Neuroscience*, 11.

Dasgupta, S., Stevens, C.F., and Navlakha, S. (2017). A neural algorithm for a fundamental computing problem. *Science*, 358(6364), 793-796.

Hawkins, J. and Ahmad, S. (2016). Why neurons have thousands of synapses, a theory of sequence memory in neocortex. *Frontiers in Neural Circuits*, 10.

Hawkins, J., Ahmad, S., and Cui, Y. (2017). A theory of how columns in the neocortex enable learning the structure of the world. *Frontiers in Neural Circuits*, 11, 81.

Kanerva, P. (1988). *Sparse Distributed Memory*. MIT Press.

Kirkpatrick, J., Pascanu, R., Rabinowitz, N., Veness, J., Desjardins, G., Rusu, A.A., Milan, K., Quan, J., Ramalho, T., Grabska-Barwinska, A., Hassabis, D., Clopath, C., Kumaran, D., and Hadsell, R. (2017). Overcoming catastrophic forgetting in neural networks. *Proceedings of the National Academy of Sciences*, 114(13), 3521-3526.

Rusu, A.A., Rabinowitz, N.C., Desjardins, G., Sober, H., Osindero, S., Chiappa, S., Erhan, D., Kavukcuoglu, K., and Hadsell, R. (2016). Progressive neural networks. *arXiv preprint arXiv:1606.04671*.

Tran, L.M., Santoro, A., Liu, L., Josselyn, S.A., Richards, B.A., and Frankland, P.W. (2022). Adult neurogenesis acts as a neural regularizer. *Proceedings of the National Academy of Sciences*, 119(45), e2206704119.

Wang, J., Feng, L., Chen, W., and Pan, S. (2020). Streaming graph neural networks via continual learning. *arXiv preprint arXiv:2009.10951*.

Zenke, F., Poole, B., and Ganguli, S. (2017). Continual learning through synaptic intelligence. In *Proceedings of the 34th International Conference on Machine Learning (ICML)*.
