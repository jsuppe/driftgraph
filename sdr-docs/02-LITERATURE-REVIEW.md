# 02 — Literature Review

## Areas surveyed

Five research areas were searched for overlap with our approach. The conclusion: no prior work combines all pieces.

## 1. Numenta / Hierarchical Temporal Memory (HTM)

The closest philosophical ancestor. HTM focuses on sequence learning, continual learning, and sparse distributed representations. Uses local, unsupervised Hebbian learning rules with very sparse activations. Jeff Hawkins' work at Numenta is ground zero for SDR-based computing. Their NuPIC framework is open source.

**Overlap with our work:** SDR encoding, local learning rules, online operation.
**Gap:** HTM operates on a fixed architecture — no node spawning, no graph growth.

Key papers:
- Hawkins and Ahmad (2016). Why neurons have thousands of synapses. *Frontiers in Neural Circuits*, 10.
- Hawkins, Ahmad, Cui (2017). A theory of how columns enable learning. *Frontiers in Neural Circuits*, 11, 81.
- Cui, Ahmad, Hawkins (2017). The HTM spatial pooler. *Frontiers in Computational Neuroscience*, 11.

## 2. Neurogenesis Deep Learning

Inspired by adult hippocampal neurogenesis, researchers explored adding new neurons to deep layers of neural networks. Tran et al. (2022) showed computationally that neurogenesis-like replacement/turnover in CNNs acts as an effective regularizer, performing comparably to dropout on CIFAR-10.

**Overlap with our work:** Growing new nodes during learning.
**Gap:** Operates within fixed layer-based architectures. Replaces existing neurons rather than adding new ones in a graph topology.

Key papers:
- Tran, Santoro, Liu, Josselyn, Richards, Frankland (2022). Adult neurogenesis acts as a neural regularizer. *PNAS*, 119(45), e2206704119.
- Draelos et al. (2017). Neurogenesis deep learning. *arXiv:1612.03770*. (Note: first author unverified, excluded from paper citations)

## 3. Progressive Neural Networks (DeepMind, 2016)

Eliminates catastrophic forgetting by design: freeze all previous column parameters, add new columns with lateral connections for each new task. Growth is architectural expansion, not local.

**Overlap with our work:** Architecture grows to accommodate new knowledge.
**Gap:** Growth is rigid (entire new columns), not local to a graph neighborhood. Much less efficient.

Key paper:
- Rusu et al. (2016). Progressive neural networks. *arXiv:1606.04671*.

## 4. Elastic Weight Consolidation (DeepMind, 2017)

Protects important weights using Fisher information. Not all weights matter equally for past knowledge, so you can update some aggressively while protecting others.

**Overlap with our work:** The "update existing weights" half of our hybrid. Our per-bit importance is a direct analogue of EWC's Fisher-based protection, applied at the bit level.
**Gap:** No structural growth. Fixed-capacity network that can run out of room.

Key paper:
- Kirkpatrick et al. (2017). Overcoming catastrophic forgetting in neural networks. *PNAS*, 114(13), 3521-3526.

## 5. Dynamic Graph Neural Networks

Growing body of work on GNNs that handle nodes and edges appearing/disappearing over time. Streaming GNN models train incrementally for up-to-date node representations. Some use RL-driven controllers to determine optimal node addition/pruning schedules.

**Overlap with our work:** Graph substrate that changes during learning.
**Gap:** These use graphs as input data to be classified, not as the learning substrate itself.

Key paper:
- Wang et al. (2020). Streaming graph neural networks via continual learning. *arXiv:2009.10951*.

## 6. Fly Olfactory Circuit

Dasgupta, Stevens, and Navlakha (2017) discovered that the fruit fly olfactory circuit implements locality-sensitive hashing via sparse random projections. ~50 projection neurons fan out to ~2000 Kenyon cells via sparse random connections, then winner-take-all selects the top 5% — producing a sparse binary hash of the input odor. This is computationally identical to our SDR encoding pipeline.

Key paper:
- Dasgupta, Stevens, Navlakha (2017). A neural algorithm for a fundamental computing problem. *Science*, 358(6364), 793-796.

## 7. Sparse Distributed Memory (Kanerva)

Pentti Kanerva formalized SDM in 1988 as a mathematical model of human long-term memory. Uses high-dimensional binary space for storage and retrieval. The foundational theoretical work for everything SDR-based.

Key paper:
- Kanerva (1988). *Sparse Distributed Memory*. MIT Press.

## Summary: where our work sits

| System | SDR | Local learning | Node spawning | Graph substrate | Online |
|---|---|---|---|---|---|
| HTM (Numenta) | Yes | Yes | No | No | Yes |
| Neurogenesis DL | No | No | Yes (in layers) | No | Batch |
| Progressive Nets | No | No | Yes (columns) | No | Sequential |
| EWC | No | Yes (importance) | No | No | Sequential |
| Dynamic GNNs | No | Backprop | Graph input | Data, not substrate | Varies |
| **Our system** | **Yes** | **Yes** | **Yes (local)** | **Yes** | **Yes** |
