# SDR Graph Memory — Benchmark Suite

**Neurogenetic Sparse Graph Memory for Continual Learning**

A novel continual learning architecture that combines sparse distributed
representations (SDR) with a dynamically growing graph structure. Instead
of fixed-size networks that catastrophically forget, this system:

- **Grows** new nodes where knowledge gaps exist (neurogenesis)
- **Protects** established knowledge via per-bit importance (EWC-inspired)
- **Refines** existing concepts with child nodes for nuance
- **Adapts** its encoder through contrastive feedback from the graph

## Quick Start

```bash
# On your Ubuntu server (<linux-host>)
cd ~/dev
git clone <this-repo>
cd sdr-benchmark

# Install dependencies
pip install torch torchvision numpy networkx scikit-learn matplotlib tqdm

# Run the full benchmark (Split-CIFAR-100, 20 tasks × 5 classes)
python run_benchmark.py

# Run a quick smoke test (5 tasks only)
python run_benchmark.py --tasks 5 --samples 200
```

## Hardware Requirements

- **Minimum**: 16GB RAM, any GPU (for ResNet feature extraction only)
- **Recommended**: Your 5090 + 3090 setup. Feature extraction is one-time
  and takes ~2 min on GPU. The graph memory itself runs on CPU.

## Architecture

```
Raw Image → [Frozen ResNet-18] → 512d embedding
         → [Whitened SDR Encoder] → 2048-bit SDR (80 active)
         → [Graph Memory] → learn / classify
                ↓ feedback
         → [Contrastive Encoder Adapt]
```

## Benchmark: Split-CIFAR-100

- **Dataset**: CIFAR-100 (100 classes, 500 train + 100 test per class)
- **Protocol**: 20 sequential tasks, 5 new classes per task
- **Metrics**: Average Accuracy (AA), Backward Transfer (BWT),
  Forward Transfer (FWT), graph compression ratio

### Systems Compared

| System | Type | Description |
|--------|------|-------------|
| **SDR Graph (ours)** | Hybrid | Growing graph + contrastive encoder |
| Naive fine-tune | Baseline | Single model, no protection |
| EWC | Regularization | Elastic weight consolidation |
| PackNet | Architecture | Progressive pruning + freezing |
| KNN-SDR | Memory | Store-all, no graph structure |
| Cumulative | Upper bound | Retrain on all data every task |

## Paper Outline

**Title**: "Neurogenetic Sparse Graph Memory: Continual Learning through
Adaptive SDR Encoding and Dynamic Graph Growth"

### 1. Introduction
- Catastrophic forgetting remains unsolved for online learning
- Biological brains use neurogenesis + sparse coding, not fixed architectures
- We propose a hybrid: grow the network AND update existing weights,
  guided by sparse distributed representations on a graph substrate

### 2. Related Work
- SDR / HTM (Numenta, Hawkins): local Hebbian learning, no graph structure
- Neurogenesis Deep Learning (Draelos 2017): node addition in fixed layers
- Progressive Neural Networks (Rusu 2016): column addition, no local growth
- EWC (Kirkpatrick 2017): weight protection, no architectural growth
- Dynamic Graph Neural Networks: graph changes, but as task not substrate

### 3. Method
- 3.1 SDR Encoding with contrastive online adaptation
- 3.2 Graph memory with three-action learning (spawn/update/refine)
- 3.3 Importance-weighted protection (per-bit EWC)
- 3.4 Multi-hop ripple updates (neighborhood learning)
- 3.5 Confusion detection and adaptive local thresholds
- 3.6 Graph lifecycle: pruning and consolidation

### 4. Experiments
- 4.1 Split-CIFAR-100 (main benchmark)
- 4.2 Ablation study (each component's contribution)
- 4.3 Compression analysis (nodes vs stored samples vs accuracy)
- 4.4 Graph structure analysis (clustering, generational depth)
- 4.5 Encoder adaptation dynamics

### 5. Results & Discussion
### 6. Conclusion & Future Work

## File Structure

```
sdr-benchmark/
├── README.md              # This file
├── run_benchmark.py        # Main experiment entry point
├── encoder.py              # Contrastive SDR encoder + feature extractor
├── graph_memory.py         # SDR Graph Memory V4
├── metrics.py              # CL metrics (AA, BWT, FWT)
├── baselines/
│   ├── knn_baseline.py     # Store-all KNN
│   ├── ewc_baseline.py     # Elastic Weight Consolidation
│   └── naive_baseline.py   # Fine-tune without protection
└── results/                # Output plots and logs
```
