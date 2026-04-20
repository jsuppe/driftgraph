# 05 — CIFAR-100 Benchmark Suite

## Overview

A complete benchmark suite for evaluating the SDR Graph Memory on Split-CIFAR-100: 100 classes split into 20 sequential tasks of 5 classes each. The model sees each training sample exactly once (single-pass online learning).

## File inventory

### Core system

| File | Purpose |
|---|---|
| `encoder.py` | ResNet-18 feature extractor + contrastive SDR encoder with batch/online whitening |
| `graph_memory.py` | Full SDR graph memory with inverted index integration, re-encoding support, raw feature storage |
| `sdr_index.py` | Inverted index for O(sparsity) SDR lookup (6-7x speedup over linear scan) |
| `baselines/__init__.py` | KNN (store-all), EWC prototypes, Naive prototypes |
| `metrics.py` | Average Accuracy, Backward Transfer, Forgetting computation |

### Experiment scripts

| File | Purpose | Usage |
|---|---|---|
| `run_benchmark.py` | Main 20-task benchmark | `python run_benchmark.py` (frozen encoder, default) |
| `run_ablation.py` | Component isolation (7 configs) | `python run_ablation.py` |
| `run_sensitivity.py` | Hyperparameter sweep | `python run_sensitivity.py --quick` or `--cifar --tasks 10` |
| `run_published_baselines.py` | Avalanche CL library integration | `python run_published_baselines.py` (requires avalanche-lib) |

### Analysis modules

| File | Purpose |
|---|---|
| `theory.py` | SDR capacity bounds, forgetting bounds, ripple convergence proofs |
| `memory_analysis.py` | Byte-level memory footprint comparison (graph vs KNN vs EWC) |
| `stability.py` | Encoder feedback loop stability monitor (tracks drift when contrastive is ON) |

## How to run

### Prerequisites

```bash
pip install torch torchvision numpy networkx scikit-learn matplotlib
```

CIFAR-100 downloads automatically on first run (~170MB).

### Quick smoke test

```bash
python run_benchmark.py --tasks 5 --samples 500
```

Runs 5 tasks with 500 samples each. Takes ~2 minutes. Validates everything works.

### Full benchmark (reported results)

```bash
python run_benchmark.py
```

Runs all 20 tasks with all ~2500 samples per task, frozen encoder. Takes ~5 hours on a system with GPU for feature extraction. Features are cached to `data/train_features.npz` and `data/test_features.npz` after first extraction.

### Command-line flags

| Flag | Effect |
|---|---|
| `--tasks N` | Limit to first N tasks (default: all 20) |
| `--samples N` | Max samples per task (default: all ~2500) |
| `--device auto/cuda/cpu` | PyTorch device for feature extraction |
| `--contrastive` | Enable contrastive encoder adaptation (OFF by default, causes drift) |
| `--online-whitening` | Use incremental Welford whitening (no data peeking) |

### Sensitivity analysis

```bash
python run_sensitivity.py --quick              # Digits dataset, seconds
python run_sensitivity.py --cifar --tasks 10   # CIFAR-100, 10 tasks, ~2-3 hours
python run_sensitivity.py --cifar              # Full CIFAR-100, many hours
```

## Data flow

1. CIFAR-100 images → ResNet-18 → 512-d features (cached to disk)
2. Features → PCA whitening (fit on 2000 random samples) → 256-d decorrelated
3. 256-d → random projection → 2048-d → winner-take-all → 80-active-bit SDR
4. SDR → graph memory learn() → spawn/update/refine action
5. After each task: evaluate all systems on all seen classes' test sets
6. After all tasks: compute AA, BWT, forgetting metrics; save results and plots

## Output structure

After a run, results are saved to `results/`:
- `benchmark_results.png` — accuracy-over-tasks plot
- `benchmark_results.json` — full per-task accuracy matrices
- `sensitivity_results.png` — parameter sweep plots (if sensitivity was run)

## Key implementation details

### Feature caching

ResNet extraction happens once and results are saved as `.npz` files. Subsequent runs load from cache, skipping the GPU-intensive extraction step.

### Task ordering

Tasks are deterministic (seeded RNG). The default task order for seed=42 begins: `[[59, 21, 56, 18, 33], [42, 50, 27, 92, 71], [2, 25, 24, 52, 81], ...]`. This ensures reproducibility across runs.

### Graph parameters used in reported results

```python
SDRGraphMemory(
    sdr_dim=2048, match_threshold=0.20, novelty_threshold=0.30,
    max_neighbors=10, learning_rate=0.005, spawn_connect_k=5,
    importance_decay=0.9995, ripple_decay=0.15,
    confusion_penalty=0.03, prune_after=50000, prune_min_hits=1,
)
```

Note: `match_threshold` is 0.20 for CIFAR-100 (vs 0.35-0.55 for digits) because ResNet features are more discriminative, requiring less aggressive thresholding.
