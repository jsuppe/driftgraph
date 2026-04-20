# SDR Graph Memory

**Neurogenetic Sparse Graph Memory for Continual Learning**

A biologically-inspired continual-learning architecture that combines sparse
distributed representations (SDRs) with a dynamically growing graph memory.
Unlike fixed-capacity neural networks that suffer catastrophic forgetting,
this system:

- **Grows** new nodes where knowledge gaps exist (neurogenesis)
- **Updates** existing nodes via importance-weighted Hebbian learning
- **Refines** known concepts with child nodes that capture within-class variation
- **Detects confusion** and adaptively hardens node thresholds to prevent cross-class contamination

No backpropagation. No replay buffer. Single online pass over the data.

## Headline result

On **Split-CIFAR-100** (20 sequential tasks × 5 classes), with a frozen ResNet-18
feature extractor shared across all systems:

| System | Avg. Accuracy | Backward Transfer | Forgetting | Storage |
|---|---:|---:|---:|---:|
| **SDR Graph Memory (ours)** | **31.7 %** | -24.7 % | 23.6 % | 13,485 nodes |
| k-NN (store-all) | 36.0 % | -12.4 % | 11.8 % | 50,000 samples |
| EWC prototypes | 18.1 % | -10.8 % | 10.2 % | 2,000 prototypes |
| Naive prototypes | 18.0 % | -10.8 % | 10.2 % | 2,000 prototypes |

3.7× memory compression vs. store-all, 13.6 points above EWC — despite using
zero gradient updates.

## Repository layout

| Path | Purpose |
|---|---|
| `sdr-benchmark/` | Python implementation + experiment runners |
| `sdr-docs/` | 15 numbered markdown docs covering concept, architecture, bugs, theory, results |
| `paper/` | LaTeX workshop paper (`paper.tex` → `paper.pdf`) |
| `CLAUDE.md` | Guidance for Claude Code when working in this repo |

Start with [`sdr-docs/README.md`](sdr-docs/README.md) for the full research
record, or [`paper/paper.pdf`](paper/paper.pdf) for the paper itself.

## Quick start

```bash
# 1. Create a Python environment
python -m venv sdr-benchmark
sdr-benchmark/Scripts/activate      # Windows
# source sdr-benchmark/bin/activate # macOS/Linux

# 2. Install dependencies
cd sdr-benchmark
pip install -r requirements.txt

# 3. Smoke test (CIFAR-100 downloads automatically, ~170 MB)
python run_benchmark.py --tasks 3 --samples 200

# 4. Full benchmark (20 tasks, ~5 h on GPU for feature extraction + CPU graph)
python run_benchmark.py

# 5. Multi-seed (5 seeds × full benchmark, ~25 h)
python run_multi_seed.py --seeds 42 43 44 45 46

# 6. Ablation study (7 configurations)
python run_ablation.py --tasks 10

# 7. Split-Tiny-ImageNet (40 tasks × 5 classes, downloads ~240 MB)
python run_tinyimagenet.py
```

Results land in `sdr-benchmark/results/`. Feature caches (`data/*_features.npz`)
and raw datasets are regenerated on first run.

## Building the paper

```bash
cd paper
build.bat          # Windows, auto-detects MiKTeX
```

Update a single file (`paper/results.tex`) to swap in new numbers — the paper
body uses only named macros.

## How it works (one page)

**Encoding pipeline.** Raw image → frozen ResNet-18 (512-d) → PCA whitening
(256-d) → fixed random projection (2048-d) → winner-take-all (80 active bits).
The resulting SDR has ≈3.9 % sparsity with a false-match probability of ~3×10⁻¹⁵
between unrelated inputs.

**Three-action learning.** For each new (SDR, label) pair, the graph either:
  1. **Spawns** a new node (no close match exists),
  2. **Updates** the best-matching node via per-bit importance-weighted Hebbian
     learning (good match, low novelty), or
  3. **Refines** by gently updating the parent *and* spawning a child with the
     full input SDR (good match, high novelty — captures variations).

**Confusion detection.** If the best-matching node has a different label, its
local match threshold is raised so it becomes harder to match in the future,
and a fresh node is spawned for the correct class. No cross-class update ever
happens.

**Classification.** Weighted k-NN over the graph, with graph neighbours
contributing dampened votes — topology acts as structural regularisation.

See [`sdr-docs/04-ARCHITECTURE-DEEP-DIVE.md`](sdr-docs/04-ARCHITECTURE-DEEP-DIVE.md)
for the full description.

## Citing

If you use this work, please cite:

```bibtex
@misc{suppe2026sdrgraph,
  title   = {Neurogenetic Sparse Graph Memory for Continual Learning},
  author  = {Suppe, Jon},
  year    = {2026},
  howpublished = {\url{https://github.com/<win-user>ppe/sdr-graph-memory}},
  note    = {Preprint}
}
```

## License

MIT — see [LICENSE](LICENSE).
