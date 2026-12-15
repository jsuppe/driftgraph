# SDR Graph Memory

**Neurogenetic Sparse Graph Memory for Continual Learning** — and its
productization as a drift-detection substrate.

A biologically-inspired continual-learning architecture that combines sparse
distributed representations (SDRs) with a dynamically growing graph memory.
Unlike fixed-capacity neural networks that suffer catastrophic forgetting,
this system:

- **Grows** new nodes where knowledge gaps exist (neurogenesis)
- **Updates** existing nodes via importance-weighted Hebbian learning
- **Refines** known concepts with child nodes that capture within-class variation
- **Detects confusion** and adaptively hardens node thresholds to prevent cross-class contamination

No backpropagation. No replay buffer. Single online pass over the data.

## Where it works (and where it doesn't)

The project ran the same architecture across five qualitatively different
domains. The pattern that emerged — called the **consolidation window** —
is that the architecture's distinctive primitives (consolidation,
confusion-adaptive thresholds, graph-walk retrieval) pay off when base
retrieval sits in a *medium-difficulty* regime; neither saturated nor
catastrophically wrong.

| Domain | Base retrieval | Graph − base | Architecture state |
|---|---|---|---|
| CIFAR-100 classification | k-NN 35.7 % | **+13.2 pts over EWC** | structural compression (3.7×) |
| Tiny-ImageNet classification | k-NN 30.9 % | **+12.8 pts over EWC** | structural compression (4.9×) |
| Linux kernel V1 (drivers/net, 2y) | RAG 47.9 % | **+6.3 Recall@10** | consolidation + 92.9 % revert detection |
| Linux kernel V2a (5y) | RAG 39.1 % | +3.1 Recall@10 | still positive, narrower |
| Linux kernel V3b (1y, 174k multi-source) | RAG 91 % | ≈ 0 | saturated — no headroom |
| LongMemEval conversational drift | RAG 74.3 % | −10.5 pts | conversational text is dormant for consolidation |
| LoCoMo multi-session conversations | RAG 31.4 % | ≈ 0 | architecture dormant (compression 1.03×) |

Above ~90 % base recall there is no room. Below ~40 % there is no redundant
structure to consolidate on. In the middle, the architecture wins on
**accuracy × compression** rather than absolute accuracy.

## Headline results

### Split-CIFAR-100 (5 seeds, 20 tasks × 5 classes)

| System | Avg. Accuracy | Backward Transfer | Forgetting | Storage |
|---|---:|---:|---:|---:|
| **SDR Graph Memory (ours)** | **31.6 % ± 0.3** | −25.2 % | 24.1 % | 13,444 nodes |
| k-NN (store-all) | 35.7 % ± 0.5 | −12.8 % | 12.2 % | 50,000 samples |
| EWC prototypes | 18.5 % ± 0.5 | −10.2 % | 9.7 % | 2,000 prototypes |
| Naive prototypes | 18.4 % ± 0.5 | −10.2 % | 9.7 % | 2,000 prototypes |

3.7× memory compression vs. store-all, 13.2 points above EWC.

### Split-Tiny-ImageNet (3 seeds, 40 tasks × 5 classes)

| System | Avg. Accuracy | Backward Transfer | Forgetting | Storage |
|---|---:|---:|---:|---:|
| **SDR Graph Memory (ours)** | **28.9 % ± 0.3** | −23.7 % | 23.4 % | 20,416 nodes |
| k-NN (store-all) | 30.9 % ± 0.2 | −12.3 % | 12.1 % | 100,000 samples |
| EWC prototypes | 16.1 % ± 0.1 | −9.3 % | 9.1 % | 4,000 prototypes |
| Naive prototypes | 16.1 % ± 0.1 | −9.3 % | 9.1 % | 4,000 prototypes |

4.9× compression on the larger benchmark; graph reaches 94 % of the k-NN
upper bound (vs. 89 % on CIFAR).

### Linux kernel revert detection (V1, 14,409 commits, 84 labeled reverts)

| Label scheme | Confusion fire rate | Tier-1 Δ vs RAG |
|---|---:|---:|
| Subject-prefix tag (`Revert:`) | **92.9 %** (78/84) | +0.052 |
| Commit author (noisy) | 41.7 % (35/84) | +0.069 |
| No labels (no confusion) | 0 % | +0.051 |

The confusion primitive, when given even a coarse domain signal (the
`Revert:` subject prefix), correctly flags 93 % of explicit reverts at
ingest time. **This is what gets productized.**

## Productization: Driftgraph

The drift-detection capability is shipped as
[`sdr-benchmark/experiments/v03/`](sdr-benchmark/experiments/v03/) —
**Driftgraph v0.4**, a bitemporal knowledge graph on Neo4j with two-tier
supersession (deterministic kernel-trailer adapter + LLM structured judge)
and HippoRAG 2 retrieval. Phase 0 gate report at
[`docs/VALIDATION_v04.md`](docs/VALIDATION_v04.md) (when present).

A consumer-facing Discord bot sits at
[`product/discord_demo/`](product/discord_demo/): 10 slash commands, 10
alert styles, watches a Discord server for chat-level contradictions and
warrant-validated decisions. Multi-project routing via Neo4j Enterprise
multi-database; loom integration via the `warrants_endpoint.py` HTTP
substrate. See [`product/MVP_PLAN.md`](product/MVP_PLAN.md) for the path
from research artifact to installable MVP.

## Repository layout

| Path | Purpose |
|---|---|
| `sdr-benchmark/` | Python implementation, experiment runners, and `experiments/v03/` Driftgraph |
| `sdr-docs/` | 18 numbered docs (concept → pitch), including `16-ROADMAP.md` (living) |
| `paper/` | LaTeX paper (`paper.tex` → `paper.pdf`) |
| `product/` | Driftgraph Discord demo + MVP plan + V0.3/V0.4 implementation plans |
| `docs/` | Validation reports, whitepaper, productization framing |
| `CLAUDE.md` | Guidance for Claude Code when working in this repo |
| `tools/` | `localenv` git filter and the tracked-identity check (see [`docs/LOCAL_ENV.md`](docs/LOCAL_ENV.md)) |
| `test_*.py` | Tests sit beside the code they cover, not in a `tests/` directory |

Start with [`sdr-docs/16-ROADMAP.md`](sdr-docs/16-ROADMAP.md) for the
current project state, or [`paper/paper.pdf`](paper/paper.pdf) for the
paper itself.

## Quick start

```bash
# 0. One-time per clone: register the localenv filter so machine-local paths
#    stay out of commits (see docs/LOCAL_ENV.md)
python3 tools/setup_local_env.py
$EDITOR local.env

# 1. Create a Python environment with the GPU torch wheel (cu128 for sm_120)
python -m venv sdr-benchmark/.venv
sdr-benchmark/.venv/Scripts/activate   # Windows
# source sdr-benchmark/.venv/bin/activate  # macOS/Linux
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r sdr-benchmark/requirements.txt

# 2. Smoke test (CIFAR-100 downloads automatically, ~170 MB)
cd sdr-benchmark
python run_benchmark.py --tasks 3 --samples 200

# 3. Full single-seed benchmark
python run_benchmark.py

# 4. Multi-seed CIFAR (5 seeds, ~17 h on RTX 5090)
python run_multi_seed.py --dataset cifar100 --n-seeds 5

# 5. Multi-seed Tiny-ImageNet (3 seeds, 40 tasks, ~50 h)
python run_multi_seed.py --dataset tinyimagenet --n-seeds 3

# 6. Ablation study (3 seeds × 7 configurations)
python run_ablation_multiseed.py --seeds 42 43 44

# 7. Kernel corpus experiments — needs a scraped corpus first
cd experiments/kernel
python kernel_corpus.py --subsystem drivers/net --since 2023-01-01 --until 2025-01-01
python phase1.py --corpus data/drivers_net_2023-01-01_2025-01-01.json --label-scheme tag

# 8. Driftgraph v0.4 — needs Neo4j 5.26 + Ollama (llama3.1:8b, nomic-embed-text)
cd experiments/v03
python smoke_neo4j.py
python eval_kernel_v1.py  # Phase 0 gate (92.9% per-pair correct-target)
```

Results land in `sdr-benchmark/results/`. Per-seed artifacts under
`results/cifar100_5seed/`, `results/tinyimagenet_3seed/`,
`results/ablation_3seed/`, `results/phase24_reeval/` are gitignored;
aggregated `multi_seed.json` files are the canonical record.

## Building the paper

```bash
cd paper
build.bat          # Windows, auto-detects MiKTeX
```

Update a single file (`paper/results.tex`) to swap in new numbers — the
paper body uses only named macros. Helper scripts at
`sdr-benchmark/aggregate_metrics.py` and `update_results_tex.py`
regenerate the CIFAR macros from a `multi_seed.json`.

## How it works (one page)

**Encoding pipeline.** Raw image → frozen ResNet-18 (512-d) → PCA whitening
(256-d) → fixed random projection (2048-d) → winner-take-all (80 active bits).
The resulting SDR has ≈3.9 % sparsity with a false-match probability of ~3×10⁻¹⁵
between unrelated inputs. Text experiments swap the encoder for
`sentence-transformers/all-MiniLM-L6-v2` and re-tune sparsity for the
denser embeddings.

**Three-action learning.** For each new (SDR, label) pair, the graph either:
  1. **Spawns** a new node (no close match exists),
  2. **Updates** the best-matching node via per-bit importance-weighted Hebbian
     learning (good match, low novelty), or
  3. **Refines** by gently updating the parent *and* spawning a child with the
     full input SDR (good match, high novelty — captures variations).

The ablation study finds that **refinement spawning is the only component
with measurable accuracy contribution at CIFAR scale** (−1.5 pts when
removed; everything else is within multi-seed noise). The anti-forgetting
mechanism is *structural* — spawning new nodes — not weight-based.

**Confusion detection.** If the best-matching node has a different label, its
local match threshold is raised so it becomes harder to match in the future,
and a fresh node is spawned for the correct class. No cross-class update ever
happens. **This primitive is what powers Driftgraph's revert detection.**

**Classification / retrieval.** Weighted k-NN over the graph, with graph
neighbours contributing dampened votes — topology acts as structural
regularisation. Retrieval on text corpora extends this with 1-hop walk
expansion and cosine rerank.

See [`sdr-docs/04-ARCHITECTURE-DEEP-DIVE.md`](sdr-docs/04-ARCHITECTURE-DEEP-DIVE.md)
for the full description.

## Citing

If you use this work, please cite:

```bibtex
@misc{suppe2026sdrgraph,
  title   = {Neurogenetic Sparse Graph Memory for Continual Learning},
  author  = {Suppe, Jonathan},
  year    = {2026},
  howpublished = {\url{https://github.com/jsuppe/sdr-graph-memory}},
  note    = {Preprint}
}
```

## License

MIT — see [LICENSE](LICENSE).
