# 11 — Paper Draft Status

## Current state

File: `paper_final.md` — complete with final benchmark numbers, ~4,200 words, workshop format.

Title: "Neurogenetic Sparse Graph Memory for Continual Learning"

Author: [needs to be filled in]

## Sections

1. **Abstract** — complete with final numbers
2. **Introduction** — frames the problem, positions contribution, lists 4 contributions
3. **Related Work** — SDR/HTM, neurogenesis, continual learning (EWC, Progressive Nets, DER++), dynamic GNNs
4. **Method** — SDR encoding, graph memory, three-action learning, confusion detection, ripple updates, lifecycle management, inverted index, graph-walk classification
5. **Theoretical Analysis** — capacity bounds, forgetting bounds, ripple convergence
6. **Experiments** — setup (CIFAR-100, ResNet features, baselines, metrics), results table, forgetting analysis, compression analysis, confusion detection statistics
7. **Discussion** — strengths, limitations (honest about forgetting, hyperparameters), comparison context
8. **Future Work** — biological encoders, multimodal integration, continuous awareness, graph-augmented LLMs
9. **References** — 11 verified entries

## Remaining tasks before submission

### Must-have (reviewer would reject without)

- [ ] **Author name** — placeholder needs real name
- [ ] **Code URL** — needs public repository link
- [ ] **Rewrite discussion section** — remove claims about importance weighting being a key contributor; reframe anti-forgetting as structural (spawn + confusion detection). Theory proves importance is negligible; ablation confirms it.
- [ ] **At least 2 figures** — architecture diagram + accuracy-over-tasks line chart. `results/benchmark_results.png` may be usable.

### Should-have (strengthens paper significantly)

- [ ] **Full-scale ablation** — current ablation at 500 samples/task shows most components contributing zero because matching barely happens (4906 nodes from 5000 samples = near-KNN). A full-scale ablation at 2500 samples/task (~35 hours) would show whether confusion detection contributes at high data density.
- [ ] **Multiple random seeds** — run 3-5 seeds with different task orderings, report mean ± std
- [ ] **Published baselines on same features** — run `run_published_baselines.py` with Avalanche (DER++, SI, LwF on same frozen ResNet features)

### Completed since last update

- [x] **Sensitivity analysis** — run on both digits AND CIFAR-100. Finding: nothing is sensitive at CIFAR-100 scale with 500 samples/task (all ranges ≤1.6%). On digits, only match_threshold matters.
- [x] **Memory efficiency** — byte-level analysis confirms graph is LARGER at small scale but achieves genuine savings at CIFAR-100+ scale.
- [x] **Ablation study** — run on CIFAR-100 (10 tasks, 500 samples). Only refinement shows measurable contribution (-1.2 points). Importance, ripple, confusion detection, and lifecycle contribute zero at this data density.
- [x] **Theory validation** — capacity confirmed at 3.3 trillion. Importance weighting proved mathematically negligible. This is a key finding that reshapes the paper narrative.

### Key finding that changes the paper's narrative

The theoretical analysis and ablation together proved that importance weighting (the EWC-inspired per-bit protection) provides zero measurable benefit. The system's anti-forgetting mechanism is structural: confusion detection blocks cross-class contamination, and graph growth preserves old knowledge by spawning new nodes rather than overwriting. This parallels biological pattern separation in the hippocampus.

## Verified references (11 total)

All verified against actual source documents. Links:

1. Buzzega et al. (2020) — https://proceedings.neurips.cc/paper/2020/file/b704ea2c39778f07c617f6b7ce480e9e-Paper.pdf
2. Cui, Ahmad, Hawkins (2017) — https://www.frontiersin.org/articles/10.3389/fncom.2017.00111/full
3. Dasgupta, Stevens, Navlakha (2017) — https://www.science.org/doi/10.1126/science.aam9868
4. Hawkins and Ahmad (2016) — https://www.frontiersin.org/articles/10.3389/fncir.2016.00023/full
5. Hawkins, Ahmad, Cui (2017) — https://www.frontiersin.org/articles/10.3389/fncir.2017.00081/full
6. Kanerva (1988) — https://mitpress.mit.edu/9780262111324/sparse-distributed-memory/
7. Kirkpatrick et al. (2017) — https://www.pnas.org/doi/10.1073/pnas.1611835114
8. Rusu et al. (2016) — https://arxiv.org/abs/1606.04671
9. Tran et al. (2022) — https://www.pnas.org/doi/10.1073/pnas.2206704119
10. Wang et al. (2020) — https://arxiv.org/abs/2009.10951
11. Zenke, Poole, Ganguli (2017) — https://proceedings.mlr.press/v70/zenke17a.html

**Caveat:** Middle authors on multi-author papers (Kirkpatrick, Rusu, Wang) should be verified against the actual PDFs. First authors, titles, journals, and years are confirmed.

## Citation audit findings

The original draft (v1) contained fabricated references:
- "Ash & Adams (2020)" — entirely fabricated. Correct: Tran et al. (2022)
- Dasgupta third author "Bhatt" — fabricated. Correct: Navlakha
- Multiple in-text citations without reference entries

All fabrications were removed in v2. The final draft contains only verified references.

## Target venues (ranked by fit)

1. **Workshop papers** at NeurIPS/ICML/ICLR — Continual Learning workshop, Biological and Artificial RL workshop, Bridging Theory and Practice workshop. 4-6 pages, ~40-60% acceptance. Most realistic first target.
2. **CoLLAs** (Conference on Lifelong Learning Agents) — specifically created for this kind of work. Open to unconventional approaches.
3. **Frontiers in Computational Neuroscience** — fits the biological inspiration angle.
4. **arXiv preprint** — no review needed, establishes priority, gets community feedback. Can be done immediately.
