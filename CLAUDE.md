# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository layout

Three sibling directories with different roles:

- `sdr-benchmark/` — the runnable Python codebase (encoder, graph memory, baselines, experiment scripts). `.gitignore` excludes everything (this is a venv-ified directory — `Include/`, `Lib/`, `Scripts/`, `share/`, `pyvenv.cfg` are the venv; only the `.py` files and `README.md` are source). The `experiments/v03/` subdir is the Driftgraph research code (bitemporal claim graph, HippoRAG retrieval, kernel-revert eval); it runs against a Postgres + Apache AGE + pgvector substrate, not Neo4j — see `experiments/v03/docker/` and the `age_session.py` adapter.
- `sdr-docs/` — 16 numbered markdown docs capturing the full research record: concept, lit review, prototype phases, architecture, benchmark suite, results, bugs, hyperparameters, weaknesses, theory, paper draft, biological encoders, applications, brain-architecture vision, open questions, **and the living roadmap (`16-ROADMAP.md`)**. Read these to understand *why* the code looks the way it does — they document decisions that aren't visible from source alone.
- `product/discord_demo/` — the Driftgraph Discord bot and HTTP read API (warrants endpoint, `/why`, `/decide`, etc). Consumes `sdr-benchmark/experiments/v03/` as a library and the AGE substrate as a backing store. Multi-tenant via Postgres schema-per-project.

When answering questions about rationale, prior approaches, or why a parameter is set a certain way, consult `sdr-docs/` before guessing. The docs are authoritative over code comments.

## Running things

All commands run from `sdr-benchmark/`:

```bash
python run_benchmark.py                    # full 20-task Split-CIFAR-100
python run_benchmark.py --tasks 5 --samples 500   # smoke test (~2 min)
python run_ablation.py --tasks 10          # 7-config ablation
python run_sensitivity.py --quick          # digits sweep (fast)
python run_sensitivity.py --cifar --tasks 10      # CIFAR sweep (hours)
python sdr_index.py                        # inverted-index benchmark
python theory.py                           # capacity / forgetting bounds
python memory_analysis.py                  # byte-level footprint comparison
```

`--contrastive` on `run_benchmark.py` enables online encoder adaptation; it is **off by default** because it caused catastrophic drift at CIFAR-100 scale (see `sdr-docs/07-BUGS-AND-FIXES.md`). Do not re-enable it as the default.

Features are cached on first run to `data/train_features.npz` / `data/test_features.npz` (~2 min GPU extraction). Subsequent runs skip extraction entirely — delete the cache if you change the feature extractor.

Dependencies: `torch torchvision numpy networkx scikit-learn matplotlib tqdm` (see `requirements.txt`). No scipy — `theory.py` was deliberately rewritten to avoid it.

There is no test suite, no linter config, and no CI.

## Architecture — the big picture

A three-stage pipeline that most files touch:

```
raw image → FeatureExtractor (frozen ResNet-18) → 512d
         → ContrastiveSDREncoder (PCA whiten → random proj → WTA) → 2048-bit SDR, 80 active
         → SDRGraphMemory.learn() → spawn / update / refine / spawn_confused
```

Classification is the same pipeline minus `learn()`: encode, query the graph, vote.

### Central types and the contract between them

- `SDRInvertedIndex` (`sdr_index.py`) — bit-position → set of node IDs. Every node-SDR mutation (`_create_node`, `_update_sdr`, `_prune`, `_consolidate`, `reencode_all`) must keep the index in sync via `add` / `remove` / `update`. Forgetting to update the index silently corrupts nearest-neighbour results. The index is the only lookup path — there is no linear-scan fallback.
- `MemoryNode` (`graph_memory.py`) — carries `sdr`, `bit_importance`, `label`, `local_threshold`, `hit_count`, `parent_id`, `generation`, and **`raw_feature`**. `raw_feature` exists specifically so `reencode_all(encode_fn)` can rebuild node SDRs after the encoder drifts; removing it would re-introduce the contrastive-drift bug.
- `SDRGraphMemory.learn()` — the one entry point that grows/mutates the graph. It returns `{action, confused, matched_sdr, matched_label}`; `matched_sdr` feeds back into `ContrastiveSDREncoder.adapt()` when contrastive mode is on. After each task with contrastive on, `run_benchmark.py` calls `graph.reencode_all(encoder.encode)` to resynchronize — this coupling is load-bearing.
- Baselines in `baselines/__init__.py` (`KNNBaseline`, `EWCPrototypeBaseline`, `NaiveBaseline`) all receive the **same SDRs** as the graph so accuracy differences reflect only the CL mechanism, not the representation.

### Three-action learning (the heart of the system)

`learn()` picks one of: **spawn** (no match above threshold → new node), **update** (good match, low novelty → importance-modulated Hebbian shift), **refine** (good match, high novelty → gently update parent *and* spawn a child), **spawn_confused** (match but label mismatch → raise matched node's `local_threshold`, spawn a fresh node for the correct class). `_ripple` propagates dampened updates across same-class edges; cross-class edges block ripple. Pruning and consolidation fire every 500 timesteps.

### Load-bearing parameter constants

These live in `run_benchmark.py` and `run_ablation.py` as explicit kwargs, **not** as library defaults. Bugs have been caused by the two files drifting apart:

- `match_threshold=0.20` for CIFAR-100 (vs 0.35–0.55 for digits — ResNet features are more discriminative).
- `prune_after=50000` is a safety valve, not a tuning knob. Anything smaller than `total_samples × 0.5` destroys early-task nodes. There is also a hard floor of 5 nodes per class inside `_prune`.
- `importance_decay=0.9995` and `learning_rate=0.005` give per-bit protection a ~1400-step half-life. Theory and ablation both show this protection is effectively zero at scale — the anti-forgetting mechanism is **structural** (spawning + confusion-driven threshold hardening), not weight-based. Do not "improve" the importance mechanism without reading `sdr-docs/10-THEORETICAL-ANALYSIS.md`.

If you add a new experiment script, copy the full parameter block from `run_benchmark.py` rather than relying on `SDRGraphMemory.__init__` defaults.

## Conventions worth knowing

- The `encoder.py` module is intentionally lazy-imports `torch` inside methods so `graph_memory.py` / `sdr_index.py` can be used in torch-free environments.
- SDRs are `np.uint8` arrays of 0/1, not booleans. Match score is `|a & b| / sum(a)` (normalized by query activity, not Jaccard).
- `paper_draft.md`, `paper_draft_v2.md`, `paper_final.md` are writing artifacts, not code. `paper_final.md` is the current version; earlier drafts are kept for history.
- The `data/cifar-100-python*` files are the downloaded dataset; `results/*.npy` and `results/*.json` are experiment outputs. Don't commit or regenerate these casually — full runs take ~5 hours.
