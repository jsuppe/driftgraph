# 07 — Bugs and Fixes

## Bug 1: Contrastive encoder drift (CRITICAL)

**Severity:** System-breaking. Caused total failure of continual learning.

**Symptom:** With contrastive encoder ON (the original default), Task 0 accuracy collapsed from 76% to 10-17% by task 3. The graph appeared to learn each new task but completely forgot all previous tasks. KNN baseline was unaffected.

**Root cause:** The contrastive encoder adapted its projection matrix after each training sample based on graph feedback (Hebbian/anti-Hebbian). After processing 2500 samples, the encoder had changed significantly. But the graph nodes still stored SDRs encoded with the original encoder. When test queries were encoded with the updated encoder, the resulting SDRs had little overlap with the stored nodes — they were speaking different languages.

**Why it wasn't caught earlier:** The digits dataset (phases 1-4) has only 10 classes and ~1200 training samples. The encoder didn't change enough to cause problems. At CIFAR-100 scale (100 classes, 50,000 samples), the cumulative drift was catastrophic.

**Fix (three parts):**
1. Contrastive encoder OFF by default. Use `--contrastive` flag to opt in.
2. Raw feature storage: each graph node stores the original dense feature vector it was created from.
3. `reencode_all()` method: after contrastive updates, all graph nodes are re-encoded through the updated encoder. Their SDRs and inverted index entries are refreshed.

**Code changes:**
- `graph_memory.py`: Added `raw_feature` field to MemoryNode, `reencode_all(encode_fn)` method, passed `raw_feature` through all spawn paths
- `run_benchmark.py`: Changed default to `contrastive=False`, added re-encoding step after each task when contrastive is ON

## Bug 2: Aggressive pruning (CRITICAL)

**Severity:** System-breaking. Destroyed old-task knowledge.

**Symptom:** Node count stabilized at ~1000 despite training on 50,000 samples. Task 0 accuracy dropped to 1% by task 3.

**Root cause:** `prune_after` default was 1000 in `graph_memory.py`. With 2500 samples per task, nodes from task 1 became eligible for pruning halfway through task 2 — before they'd had a chance to be matched by similar patterns. Since each node was only hit by data from its own class (which was no longer being presented), most nodes had hit_count=0 and were pruned.

**Fix:** Raised `prune_after` from 1000 to 50000 in `graph_memory.py`. Added per-class floor of 5 nodes (never prune a class below 5 representatives). The benchmark runner also explicitly sets `prune_after=50000`.

**Lesson:** `prune_after` should be set to at least `total_samples × 0.5`. At CIFAR-100 scale, 50000 means "effectively never prune during the benchmark." This parameter isn't really a hyperparameter — it's a safety valve that just needs to be big enough.

## Bug 3: torch.no_grad() lost during refactoring

**Severity:** Performance (memory, not correctness).

**Symptom:** Feature extraction used excessive GPU memory.

**Root cause:** When making torch imports lazy (for environments without GPU), the `@torch.no_grad()` decorator on the feature extraction method was removed and not replaced.

**Fix:** Added `with torch.no_grad():` context manager inside the extraction loop.

## Bug 4: Fabricated citations in paper draft

**Severity:** Integrity.

**Details:**
- "Ash & Adams (2020)" was entirely fabricated. No such paper exists. The correct reference is Tran et al. (2022), PNAS.
- Dasgupta et al. (2017) third author listed as "Bhatt" — fabricated. Correct: Saket Navlakha.
- "Boschini et al., 2022" cited in text but had no reference entry.
- "Yoon et al., 2017" cited in text but had no reference entry.
- "(CIKM, 2022)" cited without proper author attribution.

**Fix:** All unverified references removed from paper. Final draft contains only 11 references, each verified against the actual source document. Links provided for every reference.

**Lesson:** Every citation must be verified against the actual paper before inclusion. LLMs fabricate citations readily and confidently.

## Bug 5: Ablation script using wrong parameters

**Severity:** High. Produced entirely invalid results.

**Symptom:** First ablation run showed all configs at ~18% accuracy with ~1189 nodes. Only "No lifecycle" (config G) at 38% showed any difference. Every component appeared to contribute nothing.

**Root cause:** `run_ablation.py` had three wrong settings independent of the benchmark runner: `match_threshold=0.35` (should be 0.20 for CIFAR-100), `prune_after=1000` (the old broken value; should be 50000), and `contrastive=True` for the full system config (should be False since contrastive causes drift).

**Why it wasn't caught:** The ablation script initializes its own SDRGraphMemory with hardcoded parameters, separate from `run_benchmark.py`'s initialization. The bug fix that changed prune_after in `graph_memory.py`'s defaults didn't propagate to the ablation script's explicit kwargs.

**Fix:** Updated all three parameters in `run_ablation.py`. Re-run produced valid results: full system at 37.0%, with component removal showing meaningful (though small) differences.

## Bug 6: theory.py scipy dependency

**Severity:** Medium. Caused all capacity calculations to show "N/A".

**Root cause:** `sdr_capacity()` imported `scipy.stats.binom` which isn't installed. The `try/except` in the printing code caught the ImportError and showed N/A.

**Fix:** Replaced scipy with pure-math implementation using `math.lgamma` for log-binomial coefficients. No external dependencies needed.
