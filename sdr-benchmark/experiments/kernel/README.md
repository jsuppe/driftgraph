# Phase 4 — Kernel corpus

Validation of the SDR graph memory on a corpus with genuine redundancy
and drift signals: Linux kernel commit history for a single subsystem.

## Why this corpus

CIFAR-100 worked because 500 images per class provide redundancy that
the graph can consolidate. LoCoMo and LongMemEval failed partly because
every conversational turn is semantically unique — no redundancy to
exploit. The kernel corpus is explicitly the opposite:

- Same subsystems discussed thousands of times across years.
- `Fixes:` and `Reverts:` trailers give *free, explicit* drift labels.
- Cross-references between commits form a pre-existing knowledge graph.

## Files

| File | Purpose |
|---|---|
| `kernel_corpus.py` | Scrape commits via `gh api`, parse trailers, cache to JSON |
| `phase1.py` | Ingest → Tier 1 (cross-ref recall) + Tier 2 (revert → confusion) |
| `data/` | Cached corpora (gitignored) |

## Tier 1 — cross-reference recall

For each commit with `Fixes: <SHA>` that resolves to another commit in
the corpus: query the memory with the fixing commit's text, measure
whether the referenced SHA is in top-*k*. Compare against flat cosine
RAG on identical embeddings.

Success criterion: graph Recall@10 ≥ RAG Recall@10.

## Tier 2 — revert detection

For each commit with `Reverts:` trailer resolving in-corpus: did
`SDRGraphMemory.learn()` return `confused=True` at ingest time? This
tests whether the confusion primitive aligns with an explicit,
ground-truth drift signal.

Success criterion: precision > 30% (confusion events are frequent, so
we don't expect pure precision — but significantly above random).

## Run

```bash
# 1. Scrape (~5 min for 2 years of drivers/net, ~11k commits)
python kernel_corpus.py --subsystem drivers/net \
    --since 2023-01-01 --until 2025-01-01

# 2. Evaluate (~10 min on CPU)
python phase1.py --corpus data/drivers_net_2023-01-01_2025-01-01.json
```

## What success looks like

| Observation | Conclusion |
|---|---|
| COMPR ≥ 2× | Architecture actually consolidates on real data |
| Tier-1 Δ > 0 | Graph topology adds retrieval value on top of cosine |
| Tier-2 precision > 50% | Confusion detection correlates with real drift |

If all three hold: we have evidence the architecture's niche is
redundant-drifting streams, and the LoCoMo/LongMemEval negative results
are explained by dataset properties, not architectural flaw.
