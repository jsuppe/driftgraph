# LoCoMo Phase 1 — smoke test

Does the SDR Graph Memory architecture — originally built for image
classification — work as an episodic memory for LLM conversations? This
directory holds the minimal experiment that answers that question.

## What it does

1. **Downloads** LoCoMo (Maharana et al., ACL 2024) — 10 long multi-session
   conversations with QA annotations. `~5 MB`.
2. **Encodes** every conversation turn as a sentence-transformer embedding
   (default: `all-MiniLM-L6-v2`, 384-dim, local).
3. **Builds** one `SDRGraphMemory` per conversation using the same code
   evaluated on Split-CIFAR-100.
4. **Evaluates** on each QA pair: does the graph's top-*k* retrieval surface
   the dialog turns listed as `evidence` for that answer?
5. **Compares** against a flat cosine-similarity RAG baseline using the
   same embeddings, so the only variable is *"graph memory vs. flat
   retrieval"*.

## Metric

`Recall@k` = (|retrieved ∩ evidence|) / |evidence|, averaged across QA
items, broken down by LoCoMo's QA categories:

| Category | What it tests |
|---|---|
| `1` | Single-hop — answer in one turn |
| `2` | Multi-hop — answer requires combining turns |
| `3` | Temporal reasoning ("when did X happen?") |
| `4` | Open-domain — answer draws on external knowledge |
| `5` | Adversarial — the answer is "not in context" |

The graph is expected to match or beat RAG on categories 1–3 and to be
similar on 4–5. If it doesn't match RAG on 1 and 2, something is wrong
with the encoding or graph parameters.

## Run

```bash
# 1. Install the one extra dependency
pip install -r requirements.txt

# 2. Smoke test (first 2 conversations, ~30 s on CPU)
python phase1.py --convos 2

# 3. Full run (all 10 conversations, ~3 min on CPU)
python phase1.py

# 4. Try different retrieval depths
python phase1.py --k 5
python phase1.py --k 20
```

First run downloads the MiniLM model (~90 MB) and the LoCoMo dataset
(~5 MB).

## Output

Prints a per-conversation and overall `Recall@k` table comparing graph
retrieval to RAG, and writes a JSON dump of results to
`phase1_results_k<k>.json`.

## What "success" looks like

- **Graph recall ≈ RAG recall** on most categories → the port worked; the
  architecture is at least as good as flat retrieval. Move on to Phase 2.
- **Graph recall > RAG on any category** → interesting. Investigate why.
- **Graph recall ≪ RAG** on single-hop (category 1) → the encoding or the
  WTA sparsity is destroying semantic information. Debug before
  proceeding.
- **Graph compression > 2x with no recall loss** → the graph is genuinely
  consolidating without losing information.

## What this doesn't test yet

- **Confusion detection as a drift signal.** Needs a notion of "outcome"
  per turn, which LoCoMo doesn't have. Phase 2 on LongMemEval's
  `knowledge_update` category tests that properly.
- **Retrieval latency at scale.** LoCoMo conversations cap out around
  500 turns. Scale tests belong in a separate experiment.
- **End-to-end QA quality.** We only score retrieval — we don't actually
  ask an LLM to answer. That's deliberate for Phase 1: isolate the
  retrieval question from the generation question.

## Files

| File | Purpose |
|---|---|
| `phase1.py` | Main script |
| `requirements.txt` | `sentence-transformers` only (torch already in parent) |
| `README.md` | This file |
| `locomo10.json` | Downloaded on first run (gitignored) |
| `phase1_results_k*.json` | Output (gitignored) |
