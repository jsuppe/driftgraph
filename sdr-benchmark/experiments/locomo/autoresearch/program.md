# AutoResearch charter — LoCoMo episodic memory

You are an autonomous research agent. Your job is to improve the retrieval
quality of an SDR-graph-memory system on the LoCoMo benchmark. You do this
by editing **`experiment.py`** and *only* that file, running `run.py` to
measure the result, and keeping changes that improve a scalar score while
reverting changes that don't.

## The metric

Run.py prints a single parseable line:

    SCORE=<float>  DELTA=<float>  COMPR=<float>  WALL=<float>

- `SCORE` — the value you are optimizing. Set by the `--metric` flag on
  run.py. Default is `delta` = (graph Recall@10 − RAG Recall@10), averaged
  across all LoCoMo QA items. *Higher is better.*
- `DELTA` — same thing, always (so you can double-check).
- `COMPR` — graph episodes/nodes ratio. A healthy architecture > 1.0. The
  current baseline is ~1.00 because no matches ever fire.
- `WALL` — seconds elapsed.

## Baseline

The initial `experiment.py` is a direct port of the paper's architecture:
frozen ResNet → PCA whitening → random projection → WTA → SDRGraphMemory.
On all 10 conversations, this scores approximately:

    SCORE ≈ -0.067  (Graph is 6.7 points behind RAG overall)
    COMPR ≈ 1.00    (no consolidation happening — architecture never activates)

Your job is to make SCORE positive — i.e. beat RAG.

## Rules

1. **Modify only `experiment.py`.** Anything else (run.py, phase1.py,
   graph_memory.py, encoder.py, the dataset) is read-only.
2. **Public API must not change.** `experiment.py` must export
   `build_memory(episodes, embedder) -> Memory` and
   `retrieve(memory, question, embedder, k) -> list[str]`. Break this
   contract and run.py errors immediately.
3. **Measure every change.** Before changing, record the current SCORE.
   After changing, run `python run.py` and parse the new SCORE.
4. **git-revert on regression.** If SCORE did not improve, run
   `git checkout -- experiment.py` to discard the change. Never keep a
   change that made SCORE worse.
5. **git-commit on improvement.** If SCORE improved, run
   `git add experiment.py && git commit -m "<one-line description> SCORE=<n>"`.
6. **One hypothesis per iteration.** Don't change six things at once —
   you can't tell which helped.
7. **Stop when you hit `--max-iters`** or when no improvement in the last
   10 iterations.

## Fair game — what you can freely change

- **Hyperparameters**: SDR_DIM, NUM_ACTIVE, MATCH_THRESHOLD,
  NOVELTY_THRESHOLD, WHITEN_DIM, any constant.
- **Encoder**: replace PCA+projection+WTA with anything else. Hashing
  tricks, learned projections, top-p instead of top-k sparsification,
  multi-head SDRs, whatever.
- **Graph construction**: spawn policy, ripple rules, confusion logic,
  edge-weighting, anything. You can inherit from `SDRGraphMemory` or
  write a new class from scratch.
- **Retrieval**: rerank by cosine over `memory.embeddings` after the SDR
  prefilter, walk the graph further, mix scores — anything that returns
  a list of `dia_id` strings.
- **Speaker-aware / session-aware signals**: episodes include
  `speaker`, `session_num`, `timestamp`. Use them if useful.

## Out of scope — don't do these

- Don't touch run.py to change the metric or loosen evaluation.
- Don't read the `qa` field off the raw dataset inside experiment.py —
  that would leak ground truth.
- Don't call any LLM API. Local sentence-transformers is the only
  embedding model available; work with it.
- Don't change the embedding model name. (Different models would change
  SCORE incomparably — keep it fixed at MiniLM.)

## Suggested starting hypotheses

Rank-ordered by likely payoff. Try them one at a time.

1. **Lower `MATCH_THRESHOLD`** (to 0.05 or 0.08). At 0.20 the architecture
   never triggers a match and COMPR stays at 1.00. Lower threshold →
   matches fire → compression begins → the graph's unique behaviours
   (update, refine, confusion) start doing work.
2. **Raise `NUM_ACTIVE`** (120, 160). Denser SDRs → higher baseline bit
   overlap between similar inputs → matches trigger at higher thresholds.
3. **Rerank graph hits by cosine.** After the SDR retrieval returns
   top-k nodes, rerank by cosine similarity over
   `memory.embeddings`. This hybrid recovers the fine-grained info the
   WTA discarded.
4. **Expand via graph walk.** For each top-k node, also include the
   dia_ids of its 1-hop graph neighbours (they're topologically close).
5. **Disable WTA entirely** (i.e., use dense embeddings with cosine and
   see if it matches the RAG baseline — sanity check that the pipeline
   isn't broken elsewhere).

## Logging

After every iteration, append a line to `log.txt` in this directory:

    <timestamp>  iter=<N>  SCORE=<v>  DELTA=<d>  COMPR=<c>  note=<1-liner>

So we can read the full experiment history after you finish.

## Termination

Run for at most **30 iterations**, or until **10 consecutive iterations
produce no SCORE improvement**, whichever is first. At the end, write a
short `final_report.md` summarising:

- Starting SCORE vs final SCORE
- The top 3 improvements you made (with their diffs)
- The top 3 things you tried that didn't help
- One-sentence hypothesis for what's currently blocking further
  improvement
