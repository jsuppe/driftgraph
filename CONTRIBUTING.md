# Contributing to Driftgraph

Thanks for your interest. This is an early-stage research project that
just cleared its first validation gate (see `docs/VALIDATION_v04.md`).
Contributions are welcome with the constraints below.

## Ground rules

1. **Reproducibility is release-blocking.** Every claimed metric must
   appear verbatim in a committed JSON under `sdr-benchmark/experiments/v03/results/`,
   reproducible from a single command on a clean Neo4j install within
   ±2pp. Don't add a number to the README that you can't replay.
2. **Honest failure modes.** When a change makes things worse, the PR
   description says so. Negative results are committed alongside
   positive ones. See `experiments/v03/sdr_gate.py` for an example —
   it's a falsified hypothesis preserved in the tree.
3. **Don't break the existing eval.** Before any merge, run
   `python -m experiments.v03.eval_kernel_v1 --structured-judge --no-wta --kernel-adapter --gate-min-score 0.80 --gate-topk 10`
   and verify results stay within ±2pp of the published v0.4 numbers
   on kernel V1.

## Development setup

Prereqs:
- Python 3.13
- Java 21 (for Neo4j)
- Neo4j 5.26 Community + GDS 2.13.4 plugin
- Ollama with `nomic-embed-text` and `llama3.1:8b` pulled

```bash
git clone <this-repo>
cd grag/sdr-benchmark
python -m experiments.v03.smoke_neo4j   # confirm Neo4j + GDS
python -m experiments.v03.smoke_ingest  # confirm ingest pipeline
python -m experiments.v03.smoke_retrieve  # confirm retrieval
```

If `smoke_neo4j` fails, see `sdr-benchmark/experiments/v03/README.md`
for the install steps that produced this stack.

## Filing issues

Useful issue:
- A reproducible failure: command, expected output, actual output.
- A precision or recall regression: the eval JSON before/after.
- A real-world corpus where v0.3 underperforms: corpus characteristics,
  what the system gets wrong, what an "ok" output would look like.

Less useful:
- "It doesn't work" without a stack trace or a corpus.
- Feature requests without a target metric or use case.

## Pull requests

- Small. Each PR should change one thing, with the eval result before
  and after committed.
- The validation report (`docs/VALIDATION_v04.md`) is append-only.
  Don't silently revise published numbers; add a new run with its own
  date and config, document what changed.
- New domain adapters (Loom, GitHub PRs, ticket systems, etc.) are
  welcome. Follow the `KernelTrailerAdapter` shape: a class with
  `parse_revert_targets(text)` that returns SHA-prefix-or-id strings
  the Ingestor can resolve via `Episode.source_id`.
- If you change the LLM judge prompt, run the full kernel V1 eval
  before AND after, commit both result JSONs, and call out the change
  in the PR description.

## Code style

- No unused imports or commented-out code blocks.
- Type hints on public surfaces (function signatures, dataclass fields).
- Docstrings on classes and non-trivial methods. Explain *why*, not
  *what*.
- Keep the v0.3 layout: `experiments/v03/` is the active codebase;
  `experiments/hybrid/` is the V1-day audit-listener prototype kept
  for reference.

## Code of conduct

Be the kind of contributor you'd want to work with. No harassment, no
personal attacks, no bad-faith arguments.
