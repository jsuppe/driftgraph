# Driftgraph v0.4 — bitemporal knowledge graph for AI memory

End-to-end Episodic + Entity-Centric Property Graph on Neo4j, with
two-tier supersession detection (authoritative trailer + inferred
LLM judge).

**Validation status: Phase 0 gate passed.** Full report at
`docs/VALIDATION_v04.md`. Headline numbers on the kernel V1 corpus
(84 labeled revert pairs):

| Metric | v0.4 | Audit-listener baseline |
|---|---|---|
| Per-pair correct-target | **92.9%** | 67.9% |
| Per-unique-revert | **92.7%** | 94.5% |
| Trailer-tier edge precision | **100%** | n/a |
| LLM-tier edge precision | ~30% | n/a |

See `product/MVP_PLAN.md` for the path from this research artifact to
an installable MVP, and `product/V03_IMPLEMENTATION_PLAN.md` (Appendix
A) for the V1-day shipping notes.

## Stack

- **Storage** Neo4j 5.26 Community + Graph Data Science 2.13 plugin
  (local install at `v03_local/neo4j-community-5.26.0/`).
- **Embeddings** `nomic-embed-text` (768-d, cosine) via Ollama.
- **Extraction** `llama3.1:8b` via Ollama, with defensive coercion of
  the LLM's variable JSON output.
- **Episode-level supersession** two-tier:
  - *Domain adapter* (`KernelTrailerAdapter`) — parses
    `This reverts commit XXX` / `Reverts: XXX` from kernel commit
    messages, resolves by `source_id` SHA-prefix match.
    Authoritative, deterministic, 100% precision.
  - *Structured judge* (`StructuredJudge`) — two-call protocol per
    candidate pair: extract `{change_type, target_title,
    target_sha, target_function_or_file, summary}` for each side,
    then verify identity match. Strict pre-filter requires shared
    function/file or shared title-token before the LLM verify call
    runs.
- **Per-claim conflict** structural rule (same canonical predicate,
  different polarity/object → supersession) + Ollama fallback.
- **Retrieval** HippoRAG 2 — vector recall → LLM recognition rerank →
  Personalized PageRank (GDS) → final ranking.

## Modules

| File | Purpose |
| ---- | ------- |
| `schema.py`              | Cypher constraints + range/text/vector indexes (incl. `Episode.source_id`); `connect`/`drop_all`/`init_schema` helpers. |
| `embed.py`               | Ollama `nomic-embed-text` client with LRU cache. |
| `extract.py`             | Claim extraction (s, p, o, polarity, confidence). |
| `conflict.py`            | `StructuralPlusOllama` (per-claim), `EpisodeOllamaJudge` (legacy v0.3 yes/no judge). |
| `structured_judge.py`    | v0.4 H1: `StructuredJudge` extract-then-verify protocol with caching. |
| `kernel_adapter.py`      | v0.4 H2: kernel `Reverts:` trailer parser. |
| `sdr_gate.py`            | v0.4 H3 (negative result preserved): SDR-overlap gate port. |
| `ingest.py`              | Bitemporal ingest hot path with optional domain adapter + SDR/cosine gate + structured judge. |
| `retrieve.py`            | HippoRAG 2 retrieval pipeline. |
| `queries.py`             | Drift-query helpers. |
| `eval_kernel_v1.py`      | Eval driver (kernel V1 revert pairs) with two-pass ingestion + diagnostic logging. |
| `fp_review.py`           | Manual FP-review tool — surfaces (rev, FP candidate) pairs side-by-side for classification. |
| `smoke_neo4j.py`         | Verify Neo4j + GDS + vector index DDL. |
| `smoke_ingest.py`        | End-to-end ingest sanity check. |
| `smoke_retrieve.py`      | Read-only retrieval + drift-query smoke. |

## Quick start

Prereqs: Neo4j running on `bolt://localhost:7687` with creds
`neo4j` / `v1daypw_local` (set by `bin/neo4j-admin dbms set-initial-password`),
GDS plugin in `plugins/`, Ollama running with `nomic-embed-text`
(`ollama pull nomic-embed-text`) and `llama3.1:8b`
(`ollama pull llama3.1:8b`).

```bash
# 1. Sanity-check Neo4j + GDS + vector indexes
python -m experiments.v03.smoke_neo4j

# 2. End-to-end ingest smoke (small synthetic corpus)
python -m experiments.v03.smoke_ingest

# 3. Full kernel V1 eval (v0.4 production config)
python -m experiments.v03.eval_kernel_v1 \
  --structured-judge --no-wta --kernel-adapter \
  --gate-min-score 0.80 --gate-topk 10

# 4. Retrieval + drift queries against the populated graph
python -m experiments.v03.smoke_retrieve
```

Numbers reproduce within ±2pp due to LLM judge stochasticity even at
temperature 0.

## Schema (Cypher)

```
(:Episode {episode_id, text, text_emb, source, metadata, observed_at})
(:Claim {
    claim_id,
    subject_text, predicate_text, object_text,
    subject_emb, predicate_emb, object_emb,
    confidence, polarity,
    valid_from, valid_to, observed_at, invalidated_at,
    supersedes_count
})
(:Entity {entity_id, canonical, emb, created_at})
(:Predicate {predicate_id, canonical, emb, created_at})

(Episode)-[:OBSERVED]->(Claim)
(Claim)-[:ABOUT {role: 'subject'|'object'}]->(Entity)
(Claim)-[:HAS_PREDICATE]->(Predicate)
(Claim)-[:SUPERSEDES {contradiction_p, rationale, detected_at}]->(Claim)
(Episode)-[:SUPERSEDES_EP {contradiction_p, rationale, cosine_score,
                           detected_at}]->(Episode)
```

`SUPERSEDES_EP` exists alongside `SUPERSEDES` because triple extraction
can fail (e.g. revert messages where the LLM declines to extract
claims) — the episode-level edge preserves the supersession
relationship in the graph regardless.

Each `SUPERSEDES_EP` carries one of:
- `rationale` starting with `trailer_resolved:` — written by the
  domain adapter, deterministic, 100% precision.
- `rationale` from the structured judge — LLM-generated explanation
  of why the targets match. Lower precision; users review.

Filter on the rationale prefix to surface tier-1 vs tier-2 edges in
the UI.

## Bitemporality

Each Claim carries:
- `valid_from`, `valid_to` — *world time* (when the fact is/was true)
- `observed_at`, `invalidated_at` — *transaction time* (when WE saw it)

`SUPERSEDES` writes set both `invalidated_at` and `valid_to` to the new
episode's `observed_at`, leaving prior versions queryable for
historical drift analysis.
