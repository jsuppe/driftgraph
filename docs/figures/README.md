# Whitepaper figures

PNG renderings of the mermaid diagrams in `docs/WHITEPAPER.md`. The
markdown source keeps the inline `mermaid` code blocks; this directory
exists so environments that don't render mermaid (LaTeX, some PDF
generators, plain Markdown viewers) have a portable image to embed.

To regenerate after the whitepaper changes:

```bash
cd docs
bash figures/_render.sh
```

Requires `mermaid-cli` installed globally (`npm install -g
@mermaid-js/mermaid-cli`).

## Index

| § | Figure | File |
| --- | --- | --- |
| 2 | System overview | `sec2-what-driftgraph-is-01.png` |
| 3.1 | Mem0 sidecar pattern | `sec3-...-31-sidecar-...-01.png` |
| 3.2 | Standalone pattern | `sec3-...-32-standalone-memory-layer-01.png` |
| 3.3 | Replay / backfill | `sec3-...-33-replay-backfill-01.png` |
| 3.4 | Pre-retrieval RAG filter | `sec3-...-34-pre-retrieval-filter-for-rag-01.png` |
| 3.5 | Domain-specific drift surface | `sec3-...-35-domain-specific-drift-surface-01.png` |
| 5.1 | AI agent memory architecture | `sec5-...-51-ai-agent-memory-...-01.png` |
| 5.2 | Code intelligence integration | `sec5-...-52-code-intelligence-...-01.png` |
| 5.3 | Knowledge management integration | `sec5-...-53-knowledge-management-...-01.png` |
| 5.4 | RAG pipeline integration | `sec5-...-54-rag-pipelines-...-01.png` |
| 5.5 | Software supply chain integration | `sec5-...-55-software-supply-chain-...-01.png` |
| 6.1 | Data model — node + edge types | `sec6-...-61-data-model-01.png` |
| 6.1 | Bitemporal axes | `sec6-...-61-data-model-02.png` |
| 6.2 | Ingest pipeline flow | `sec6-...-62-ingest-pipeline-01.png` |
| 6.3 | Two-tier supersession decision tree | `sec6-...-63-two-tier-supersession-...-01.png` |
| 6.4 | HippoRAG 2 retrieval pipeline | `sec6-...-64-hipporag-2-retrieval-...-01.png` |
