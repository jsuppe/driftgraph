# Final Report — AutoResearch LoCoMo Multi-Hop Delta

## Starting vs Final

| | SCORE (delta_mh) | DELTA (overall) | COMPR |
|---|---|---|---|
| **Baseline (iter 0)** | 0.087227 | -0.003992 | 1.028 |
| **Final (iter 25)** | **0.274143** | **+0.141575** | 1.002 |
| **Gain** | **+0.187** (3.1x) | **+0.146** | — |

The graph now beats RAG on Category-2 multi-hop questions by +27.4 points, and overall DELTA went from barely below RAG (-0.4 pts) to solidly above (+14.2 pts).

## Top 3 changes that helped

1. **Prepend speaker-said framing to text (iter 17 + 23)**: Using `"{speaker} said: {text}"` instead of raw `text` for both the SDR encoder's features and the reranker's embeddings gave by far the largest single gain (+0.104 from speaker prefix alone, +0.015 more from "said" phrasing). LoCoMo questions frequently reference participants by name, so embeddings that attribute an utterance to a specific speaker match question embeddings dramatically better.
2. **Blend SDR match score with cosine for the final ranking (iter 6)**: Instead of cosine-only rerank of dia_ids from top-k SDR nodes, combine `0.3 * sdr_score_norm + 0.7 * cos_sim_norm` before sorting. +0.039 SCORE. The SDR prefilter provides topological priors that pure cosine discards.
3. **Cosine rerank of expanded dia_ids (iter 1)** + **1-hop neighbor expansion from top-1/3 nodes (iter 10)**: Over-fetch graph candidates to k*3 and rerank by dense cosine (+0.004), then also include 1-hop neighbors of the top third of candidate nodes scored at 0.5x the parent node (+0.014). The graph-walk step materially helps multi-hop because it surfaces topologically-related evidence turns.

## Top 3 changes that didn't help

1. **1-hop graph walk without rerank (iter 2)**: Adding neighbors *before* the cosine rerank dropped SCORE from 0.091 to 0.032. Too much noise entered the candidate set and the raw SDR scores couldn't discriminate.
2. **Increasing WHITEN_DIM from 256 to 384 (iter 15)**: SCORE collapsed to 0.059. The current PCA is over-fitting to high-variance directions; more components hurt.
3. **Prev-turn context concatenation (iter 19)**: Concatenating previous turn text into each episode as `"prev || current"` dropped SCORE from 0.250 to 0.126. The embedder has a fixed ~256-token context; doubling input dilutes the per-turn signal.

Additional null results: varying the blend weight off 0.3/0.7 (iters 7–9, 21), tightening neighbor expansion to top-1 (iter 12), edge-weight-modulated neighbors (iter 13), 2-hop walk (iter 16), split SDR/rerank texts (iter 22), pure cosine (iter 20).

## What's blocking further improvement

The graph's compression ratio is at 1.00 — every episode becomes its own node, so the `node_to_dias` mapping is 1:1 and the graph structurally acts like a sparse nearest-neighbor index. The gains are almost entirely from (a) the text-framing improvement to the underlying embeddings and (b) a light cosine rerank + 1-hop walk. The SDRGraphMemory's consolidation/confusion machinery is effectively dormant; to drive further improvement, either (i) force higher compression so each node aggregates multiple related turns (richer dia_id lists per node, more useful rerank candidates) — but this trade-off previously dropped SCORE — or (ii) use the graph's topology for an actual reasoning step beyond single-hop expansion, e.g. propagating question embedding softly across labeled edges.
