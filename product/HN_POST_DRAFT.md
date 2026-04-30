# HN post drafts

Three variations on the title/lead, ordered by aggressiveness. Pick whichever feels right (or remix). HN responds best to specific, measured claims with skin in the game — not marketing voice.

---

## Variation 1: research-led ("Show HN: …")

**Title:** Show HN: Engram — a sparse-distributed-representation memory layer that catches drift Mem0 misses

**Body:**

I've been working on a memory system for AI agents that's built around a different problem than RAG/Mem0/Letta solve. Those systems answer "what was said about X?" really well. They're terrible at "did the answer to X change, and when?" — when a new fact contradicts a stored one, the LLM extraction layer typically emits an UPDATE/DELETE and silently overwrites.

Engram is a sparse-binary graph memory designed independently — uses high-dimensional sparse codes in the Kanerva tradition, with our own graph-growth and pattern-separation primitives layered on top. It runs alongside your retrieval system and:

- catches contradictions at write time, with **no LLM call**
- forks rather than overwrites — both readings stay queryable, linked by `supersedes` edges
- annotates retrieval results with `superseded_by` / `history_length` / `withdrawn_at`
- skips redundant LLM calls on duplicate streams (cascade mode)

I tested it head-to-head against Mem0 on 28 reverted-and-merged kubernetes PR pairs from 2024:

- Mem0 (gpt-4o-mini): **0/28** UPDATE/DELETE events. Stored every revert as an independent ADD.
- Engram, with author as label: **21/28** drift events fired at ingest time.
- Engram, with no label channel: 0/28. **The label channel is load-bearing — I say that loudly because it'd be misleading not to.**

On 84 labelled Linux kernel revert pairs (drivers/net, 2 years), drift fire rate is **94%** with subject-tag labels.

There's also a cost story: Mem0 LoCoMo build is 1486 s/convo (gpt-4o-mini extraction); Engram is 1.1 s/convo. **~1350× faster** on the write path because there's no LLM call. On idempotent / repetitive ingestion (CI logs, retries, agent loops), cascade mode skips redundant LLM calls — 80% Mem0 cost reduction on synthetic verbatim streams; ~$1.5M/yr at 1M writes/day with 80% duplicate rate.

What I want feedback on:

1. Is "drift detection" or "cost reduction" the more compelling pitch? They're both true. I genuinely don't know which lands.
2. Does this fit a developer building one agent, or is this an enterprise compliance/audit thing?
3. The label-channel requirement — is it a deal-breaker, or a normal "well of course you need labels" caveat?
4. Brain-inspired naming (Engram, Hippograph, Dentate, Trace…) — does any of that resonate, or is it cringe?

Repo: [link]
Paper: [link to paper.pdf]
MCP server (drop into Claude Desktop): [link to mcp_server.py]

---

## Variation 2: cost-led

**Title:** I cut my Mem0 bill 80% by checking for drift before the LLM call

**Body:**

We were running Mem0 against a CI log stream and noticed every retry was triggering a fresh fact-extraction LLM call. The same payload, 100 times, $5k/month for what should have been 1 LLM call.

I built a sparse-binary graph memory that runs in front of Mem0 and decides "this is a duplicate, skip the LLM" or "this is novel/contradictory, run extraction." On the synthetic test (5 verbatim repeats), Mem0 calls go from 5 → 1. On a kernel-scale stream (10M writes/day, 10% dup rate), projected ~$1.83M/year saved.

The funny thing is, the structural-drift-detection it does on the side turned out to be more interesting than the cost reduction. On 28 kubernetes PR revert pairs, Mem0 detects drift 0/28 of the time (every revert stored as a new independent fact). My system detects 21/28 with author-as-label.

Posting because I want to know which framing matters more to people who'd actually deploy this — the drift-detection use case (audit / compliance / "why did the agent change its mind?") or the cost-reduction one. Both are real. I'm not sure which to lead with.

Code: [link]
Cost calculator: [link to cascade_cost_calc.py]

---

## Variation 3: brain-inspired-curio

**Title:** Show HN: Engram — sparse-binary memory with explicit drift detection, complementary to Mem0/RAG

**Body:**

Most LLM memory systems (Mem0, Letta, Zep, basic RAG) are essentially semantic stores — dense embeddings, retrieve by similarity, generalize across episodes. Great for "what do we know about X?"

I wanted a different primitive: pattern separation. Two new pieces of information that are content-similar but contradictory should fork into separate, time-stamped readings rather than collapse via overwrite. That's an episodic-memory property. Hippocampal-lesion patients lose exactly this — they confuse "did I take my pills today" with "yesterday."

I designed a sparse-binary graph memory around that idea. Independent design — the SDR encoding (2048-bit, ~10% active) is general sparse-coding math (Kanerva 1988); other systems like HTM (Numenta) use SDRs in a different setting. The architecture, dynamics (spawn / refine / spawn\_confused), supersession edges, and Option A reconsolidation primitive are all our own.

Empirically:
- 94% drift fire rate on labeled Linux kernel revert pairs (V1 corpus, subject-tag labels)
- 21/28 on kubernetes 2024 PR reverts (author-as-label) — vs Mem0's 0/28
- 1350× faster ingest than Mem0 (no LLM on write path)
- Plays as a sidecar, not a replacement

Limitations I'm honest about: needs a label channel (no labels = 0% drift detection), doesn't beat Mem0 on retrieval recall (LoCoMo: Mem0 0.64, mine 0.31), only useful as a complement.

What I'd love HN to push back on:
- Naming. "Engram"? "Driftgraph"? "Hippograph"? "Trace"? Brain-anchored or descriptive?
- Is this a personal-tool thing, or an enterprise compliance thing?
- What pilot use case would you reach for first — agent memory audit, PR-vs-spec drift watchdog, or LLM cost reduction?

Repo: [link]
Paper: [link]

---

## Things to include or link from any version

- The repo (Apache 2.0)
- The paper (one PDF, 16 pages)
- The MCP server quick-start (one config block)
- The cascade cost calculator output (table form)
- The k8s revert pair eval code (so people can rerun it)

## What NOT to put in the post

- Pricing tiers (turn-off for HN — nobody on HN is buying enterprise on a Tuesday)
- Slides / decks
- "Revolutionary" / "AI-powered" / any superlatives
- Roadmap promises beyond "next 30 days"

## Posting cadence

- Tuesday or Wednesday morning (8–10 AM PT) is the sweet spot
- Engage in comments for the first 4 hours, then let it ride
- If a comment is wrong, correct it once, stay polite
- Save any "this is dumb because [reason]" comments — those are the most valuable feedback
