# 17 — Truth-Verification: Project Proposal (shelved)

**Status:** Shelved as a separate initiative (2026-05-27). Captured here
so the framing isn't lost; revisit when the current Driftgraph product
track has more validation behind it or when an external prompt
re-prioritizes this direction.

**Relation to the rest of the work.** Same substrate (Postgres + Apache
AGE + pgvector), same `Episode → Claim → Entity` data model, same
provenance edges. The pivot is in *query semantics*: instead of "what
changed about X?" (drift detection), the new primitive is
"is this statement true? where's the evidence?" (truth verification).
Both lenses can coexist on the same graph.

## 1. Hypothesis to validate

> Given a topic-scoped corpus of authoritative facts plus a live stream
> of discussion about that topic, we can grade each new post with a
> **(relevance, factuality)** pair such that human reviewers agree with
> our scores ≥ 80 % of the time.

If true, this primitive has obvious value: comment moderation, debate
annotation, classroom feedback, product-claim verification, etc. If we
can't beat ~60 % agreement on a curated test set, the idea isn't ready.

## 2. Minimum viable scenario

Pick a single topic with:

- a verifiable ground-truth corpus (≥ 3 reputable, citable sources)
- an active live discussion stream (Discord channel, subreddit, comment
  thread)
- claims that are mostly *checkable*, not stance / taste

### Candidate topics

| candidate | ground-truth source | live stream | factual feel |
|---|---|---|---|
| Climate science | IPCC AR6 + NOAA datasets | r/climate or chosen Discord | strong |
| A specific game's mechanics (e.g. Path of Exile 2 patch notes) | official patch notes + wiki | game's Discord | very strong — easy ground truth |
| Voting record of one US senator | congress.gov vote ledger + bill text | C-SPAN comments / political subreddit | moderate; politically charged |

Game-mechanics is the lowest-risk first pick: ground truth is
unambiguous and test-set hand-grading is clean.

## 3. Technical scope (reuses current substrate)

Same Postgres + AGE + pgvector substrate, same
`Episode → Claim → Entity` schema. New pieces:

- **Episode `kind` taxonomy extended**: `ground_truth` (authoritative
  ingest) vs `claim` (live-stream post). The `kind` field already
  exists; just two new values.
- **Ingestion path A — authoritative corpus**: scrape / API / manual
  upload, `kind="ground_truth"`, plus `authority_tier` metadata
  (e.g. `primary`, `secondary`, `derivative`).
- **Ingestion path B — live stream**: chat connector (Discord webhook
  or similar), `kind="claim"`.
- **`verify(post)` primitive** — the core new query:
  1. Embed post + extract its claims (existing extractor).
  2. **Relevance score** = max cosine similarity between post-claim
     subjects and any `ground_truth` claim in the project, gated by
     min-overlap on subject entity.
  3. If `relevance < τ_rel` → emit `{relevant: false, factual: null}`
     and stop.
  4. **Factuality score** = LLM-judge call: "given these K ground-truth
     claims about subject X, does this post's claim about X agree,
     disagree, or extend?" Returns
     `{verdict, confidence, supporting_evidence_ids,
       contradicting_evidence_ids}`.
  5. Return `{relevance, factual_score, evidence_chain[]}`.
- **Output / UX**: Discord embed showing relevance bar, factuality
  verdict, and 1–3 citation links into the corpus.

## 4. Validation method

- **Hand-graded test set** of 100 posts on the chosen topic
  (~2 hours of labeling): 30 clearly true, 30 clearly false,
  20 partial / mixed, 20 unrelated noise. Each labeled by a single
  human with a 30-second rationale.
- **Run the pipeline** against the 100 posts.
- **Metrics**:
  - Relevance: precision / recall of the unrelated-noise filter
    (target: F1 ≥ 0.9 on the 20 noise posts).
  - Factuality: agreement with human label on the 60 true/false posts
    (target: ≥ 80 %).
  - Calibration: are 0.9-confidence verdicts correct ≥ 90 % of the
    time?
- **Stop conditions**: if metrics aren't met after one tuning
  iteration, treat as falsified — pivot back to drift or re-shelve.

## 5. Milestones (≈ 2–3 weeks)

| Week | Deliverable |
|---|---|
| **W1.1** | Pick topic + corpus. Build ground-truth ingest connector. Ingest, eyeball graph in `inspect_graph` |
| **W1.2** | Build hand-graded test set (100 posts, ~2 h) |
| **W2.1** | Implement `verify(post)` primitive. Run on test set. First-cut metrics |
| **W2.2** | Tune relevance τ + judge prompt. Re-run. Final metrics |
| **W3** (optional) | If metrics clear bar: Discord overlay UX + demo run |

## 6. Out of scope (deferred)

- Multi-topic / global knowledge graph
- Adversarial robustness (Sybil-resistant authority weighting)
- Real-time scale (> 10 posts/sec)
- Author-reputation scoring
- Disputed-claims resolution between conflicting ground-truth sources
- Anything user-generated counting as "ground truth"

## 7. Open questions / risks

- **Authority tiering on contested topics**: even with a Tier-1
  source, the *interpretation* of that source is contested. We
  sidestep by picking an uncontested first topic (game patches).
- **Verifiable-proposition detection**: posts mix fact + opinion +
  sarcasm. The extractor needs to flag "this proposition isn't
  checkable" as a third bucket alongside true / false. Without that
  bucket we'll grade opinions as false-negative.
- **Eval pollution**: if the implementer hand-grades the test set
  knowing the system's weaknesses, the metric inflates. Mitigation:
  the user (or another reviewer) grades the test set blind, before
  any pipeline outputs are visible.

## 8. Differentiation from existing players

| competitor | what they do | what we add |
|---|---|---|
| Wikidata / Wikipedia citations | crowd-curated, no live grading | live per-post scoring + bitemporal supersession |
| Snopes / Politifact | journalist-graded, slow, scoped | per-topic, automated, fast |
| Fact-checking LLMs | no provenance chain | evidence-walk back to authoritative episodes |
| Academic citation graphs | static, no chat-stream layer | live-stream grading |

Our angle: **bitemporal + provenance-walked + live-stream-native**.
None of the above have all three.

## 9. Relation to Driftgraph

This is **not** a replacement for the current Driftgraph drift
product — it's a sibling lens on the same graph. Concretely:

| dimension | drift mode (shipped) | truth mode (this proposal) |
|---|---|---|
| winner ordering | most recent SUPERSEDES wins | most authoritative wins |
| primary signal | contradiction across time | corroboration across sources |
| ingest sources | chat, repos, commits | curated knowledge bases (Wikidata, court records, peer-reviewed, gov data) |
| query | "what changed about X?" | "is X true? where's the evidence?" |
| scoring | recency × confidence | source-authority × corroboration count |

If/when both ship side by side, a single ingested Episode could
participate in both lenses: it's a *new claim* (drift candidate) AND
a *new piece of evidence* (truth candidate). The graph carries both
roles without schema change.
