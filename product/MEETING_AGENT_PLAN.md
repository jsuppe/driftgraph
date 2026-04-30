# Meeting-listener Agent — Plan

**Goal**: a real-time conversation agent that listens to Microsoft
Teams meetings, detects contradictions against prior recorded
discussion (current meeting + Teams chats + Confluence pages +
GitHub commits + Jira tickets + past meetings), walks the
Driftgraph for context, and raises the contradiction with provenance
inside the meeting — all within 3 seconds of the contradicting
utterance ending.

**Scope**: prototype on a single team's meetings. Single-tenant,
single-org. Designed to validate the architecture before any
broader rollout.

**Builds on**: v0.4 Driftgraph (Phase 0 cleared, see
`docs/VALIDATION_v04.md`), MVP plan (`product/MVP_PLAN.md`), V0.4
research plan (`product/V04_PLAN.md`).

**Total effort estimate**: ~19 focused engineer-days, ~25 with the
standard 30% buffer. About one calendar month.

---

## 1. Use case in concrete terms

A standup, design review, or planning meeting is happening on Zoom
or Google Meet. The meeting-listener bot is a participant — it has
permission to record audio and the team has consented to live
contradiction detection.

The team is discussing a deployment plan. Alice says: *"We agreed
last sprint we'd ship this behind a feature flag, with rollout
gated on the latency p99 staying under 250 milliseconds."*

The bot has 11 weeks of prior recorded conversation in the graph.
It recognizes that the same entity (the rollout-gating decision)
has a prior live claim from Bob's last week's incident retrospective:
*"Latency gate for this rollout was raised from 250 to 400 ms after
the network upgrade, p99 baselines moved."*

Within 3 seconds of Alice's utterance ending, the bot posts in the
meeting's Teams channel (or projects on a sidebar overlay):

> ⚠️ **Possible contradiction detected (87% confidence)**
>
> **Now (Alice, 14:32):** *"…p99 latency staying under 250 milliseconds."*
>
> **Prior reading:** rollout gate set to p99 < **400 ms**
>
> **Source of prior reading:**
> - Speaker: Bob
> - Where: *Incident Retrospective – 2026-03-12, 14:22*
> - [▶ play meeting clip 14:22–14:31]
> - [📎 view full transcript]
> - [📊 view supersession lineage in graph]
>
> **Earlier readings of this gate:**
> - p99 < 250ms — set in *Sprint 14 planning, 2025-11-08* (Carol)
> - p99 < 400ms — revised in *Incident Retrospective, 2026-03-12* (Bob)
>
> [✓ acknowledge · ✗ dismiss · 💬 ask Opus]

The team chooses to acknowledge or dismiss. Clicking **ask Opus**
opens a Teams thread where Claude Opus 4.7 has already been handed
the full alert payload + the linked transcripts + the supersession
lineage; it can answer follow-ups in plain English ("walk me through
how this gate moved over time," "which other decisions reference
this number," "what should we resolve before next sprint?"). Each
question is another Opus call against the same context.

The alert and its disposition are recorded as new Episodes
themselves, feeding the audit trail.

**Hard requirement**: every alert MUST include the source
documentation — speaker, meeting/source name, timestamp, and at
least one deep link back to the supporting record. Alerts without
provenance get ignored within a week. The architecture already
captures this on every Episode (`source`, `source_id`, `metadata`)
so it's a UX-side requirement, not a data-model gap.

## 2. What we're not building

- **Auto-corrective agent.** The bot raises contradictions; it does
  not propose resolutions. Humans decide.
- **Tone interpretation, sentiment, or intent.** Strictly factual
  contradiction. "I disagree" is not a fact assertion; "X is set to
  Y" is.
- **Multi-tenant / multi-org.** One pilot team. SaaS productization
  is a later phase.
- **Custom ASR models.** Off-the-shelf (Whisper, Deepgram, or
  similar) is fine for the pilot.
- **Audio interruption.** The bot does not speak in the meeting; it
  posts to a parallel channel. (Audio output is a UX risk addressed
  later if needed.)
- **Detection of contradictions WITHIN a single utterance.** The
  smallest unit is one full utterance against the graph.

## 2.5. Source mix and per-source domain adapters

The agent ingests five sources, each of which becomes one or more
`Episode` types in the graph with appropriate `source`,
`source_id`, and `metadata`. Three of the five expose explicit
predecessor citations that map directly onto the v0.4 trailer-tier
adapter pattern (100% precision per `docs/VALIDATION_v04.md` on the
kernel V1 corpus):

| Source | Episode shape | Tier-1 (trailer) signal | Adapter |
|---|---|---|---|
| Teams meeting transcripts | one Episode per utterance; `source_id="teams_meet:<meeting_id>:utt:<n>"` | "as Alice said in Tuesday's standup" with @mention; quoted-text references | `TeamsMeetingAdapter` (text-mention parser; ~80 lines) |
| Teams chats | one Episode per message; `source_id="teams_chat:<channel>:<ts>"` | reply context (`replyToId`); message reactions for soft signals | `TeamsChatAdapter` (~50 lines) |
| Confluence pages | one Episode per page revision; `source_id="confluence:<page_id>:rev:<n>"` | revision parent; explicit `Supersedes: <page-id>` macros | `ConfluenceAdapter` (~80 lines) |
| GitHub commits | one Episode per commit; `source_id="github:<repo>:<sha>"` | `This reverts commit <SHA>`, `Closes #N`, `Fixes #N` | already shipped — `KernelTrailerAdapter` generalizes (or rename to `GitTrailerAdapter`); ~80 lines |
| Jira tickets | one Episode per comment / status change; `source_id="jira:<KEY>:<comment_id>"` | `Duplicate of`, `Blocks`, `Parent:`, `Supersedes:` | `JiraAdapter` (~80 lines) |

The kernel V1 numbers — 92.9% per-pair detection, 100% trailer-tier
precision — apply directly to the GitHub commits source. The other
four adapters are new builds in the same architectural shape.

Cross-source contradiction detection (§4.4 of the whitepaper)
benefits when claims about the same entity flow in from multiple
sources. Example: an SLA value cited in a Confluence runbook,
revised in a GitHub commit, then re-cited (incorrectly) in a Teams
meeting becomes a graph query that joins on the entity and
surfaces the chain.

## 3. Architecture

```mermaid
graph TB
    MTG[Live meeting audio<br/>Zoom / Meet / Teams] --> ASR[ASR + speaker<br/>diarization]
    ASR -->|partial transcripts<br/>every ~500ms| BUF[Utterance buffer<br/>+ silence detection]
    BUF -->|complete utterance| INGEST[Driftgraph ingest<br/>hot path]
    INGEST -->|episode written| GRAPH[(Driftgraph<br/>Neo4j 5 + GDS)]
    INGEST --> JUDGE{Hot-path<br/>judge}
    JUDGE -->|tier-1: domain trailer<br/>resolves| TIER1[100% precision<br/>edge — fire alert]
    JUDGE -->|tier-2: cosine gate<br/>+ Claude Haiku verify| HAIKU[Claude Haiku 4.5<br/>~700ms p50]
    HAIKU -->|positive verdict<br/>≥ 70% conf| ALERT
    HAIKU -->|borderline 0.4–0.7| ASYNC[Async slow lane:<br/>qwen-coder:32b<br/>delayed digest]
    TIER1 --> CONTEXT[Context builder<br/>walk lineage<br/>+ speaker history]
    HAIKU -.positive.-> CONTEXT
    CONTEXT --> ALERT[Alert composer]
    ALERT --> UX[Meeting UX<br/>Teams channel<br/>or sidebar overlay]
    ASYNC --> DIGEST[End-of-meeting<br/>digest]
    BUF --> PREFETCH[Speculative<br/>pre-fetch loop]
    PREFETCH --> GRAPH
```

Two latency lanes:

- **Hot lane**: vector recall → Claude Haiku judge → graph walk →
  alert. Budget: 3 seconds. Tier-1 trailer hits short-circuit
  even faster (<500ms typical).
- **Slow lane**: borderline tier-2 verdicts that Haiku can't
  confidently call go to a local 32B model in the background;
  results surface in an end-of-meeting digest, not real-time.

## 4. Latency budget — detailed

For an utterance of typical length (~5 seconds spoken), measured
from end-of-utterance silence detection to alert visible in UX:

| Stage | Budget | What it does |
|---|---|---|
| Embed utterance via `nomic-embed-text` | ~80ms | 768-d vector for cosine recall |
| Vector recall on `Episode.text_emb`, top-10 | ~30ms | Neo4j vector index lookup |
| Domain adapter parse (Jira IDs, "as Alice said earlier", thread refs) | ~10ms | trivial regex |
| Tier-1 trailer lookup via `source_id` prefix | ~20ms | indexed SQL-like lookup |
| Strict pre-filter on tier-2 candidates (token overlap on subject/predicate) | ~50ms | Python set ops |
| **Claude Haiku judge call** (extract + verify; prompt-cached) | **~700ms p50, ~1100ms p95** | dominant cost |
| Walk lineage + speaker history if positive | ~80ms | parameterized Cypher |
| Compose alert message with rationale | ~80ms | templated |
| Post to Teams / sidebar UX | ~150ms | webhook |
| **Total p50** | **~1200ms** | |
| **Total p95** | **~1600ms** | |

Comfortably inside 3000ms. Speculative pre-fetch (§5.4) shaves
another 200–400ms by warming the recall against the current topic
while the speaker is still talking.

Failure budget: if Haiku times out (>2.5s) or returns ambiguous
output, the request is dropped from the hot lane and routed to the
slow lane. The agent stays silent rather than emitting bad alerts.

## 5. Components

### 5.1 Audio + ASR (upstream, not building from scratch)

We don't build the audio pipeline. We integrate with whichever
provider gives us:

- Real-time partial transcripts (~500ms cadence)
- Speaker diarization (which speaker, with stable IDs across
  utterances within a meeting)
- Confidence scores per utterance

Candidate providers (decide in Phase A):

- **Whisper.cpp + pyannote** — local, free, ~1–2s ASR latency, no
  privacy issue, decent accuracy
- **Deepgram** — 200–400ms ASR latency, paid, strong diarization,
  API
- **AssemblyAI** — similar to Deepgram, sometimes better on
  technical terms
- **Vendor-native** (Zoom Marketplace transcript API, Google Meet)
  — fastest integration, vendor lock-in

The pilot can use whatever's cheapest to integrate; the rest of the
architecture doesn't depend on the ASR choice.

### 5.2 Real-time ingestion pipeline

Extends `experiments/v03/ingest.py` with:

- **Per-utterance ingestion** with `source="meeting:<meeting_id>"`,
  `source_id="meeting:<meeting_id>:utt:<n>"`, metadata containing
  speaker ID, meeting topic (set at meeting start), timestamp.
- **Speaker entity tracking**: each speaker (canonicalized by
  `source="speaker"`, `source_id="<speaker_id>"`) becomes an
  Entity. Claims about what a speaker stated are connected via a
  new predicate `stated`.
- **Topic detection**: a small classifier on the meeting title +
  agenda + first 2 minutes determines top-level topic, attached as
  metadata. Used to bias retrieval.

### 5.3 Claude Haiku judge wrapper

New module `experiments/v03/haiku_judge.py`. Same protocol as
`structured_judge.StructuredJudge` (extract + verify pattern),
but the LLM calls go to Anthropic's API.

Uses Anthropic's prompt caching aggressively:

- The system prompt + extract instructions are stable across all
  calls — cached at the API level.
- Speaker-specific cached extracts: when the same speaker is the
  subject of consecutive judge calls, their prior utterance extracts
  amortize.
- Per-meeting cached extracts: every utterance in a meeting shares
  much of the meeting context.

Expected p50 with caching: ~500–700ms per verify call.

Falls back to `StructuredJudge` (local llama3.1:8b) if Haiku is
unreachable. Falls back to "no judgment, route to slow lane" if
both are unreachable.

### 5.4 Speculative pre-fetch loop

A background loop runs continuously while a speaker is talking. On
every partial-transcript chunk (~500ms cadence):

- Pre-embed the partial via `nomic-embed-text`.
- Pre-recall top-10 candidates from the graph.
- Pre-cache structured-judge extracts for those candidates.

When the silence detector fires (end of utterance), the recall and
candidate extracts are already warm. The hot path only pays the
Haiku verify call latency.

Pre-fetch cost: ~50ms × 10 partials/utterance = 500ms of background
work (not on the hot path). Acceptable on modern hardware; a 4090
handles the embedding workload fine.

### 5.5 Context-builder for the alert

When the judge returns a positive contradiction verdict, before we
fire the alert we walk the graph for the rationale:

```cypher
// 1. Lineage of the suspected contradicting prior claim — what
//    was it superseded by, what superseded it?
MATCH path = (suspected:Claim)-[:SUPERSEDES*0..]->(ancestor:Claim)
MATCH (ep:Episode)-[:OBSERVED]->(suspected)
RETURN [n IN nodes(path) | {claim: n.subject_text + ' ' + n.predicate_text + ' ' + n.object_text,
                             observed_at: n.observed_at}] AS chain,
       ep.source_id, ep.metadata.speaker AS speaker,
       ep.observed_at AS when_said

// 2. Speaker history for the speaker who just contradicted —
//    have they previously taken a stance on this entity?
MATCH (speaker:Entity {source_id: $current_speaker})-[:STATED]->(c:Claim)
      -[:ABOUT]->(target:Entity {entity_id: $target_entity_id})
RETURN c.subject_text, c.observed_at, c.invalidated_at
ORDER BY c.observed_at DESC
LIMIT 3
```

Both queries are sub-100ms on indexed Neo4j. They produce the
human-readable "Last cited X by Bob in *Incident Retrospective
2026-03-12*" string.

### 5.6 Meeting UX — where the alert lands

Three options, ordered by preferred:

- **Teams channel parallel to the meeting**: bot posts to
  `#meeting-<meeting-id>-bot`. Lowest friction, doesn't interrupt
  the meeting's video, allows asynchronous review by participants.
  Most teams already have a meeting-companion Teams channel.
- **Sidebar overlay** (Zoom App / Meet extension): renders the
  alert as a non-blocking card. More invasive but more visible.
  Vendor-specific integration work.
- **Email digest** (fallback for high-volume meetings): all
  contradictions go to a delayed end-of-meeting digest. Loses
  real-time but useful when alerts would be noisy.

The pilot ships Teams only; the others are stretch goals.

Every alert is rendered from a **structured payload** (see §5.7) and
carries three primary actions: acknowledge, dismiss, and **ask
Opus** — the latter triggers the follow-up reasoning path (§5.8).

### 5.7 Alert payload schema

Every alert is a versioned JSON payload. Same shape consumed by the
Teams composer, the Opus follow-up call, audit exports, and any
future overlay UX:

```json
{
  "schema_version": "1",
  "alert_id": "alert_<uuid>",
  "detected_at": 1745776380000,
  "tier": "trailer" | "llm" | "structural",
  "confidence": 0.87,
  "rationale": "Alice cited 250ms gate; Bob revised to 400ms in 2026-03-12",

  "current_utterance": {
    "episode_id": "ep_...",
    "speaker": {"id": "alice@…", "display_name": "Alice"},
    "text": "we agreed last sprint we'd ship this behind a feature flag…",
    "observed_at": 1745776378000,
    "source": "meeting:planning_2026_04_30",
    "source_link": "https://recordings.example.com/abc#t=14m32s",
    "asr_confidence": 0.94
  },

  "prior_claim": {
    "claim_id": "clm_...",
    "episode_id": "ep_...",
    "speaker": {"id": "bob@…", "display_name": "Bob"},
    "subject_text": "rollout latency gate",
    "predicate_text": "is_set_to",
    "object_text": "p99 < 400ms",
    "observed_at": 1741786920000,
    "source": "meeting:incident_retro_2026_03_12",
    "source_link": "https://recordings.example.com/xyz#t=14m22s",
    "transcript_excerpt": "Latency gate for this rollout was raised…"
  },

  "lineage": [
    {"value": "p99 < 250ms", "speaker": "Carol",
     "when": 1731054000000, "source": "Sprint 14 planning",
     "source_link": "..."},
    {"value": "p99 < 400ms", "speaker": "Bob",
     "when": 1741786920000, "source": "Incident retro 2026-03-12",
     "source_link": "..."}
  ],

  "speaker_history": [
    {"speaker": "alice@…", "predicate_text": "is_set_to",
     "object_text": "p99 < 250ms",
     "when": 1731054000000, "source": "Sprint 14 planning"}
  ],

  "judge": {
    "model": "claude-haiku-4-5",
    "decided_by": "llm" | "trailer" | "structural",
    "extract_a": {...},
    "extract_b": {...},
    "verify_response": "..."
  }
}
```

This is the durable artifact. Every consumer of the alert
(Teams card renderer, Opus follow-up, audit exports, future
overlay UI) reads this single shape. The schema is versioned so
fields can be added without breaking existing consumers.

Source links must resolve to a playable, viewable, or readable
record — not just an internal id. ASR providers expose this as
either an embed URL with timestamp anchor, an Otter/Fireflies-style
shareable URL, or (for in-house recording) a signed S3 URL.

### 5.8 Opus follow-up path

The **ask Opus** button on every alert opens a Teams thread (or
sidebar conversation) backed by Claude Opus 4.7. The first message
is auto-composed from the alert payload (§5.7) plus the linked
transcripts. Subsequent messages from the team are passed to Opus
with the original context preserved.

```mermaid
graph LR
    Alert[Alert posted<br/>tier-1 or tier-2] --> Click["User clicks<br/>'ask Opus'"]
    Click --> Compose[Compose context bundle:<br/>payload + transcripts<br/>+ lineage + speaker history]
    Compose --> Opus[Claude Opus 4.7<br/>follow-up call<br/>~5–15s, no SLA]
    Opus --> Reply[Threaded reply<br/>in Teams]
    Reply -->|user asks more| FU[Follow-up turn<br/>same context + new question]
    FU --> Opus
    Reply -->|team decides| DEC[Decision recorded<br/>as new Episode<br/>source='alert_resolution']
    DEC --> GRAPH[(Driftgraph)]
```

Use cases for the follow-up call:

- *"Walk me through how this gate moved over time."* — Opus narrates
  the lineage with explicit dates, speakers, and reasoning.
- *"Which other decisions reference this number?"* — Opus searches
  the provided context for references; if not present, asks the
  Driftgraph for related claims (a tool-use pattern; deferred
  beyond Phase F if needed).
- *"What should we resolve before next sprint?"* — synthesis
  question, draws on all the context.
- *"Is the difference here meaningful operationally, or just a
  measurement detail?"* — interpretation, requires reasoning,
  exactly what a frontier model is good at.

**Why Opus and not Haiku here**: Haiku's job in the hot path is
fast classification; Opus's job in the follow-up path is depth of
reasoning. They're solving different problems and the latency
budgets are different. Opus is allowed to take 5–15 seconds per
call because users expect "research" mode to be slower than
"alert" mode.

**Cost control**: token budget cap per follow-up thread (default
~$1 worst-case at Opus rates). Exceed and the thread continues on
Sonnet 4.6 instead. Configurable per-team.

**Privacy**: same as Phase B — meeting transcripts to Anthropic
under whatever ZDR / data-handling agreement covers the pilot. If
the policy answer is no-API-on-transcripts, the Opus follow-up
moves to a local 32B model (qwen-coder, gpt-oss); quality drops
but nothing leaves the building.

**Decisions recorded back into the graph**: when the team
acknowledges, dismisses, or otherwise concludes a follow-up thread,
the conclusion is itself ingested as an Episode with
`source="alert_resolution"`. This closes the loop — the agent's
reasoning becomes auditable, and dismissal patterns become training
data for the v0.5 trained classifier.

## 6. Data model additions

Three small extensions to the existing schema:

### 6.1 Speaker as a first-class entity

```cypher
// Speakers are Entities with a fixed source for stable querying
MERGE (s:Entity {entity_id: $speaker_id})
ON CREATE SET s.canonical = $speaker_name,
              s.source = 'speaker',
              s.created_at = $observed_at,
              s.emb = $name_emb
```

Each meeting utterance creates a Claim where `speaker → STATED →
content`. The `STATED` relationship is a new predicate type that
the per-claim conflict detector treats specially: the claim is
about what *the speaker said*, not what's true in the world. The
contradiction is detected at the *content* level, between two
distinct STATED claims by (potentially) different speakers.

### 6.2 Meeting metadata

A new `:Meeting` node groups utterances:

```cypher
(:Meeting {
    meeting_id, title, started_at, ended_at,
    participants: [...],
    topic_canonical: "..."
})

(:Episode)-[:IN_MEETING]->(:Meeting)
```

Allows queries like "show all contradictions detected in meetings
this week" and bounds the recall scope when needed
(`include_in_meetings_only=$ids`).

### 6.3 Alert as an Episode itself

When an alert is raised, it becomes an Episode in the graph with
`source="meeting_alert"`. This is the audit-trail closure — the
agent's own reasoning is queryable later. If the team dismisses the
alert as a false positive, the dismissal becomes another episode
with `metadata.dismissed_by` set.

This recursion (the agent's outputs becoming inputs) is intentional
— it lets the agent learn from feedback eventually (Phase B/C
work) without changing the data model.

## 7. Privacy & policy decisions

Real meeting transcripts are sensitive. Decisions to settle
**before Phase A starts**, not during:

| Question | Default we recommend | Owner |
|---|---|---|
| Do meeting transcripts leave the building (sent to Anthropic API)? | yes for the pilot, with a Zero-Data-Retention agreement and a 30-day pilot scope | Legal + product |
| Are participants informed and opted in per meeting? | yes, opt-in checkbox at meeting creation | Product |
| Where are recordings retained? | 90 days in encrypted S3 (or Azure Blob), then deleted | DevOps |
| Are dismissed alerts retained? | yes — they're useful negative-example data for v0.5 trained classifier work | Product |
| Can any participant request a meeting be excluded from ingestion? | yes via meeting flag | Product |
| Can speakers see their own claim history? | yes via a "my graph" personal view | Product |
| Is the bot a privileged participant (host-level access) or a peer? | peer; no admin powers | Security |

If the API-judge transcript-leaving-the-building decision can't be
made, the prototype has to wait for the trained-classifier path
(see §10) — there is no other way to fit 3 seconds with a strong
judge.

## 8. Phases & effort

Five phases. Single engineer; calendar dates assume some idle days
for decisions (provider selection, privacy review).

### Phase A — ASR integration + Driftgraph ingest of transcripts (4 days)

**Deliverable**: a meeting can be live-recorded (or replay-fed
from a recorded file), transcripts arrive in real time, every
utterance becomes an Episode in the Driftgraph with speaker, meeting
metadata, **and a deep `source_link` back to the recording at the
correct timestamp**.

**Tasks**:
1. Pick ASR provider (1 day, mostly meetings + procurement). Must
   expose per-utterance speaker ID, timestamp, and a deep-link
   format (embed URL, signed URL, or shareable transcript anchor).
2. Build the audio → ASR → utterance buffer pipeline (~1 day).
3. Wire utterances into `ingest_episode()` with the new metadata
   shape, including the deep `source_link` (~0.5 day).
4. Add `:Meeting` node + `IN_MEETING` relationship to the schema
   (~0.5 day).
5. Add speaker-canonicalization logic (`speaker_id` → Entity); use
   Teams/SSO IDs as the canonical identifier where available
   (~0.5 day).
6. Smoke-test on a recorded sample meeting; verify deep links
   resolve to the correct timestamp (~0.5 day).

**Success criteria**: a 30-minute recorded meeting plays back
end-to-end into Driftgraph; the graph contains Episodes for every
utterance with correct speaker attribution, and a `:Meeting` node
linking them.

### Phase B — Claude Haiku judge wrapper (3 days)

**Deliverable**: drop-in replacement for `StructuredJudge` that
calls Anthropic's API with prompt caching and per-meeting extract
caching, with measured p50/p95 latency on real workloads.

**Tasks**:
1. Implement `experiments/v03/haiku_judge.py` (~1 day).
2. Set up Anthropic API client with retries, timeouts, regional
   endpoints (~0.5 day).
3. Configure prompt caching (system prompt, instructions, in-meeting
   context block) (~0.5 day).
4. Run the kernel V1 eval with `haiku_judge` swapped in to get a
   baseline precision number AND a latency number on a known corpus
   (~0.5 day).
5. Microbench for p50/p95 on warm + cold caches (~0.5 day).

**Success criteria**: p95 verify-call latency ≤ 1100ms; kernel V1
precision ≥ 50% (we expect 60–70%; ≥ 50% is the don't-regress
floor); fallback to local llama3.1:8b is automatic on API failures.

### Phase C — Live alert UX (4 days)

**Deliverable**: Teams-channel alerts appear within 3s of the
contradicting utterance ending in a real meeting (recorded or live).

**Tasks**:
1. Teams bot scaffolding + per-meeting channel creation (~1 day).
2. Alert composer: takes (suspected_claim, prior_claim, lineage,
   speaker_history) → formatted message with deep links (~1 day).
3. Dismissal feedback loop: clicking "dismiss" emits a follow-up
   Episode + updates a calibration counter for that judge tier
   (~0.5 day).
4. End-of-meeting digest for borderline / slow-lane verdicts
   (~0.5 day).
5. End-to-end test on a recorded multi-speaker meeting (~1 day).

**Success criteria**: in a recorded test meeting with 3 known
contradictions and 5 distractors, all 3 alerts surface within 3s
and ≥ 4/5 distractors are correctly NOT alerted on. Dismissal flow
works end-to-end.

### Phase D — Speculative pre-fetch + context-builder (3 days)

**Deliverable**: the hot-path latency under typical load is
measurably below 1.5s p50 and 2.5s p95 thanks to speculative
warming and async context construction.

**Tasks**:
1. Implement the partial-transcript embedding loop (~1 day).
2. Implement the candidate pre-cache and warm-set tracking
   (~0.5 day).
3. Implement the lineage + speaker-history Cypher queries; wire
   into the alert composer (~1 day).
4. Latency regression suite: replay 10 recorded meetings, measure
   p50/p95 (~0.5 day).

**Success criteria**: with pre-fetch enabled, p50 from
end-of-utterance to alert visible ≤ 1300ms; p95 ≤ 2400ms. Without
pre-fetch (baseline), p50 ≤ 1700ms; p95 ≤ 2900ms.

### Phase F — Opus follow-up path (3 days)

**Deliverable**: clicking "ask Opus" on an alert opens a Teams
thread where Claude Opus 4.7 has been pre-fed the alert payload +
linked transcripts + lineage. Multi-turn follow-up works in the
thread; conclusions are recorded back into the graph as
Episodes with `source="alert_resolution"`.

**Tasks**:
1. Implement `experiments/v03/opus_followup.py` — composes the
   context bundle from an alert payload, calls Opus with a system
   prompt that primes it for the analyst role, returns the reply
   (~1 day).
2. Teams thread handler: maintains conversation state per alert
   thread; subsequent messages re-invoke Opus with the original
   context + thread history (~0.5 day).
3. Token-budget cap and Sonnet fallback for long threads
   (~0.5 day).
4. Resolution-recording: when a thread is marked resolved (button
   click or thread inactivity), ingest the conclusion as a new
   Episode (~0.5 day).
5. End-to-end test: take a sampled alert from Phase C, click "ask
   Opus", verify the multi-turn reasoning surfaces useful context
   (~0.5 day).

**Success criteria**: an alert reviewed by Opus provides at least
one piece of context not in the original alert payload (e.g. a
synthesis across the lineage, an interpretation, a follow-up
question worth asking). Multi-turn works correctly. Cost per
follow-up under $1 worst-case at Opus rates.

**Sequencing**: Phase F depends on Phase C (alerts must exist
before they can be followed up on). Can run in parallel with
Phase D.

### Phase E — Validation pilot on real meetings (5 days)

**Deliverable**: a structured 30-hour pilot on the agreed pilot
team, with measured precision/recall on contradiction detection
and a structured retrospective.

**Tasks**:
1. Pilot team agreement (~1 day, mostly waiting): which team, which
   meeting types, what consent looks like.
2. 30 hours of meetings recorded + ingested (~1 day of bot
   operation).
3. Manual labeling: a domain expert reviews all alerts and a sample
   of un-alerted utterances; classifies each as TP/FP/missed
   (~1.5 days).
4. Compute pilot precision/recall (~0.25 day).
5. Retrospective with the pilot team: did the alerts help, hurt,
   distract? Adjust threshold and prompt based on feedback
   (~1 day).
6. Write up as `docs/PILOT_MEETING_AGENT.md` with the same
   transparency contract as `docs/VALIDATION_v04.md` (~0.25 day).

**Success criteria**: precision ≥ 60% on labeled contradictions,
recall ≥ 50%, no participant marks the experience as net-negative
in the retrospective. Numbers below these thresholds gate
production rollout.

## 9. Open questions to settle before Phase A starts

These have to be answered or the plan stops:

1. **API privacy**: Anthropic API for the judge step — is
   transcript-data-leaving-the-building acceptable for the pilot
   team? If no, this prototype waits on the trained classifier
   (V0.4 H5; +1–2 months).
2. **Pilot team selection**: which team's meetings? Engineering
   standup? Product planning? Compliance-team review? Different
   teams will surface different patterns; pick one before tooling
   is built so adapters can be tuned.
3. **ASR provider**: see §5.1. Decision drives integration cost in
   Phase A.
4. **Teams vs sidebar**: Teams is the default; if the team strongly
   prefers in-meeting overlay, Phase C effort grows by 2–3 days for
   the Zoom/Meet app integration.
5. **Privacy review path**: who signs off on Anthropic API,
   recording retention, and participant consent? Often the long
   pole.

## 10. Risks and contingencies

| Risk | Likelihood | Mitigation |
|---|---|---|
| Privacy review takes >4 weeks | medium | Run privacy review in parallel with Phases A–B; fallback to no-API mode (digest only, no real-time) if review fails |
| ASR errors cause false-positive contradictions | medium | Confidence-score gating: discard utterances with ASR confidence below threshold; flag low-confidence alerts as such |
| Speaker diarization confuses multiple voices | medium | Per-meeting calibration on the first 2 minutes; dismiss alerts where speaker ID confidence is below threshold |
| Anthropic API latency spikes (regional, weekend traffic) | low–medium | 1.5s timeout in Phase B; fall back to slow-lane on timeout; alert dropped rather than misfired |
| Tier-2 precision below 50% on pilot data | medium | Graceful fallback to digest-only; don't ship real-time alerts until precision threshold met |
| Alert noise causes pilot team to disable bot | medium | Conservative initial confidence threshold (only ≥80% Haiku verdicts surface); raise/lower based on feedback |
| Cost runs hot (Anthropic API spend per meeting) | low | Cache aggressively; monitor token spend per meeting; ~30 utterances / meeting × ~500 tokens / utterance × $1/1M = ~$0.015/meeting at Haiku rates. ~$5/team/week at one meeting/day. |
| Bot disrupts meeting flow socially | medium | Teams channel rather than in-meeting overlay; conservative alert threshold; team can pause bot for sensitive discussions |

## 11. What's deliberately NOT in this prototype

- **Multi-tenant / multi-org SaaS**: this is a single-team pilot.
- **Trained classifier (V0.4 H5)**: parallel track, not in this
  scope. When ready, swaps in for Haiku to drop latency further and
  remove the API dependency.
- **Email ingestion**: explicitly out of scope. In MS-ecosystem
  teams, async comms typically live in Teams chat; if email turns
  out to matter, it can be added as another adapter later.
- **Production hardening of Driftgraph**: the MVP plan
  (`product/MVP_PLAN.md`) Phases 1–3 (HTTP API, Docker compose,
  concurrency safety) are prerequisites for production deployment
  but not for the pilot.
- **Audio output (bot speaking up in the meeting)**: explicitly
  out of scope. Posts to channel only.
- **Custom ASR or speaker-recognition models**: off-the-shelf is
  fine.

## 12. What ships at the end of the pilot

A pilot deployment that demonstrates, with measured numbers:

- Per-utterance latency p50 ≤ 1.3s, p95 ≤ 2.4s, end-to-end from
  utterance silence to Teams alert visible.
- Tier-2 contradiction precision ≥ 60% on a 30-hour real-meeting
  corpus, with manual labeling.
- Tier-1 trailer-resolved alerts (Jira parent / Teams thread / "as
  Alice said earlier" with disambiguation) at ≥ 95% precision.
- Every alert includes the source documentation (speaker, meeting,
  timestamp, deep link to the recording at the right moment, plus
  the supersession lineage).
- "Ask Opus" follow-up works on at least 80% of alerts and
  produces useful synthesis context in 90% of follow-up calls
  (subjective rating from the pilot team).
- Pilot team retrospective documenting whether the bot was net-
  helpful and what to change next.
- The system survives 30 hours of live ingestion without
  data-corruption, missed alerts that should have fired, or
  duplicate alerts within the same meeting.

These numbers determine whether the prototype graduates to a real
product (a parallel sub-track of the MVP plan), iterates on a v0.6
research direction, or shelves with a published negative result.

## 13. Sequence at a glance

```
Day 1      Decision: API privacy + ASR provider + pilot team
Day 2–5    Phase A: ASR + ingest pipeline (with deep source_links)
Day 6–8    Phase B: Claude Haiku judge wrapper
Day 9–12   Phase C: Teams alert UX + alert payload schema
Day 13–15  Phase D: Pre-fetch + context-builder
Day 13–15  Phase F: Opus follow-up path (parallel with D)
Day 16     Decision: pilot team consent + privacy review sign-off
Day 17–21  Phase E: 30-hour pilot + analysis
Day 22     Retrospective + go/no-go on production sub-track
```

Phases D and F run in parallel (both depend on Phase C; neither
depends on the other). Total engineer-days: ~22 if F is sequenced
serially, ~19 if F runs in parallel with D for two engineers, ~22
for one engineer doing them sequentially.

With realistic 30% buffer: ~28 calendar days for one engineer
(both D and F), or ~25 calendar days if D and F can be done by
two people in parallel.

If the privacy-review path takes longer than engineering (likely),
slot it as a parallel work-stream starting on Day 1. The technical
work blocks on the API decision but everything before that is
hypothesis-validation work that can run in either world.

---

**Output of this plan, if executed**: a working real-time meeting
contradiction detector. Validated. Honest about its precision.
Ready to either (a) graduate to production, (b) feed lessons into
the trained-classifier work that replaces the API judge, or (c)
ship as a published negative result if precision can't clear the
pilot threshold.
