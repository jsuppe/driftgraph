# Driftgraph

**Your team's epistemic substrate, woven into your AI coding agent.**

Decisions get made in chat, in commits, in pair-programming sessions,
in agent conversations. Most of them never make it into the project's
collective memory. Six weeks later, two engineers are arguing about
something that was already decided, neither remembers the rationale,
and the agent is unhelpfully suggesting both options as equally valid
because it doesn't know either.

Driftgraph fixes this — without ingesting your debugging sessions,
without surveilling your work, and without locking you into one tool.

---

## What Driftgraph gives you

### 1. Your AI agent knows what your team believes.

Open a session in Claude Code (or Cursor, or Codex). The agent
already has context on your team's current decisions, the rationale
behind them, and the active points of disagreement. When you ask it
to "switch the auth flow to OAuth2," it doesn't quietly comply if
the team's most recent ADR mandates JWT — it says:

> *"ADR-0042 currently specifies JWT, and Bob raised concerns about
> refresh-token rotation in chat yesterday. Are you superseding that
> decision? What's your rationale?"*

Team awareness is ambient. The agent pulls relevant context into
generation automatically; you don't need to remember to query for
it.

### 2. Decisions get captured at the moment of decision.

When you commit to a project-affecting change, the agent prompts
for a rationale and records both the decision and its reasoning.
Not retrospectively, not via reluctant ADR archaeology — at the
moment the decision is made.

The agent never silently writes to the graph. Capture is always
an explicit tool call (`record_decision`, `record_intent`,
`flag_contradiction`), so speculation, exploration, and "let me
think out loud" stay where they belong: in your personal context,
not in the team's record.

### 3. Your work history follows you.

Switch from Claude Code to Cursor. Take a vacation. Come back two
months later. Your agent picks up with the same understanding of
the project, your prior decisions, your in-progress threads.
Driftgraph carries continuity at the **developer** level, not the
harness level.

You can also query directly:

> *"what did I decide about JWT refresh-token rotation last month?"*

Your personal layer answers without round-tripping through the
team graph.

---

## A typical session

Monday morning. You open Claude Code in `~/work/sparkeye`. The
session start hook reads your project context.

> ```
> Driftgraph online — Sparkeye project.
>
> Recent team activity:
>   • ADR-0042 (JWT auth, May 6) ✅
>   • ADR-0043 (Pixel 8 hardware, May 8) ✅
>   • Bob raised refresh-token concerns in #sparkeye-demo on May 9
>
> Your in-progress threads:
>   • auth middleware (paused Friday afternoon)
>   • report-screen layout (open thread, 2 days)
> ```

You: *"continue what I was doing on Friday."*

The agent pulls from your personal layer, surfaces the open auth-
middleware thread, picks up where you left off.

You: *"actually — given Bob's concern, let's switch to OAuth2."*

Agent: *"That supersedes ADR-0042. Do you want to proceed? What's
the rationale?"*

You: *"JWT can't do refresh-token rotation cleanly without server-
side state, and we already need server-side state for rate
limiting. OAuth2 is simpler."*

The agent records the decision, files a contradiction alert into
`#sparkeye-demo`, opens a draft ADR-0044 in the repo, and proceeds
with the migration. Your team sees the alert before you've even
finished the change. Bob comments with his earlier concern; the
two of you decide together.

No archaeology. No "wait, why did we pick this?" three months from
now. The decision and its reasoning are in the graph alongside the
code.

---

## What Driftgraph doesn't do

- **No surveillance.** Driftgraph doesn't capture your prompts,
  file reads, debugging sessions, or exploratory conversations.
  None of that is decision-shaped, and none of it goes into the
  graph.
- **No silent capture.** The agent never writes to the graph
  without an explicit tool call. Speculation, exploration, "I'm
  just thinking out loud" — all stay in your personal context
  unless you commit them.
- **No vendor lock-in.** Your memory lives in Driftgraph, not
  inside Claude Code or Cursor or Codex. Switch harnesses freely.
  Switch teams freely.
- **No "merge on update."** When two contributors contradict each
  other, Driftgraph keeps both — old and new, with timestamps and
  rationales — so the disagreement is auditable, not papered over.

---

## Two layers, one substrate

Driftgraph is one graph database with two co-located clusters:

- **Team layer** — shared across the project. Decisions,
  rationales, supersession chains, contradictions. Auditable,
  queryable, and connected to your team's actual artifacts (ADRs
  in the repo, conversations in chat).
- **Personal layer** — yours alone. Your working hypotheses, your
  in-progress threads, your past decisions. Lives in the same
  graph but isolated from team queries.

The two layers walk between each other through shared entities —
the file `auth.py` is the same node whether your personal layer
asks about it or the team layer does. This means your agent can
answer *"where do I diverge from team consensus?"* as a single
query, and divergence becomes a real-time signal instead of a
post-hoc surprise.

---

## Who Driftgraph is for

- Small-to-medium engineering teams (3–30 developers) who use AI
  coding agents on shared codebases.
- Teams that make real architectural decisions, not just CRUD apps.
  The value compounds when the team's epistemic state actually
  matters.
- Teams that have felt the pain of *"we already decided this, why
  is it back on the table?"* or *"what was the reason for X
  again?"*

---

## Status

- **Today:** Driftgraph runs as a Discord bot for team chat
  ingestion + GitHub Actions auto-sync for repo state. Foundation
  drift, contradiction alerts, and rationale embeddings are live.
  Multi-project routing supported (one bot, isolated graphs per
  project).
- **Shipping next:** Agent integration via Claude Code hooks. Five
  tool definitions (`record_decision`, `record_intent`,
  `query_team_state`, `query_personal_state`, `flag_contradiction`)
  bring team awareness directly into agent sessions. Personal
  layer co-located in the same graph, gated by tier + user_id.
- **On the horizon:** Cross-harness support (Cursor, Codex).
  Loom-validated warrants on team-tier decisions (Toulmin-style
  argument validation as a first-class quality signal).

---

## How it stays out of your way

The fundamental UX question is *when does the agent prompt vs.
proceed silently?* Three principles:

- **Reads are ambient.** The agent freely pulls team context into
  generation. You never have to ask for it. Cost is one cheap
  query per relevant turn.
- **Writes are explicit.** The agent never writes to the graph
  unless it calls a write tool. The tools require rationale.
  Speculation can't sneak through.
- **Prompting is heuristic, not blanket.** When you edit a tracked
  file (schemas, configs, ADRs, files referenced in active
  decisions), the agent considers whether to prompt. When you edit
  scratch code, debug logs, or anything outside the project's
  decision surface, it stays quiet.

You should feel the agent more, not less. If Driftgraph is
nagging you on routine work, the heuristic is wrong and we'll fix
it. If decisions are slipping through unrecorded, same.

---

*Driftgraph is built by a small team and runs as a self-hosted
Discord bot today. Source: [github.com/jsuppe/sdr-graph-memory](https://github.com/jsuppe/sdr-graph-memory)
(prototype phase). Get in touch if you'd like to pilot it on your
team's project.*
