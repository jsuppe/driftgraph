# Discord Demo Roadmap — Driftgraph chat-overlay prototype

## Status

Early-stage local prototype. The sparkeye-demo Discord bot runs locally; the goal is to validate the Driftgraph memory layer in a real conversational context before building toward a hosted version.

## Near-term milestones

- [ ] Stable local demo running both `driftgraph` and `sparkeye` databases
- [ ] End-to-end ingest: Discord message → Neo4j → memory query round-trip
- [ ] First public demo recording

## ⏰ Calendar item — Neo4j Enterprise license decision (~2026-06-01)

The 30-day evaluation trial accepted on 2026-05-02 expires around 2026-06-01. A permanent license must be in place before that date or Neo4j Enterprise will refuse to start, taking down the whole demo.

Options: (a) Developer Edition (recommended), (b) commercial Enterprise, (c) per-project Community containers. See `neo4j-setup.md` for details and the application checklist.

💭 Reminder agent fired 2026-05-22 (this PR). Decision needed by ~2026-06-01.

## Longer-term

- Hosted deployment (path TBD — cloud Neo4j AuraDB or self-hosted)
- Multi-user / multi-project isolation
- Public API for external integrations

## Changelog

- 2026-05-02 — Neo4j Enterprise trial started; local demo running.
- 2026-05-22 — Neo4j license-decision reminder PR opened by scheduled agent.
