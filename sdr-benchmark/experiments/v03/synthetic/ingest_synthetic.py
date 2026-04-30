#!/usr/bin/env python3
"""
Ingest the synthetic Photon corpus into Driftgraph.

Reads JSONL files produced by generate_corpus.py and replays them
into Driftgraph as Episodes (one per utterance / message / page-rev /
commit / Jira event), with appropriate `source`, `source_id`,
`metadata`, and `observed_at` per-source.

Schema additions:
  - :Meeting nodes (one per Teams meeting), linked from utterance
    Episodes via :IN_MEETING.
  - Speaker entities (`source="speaker"`, `entity_id=email_id`)
    canonicalized across all sources.

Domain adapters (multi-source dispatch):
  - teams_meeting    → TeamsMeetingAdapter
  - teams_chat       → TeamsChatAdapter
  - confluence       → ConfluenceAdapter
  - github_commit    → KernelTrailerAdapter (the kernel adapter
                       generalizes to any git repo with the same
                       'This reverts commit X' / 'Reverts: X' format)
  - jira_*           → JiraAdapter

Usage:
  python -m experiments.v03.synthetic.ingest_synthetic
  python -m experiments.v03.synthetic.ingest_synthetic --reset    # drop_all first
  python -m experiments.v03.synthetic.ingest_synthetic --no-judge # skip LLM, structural only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
GEN = HERE / "generated"
SDR_BENCH = HERE.parent.parent.parent
sys.path.insert(0, str(SDR_BENCH))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from experiments.v03.schema import (                              # noqa
    connect, drop_all, init_schema,
    CREATE_MEETING, LINK_EPISODE_TO_MEETING,
)
from experiments.v03.embed import Embedder                        # noqa
from experiments.v03.extract import ClaimExtractor                # noqa
from experiments.v03.conflict import (                            # noqa
    EpisodeOllamaJudge,
    StructuralPlusOllama,
)
from experiments.v03.ingest import Ingestor                       # noqa
from experiments.v03.structured_judge import StructuredJudge      # noqa
from experiments.v03.kernel_adapter import KernelTrailerAdapter   # noqa
from experiments.v03.teams_meeting_adapter import TeamsMeetingAdapter  # noqa
from experiments.v03.teams_chat_adapter import TeamsChatAdapter   # noqa
from experiments.v03.confluence_adapter import ConfluenceAdapter  # noqa
from experiments.v03.jira_adapter import JiraAdapter              # noqa
from experiments.v03.multi_source_adapter import MultiSourceAdapter  # noqa


# ────────────────────────────────────────────────────────────────────
#  Per-source episode-shape converters
# ────────────────────────────────────────────────────────────────────

def utterance_text(speaker_id: str, text: str) -> str:
    """Format an utterance as 'speaker_id said: ...' so the structured
    judge can see the speaker as part of the content. Same shape we
    used for kernel commits ('Author committed: ...')."""
    return f"{speaker_id} said: {text}"


def teams_meeting_to_episodes(meeting: dict) -> tuple[dict, list[dict]]:
    """Returns (meeting_node_args, [utterance_episode_args, ...])."""
    meeting_id = meeting["meeting_id"]
    started_ms = meeting.get("started_at_ms") or 0
    duration_min = int(meeting.get("duration_minutes", 60))
    ended_ms = started_ms + duration_min * 60_000
    participants = meeting.get("participants", [])

    meeting_node = {
        "meeting_id": meeting_id,
        "title": meeting.get("title", ""),
        "kind": meeting.get("meeting_type", "meeting"),
        "started_at": started_ms,
        "ended_at": ended_ms,
        "participants": participants,
        "metadata": json.dumps({
            "week": meeting.get("week"),
            "duration_minutes": duration_min,
        }, default=str),
    }

    episodes = []
    for i, u in enumerate(meeting.get("utterances", [])):
        speaker = u.get("speaker_id", "unknown@unknown")
        text = u.get("text", "").strip()
        if not text:
            continue
        offset_s = int(u.get("offset_seconds", 0))
        observed_at = started_ms + offset_s * 1000
        episodes.append({
            "text": utterance_text(speaker, text),
            "source": "teams_meeting",
            "source_id": f"teams_meet:{meeting_id}:utt:{i:03d}",
            "metadata": {
                "speaker_id": speaker,
                "meeting_id": meeting_id,
                "meeting_title": meeting.get("title", ""),
                "meeting_kind": meeting.get("meeting_type", "meeting"),
                "utterance_index": i,
                "offset_seconds": offset_s,
                "raw_text": text,  # without 'speaker said:' framing
                "week": meeting.get("week"),
            },
            "observed_at": observed_at,
        })
    return meeting_node, episodes


def teams_chat_to_episode(chat: dict) -> dict:
    sender = chat.get("sender_id", "unknown@unknown")
    text = chat.get("text", "").strip()
    return {
        "text": utterance_text(sender, text),
        "source": "teams_chat",
        "source_id": f"teams_chat:{chat.get('channel', '?')}"
                     f":{chat.get('message_id', '?')}",
        "metadata": {
            "sender_id": sender,
            "channel": chat.get("channel"),
            "message_id": chat.get("message_id"),
            "thread_root_id": chat.get("thread_root_id"),
            "reply_to_id": chat.get("reply_to_id"),
            "raw_text": text,
            "week": chat.get("week"),
        },
        "observed_at": chat.get("sent_at_ms", 0),
    }


def confluence_to_episode(page: dict) -> dict:
    author = page.get("author_id", "unknown@unknown")
    body = page.get("body_markdown", "")
    title = page.get("title", "")
    page_id = page.get("page_id", "?")
    revision_id = page.get("revision_id", "?")
    return {
        # Title + body provides natural-language signal for the judge.
        "text": f"{author} wrote in '{title}':\n{body}",
        "source": "confluence",
        "source_id": f"confluence:{page_id}:rev:{revision_id}",
        "metadata": {
            "author_id": author,
            "page_id": page_id,
            "revision_id": revision_id,
            "parent_revision_id": page.get("parent_revision_id"),
            "title": title,
            "page_type": page.get("page_type"),
            "labels": page.get("labels", []),
            "raw_body": body,
            "week": page.get("week"),
        },
        "observed_at": page.get("edited_at_ms", 0),
    }


def github_commit_to_episode(commit: dict) -> dict:
    author = commit.get("author_id", "unknown@unknown")
    subject = commit.get("subject", "")
    body = commit.get("body", "")
    sha = commit.get("sha", "?")
    return {
        "text": f"{author} committed: {subject}.\n{body}",
        "source": "github_commit",
        # Source-id matches the kernel-adapter convention so its
        # 'This reverts commit <SHA>' resolution works.
        "source_id": f"github:{sha}",
        "metadata": {
            "author_id": author,
            "sha": sha,
            "repo": commit.get("repo"),
            "subject": subject,
            "raw_body": body,
            "reverts_sha": commit.get("reverts_sha"),
            "week": commit.get("week"),
        },
        "observed_at": commit.get("committed_at_ms", 0),
    }


def jira_event_to_episode(event: dict) -> dict:
    author = event.get("author_id", "unknown@unknown")
    ticket = event.get("ticket_key", "?")
    event_type = event.get("event_type", "comment")
    event_id = event.get("event_id", "?")

    if event_type == "create":
        title = event.get("title", "")
        desc = event.get("description", "")
        text = f"{author} opened {ticket} '{title}':\n{desc}"
    elif event_type == "comment":
        text = (f"{author} commented on {ticket}: "
                f"{event.get('comment_text', '')}")
    elif event_type == "status_change":
        f = event.get("from_status", "")
        t = event.get("to_status", "")
        note = event.get("comment_text", "")
        text = (f"{author} moved {ticket} from '{f}' to '{t}'."
                + (f" {note}" if note else ""))
    else:
        text = f"{author} on {ticket}: {event}"

    return {
        "text": text,
        "source": f"jira_{event_type}",
        # Source-id by ticket then event so cross-event lookups work.
        "source_id": f"jira:{ticket}:{event_id}",
        "metadata": {
            "author_id": author,
            "ticket_key": ticket,
            "event_type": event_type,
            "event_id": event_id,
            "parent_ticket_key": event.get("parent_ticket_key"),
            "duplicate_of": event.get("duplicate_of"),
            "fields": {k: event.get(k) for k in (
                "title", "type", "status", "priority", "description",
                "comment_text", "from_status", "to_status",
            ) if event.get(k) is not None},
            "week": event.get("week"),
        },
        "observed_at": event.get("occurred_at_ms", 0),
    }


# ────────────────────────────────────────────────────────────────────
#  Driver
# ────────────────────────────────────────────────────────────────────

def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def main(args):
    drv = connect()
    if args.reset:
        print("[reset] dropping all data + DDL...", flush=True)
        drop_all(drv)
    init_schema(drv)

    # Load corpora.
    meetings = load_jsonl(GEN / "teams_meetings.jsonl")
    chats = load_jsonl(GEN / "teams_chats.jsonl")
    pages = load_jsonl(GEN / "confluence_pages.jsonl")
    commits = load_jsonl(GEN / "github_commits.jsonl")
    jira_events = load_jsonl(GEN / "jira_tickets.jsonl")
    print(f"Loaded synthetic corpus:")
    print(f"  meetings:  {len(meetings)} (expanding to per-utterance)")
    print(f"  chats:     {len(chats)}")
    print(f"  confluence:{len(pages)}")
    print(f"  commits:   {len(commits)}")
    print(f"  jira:      {len(jira_events)}", flush=True)

    embedder = Embedder()
    extractor = ClaimExtractor(model=args.extract_model)
    if args.no_judge:
        episode_judge = None
    else:
        episode_judge = StructuredJudge(model=args.judge_model)
    judge = StructuralPlusOllama()

    adapter = MultiSourceAdapter({
        "teams_meeting":     TeamsMeetingAdapter(),
        "teams_chat":        TeamsChatAdapter(),
        "confluence":        ConfluenceAdapter(),
        "github_commit":     KernelTrailerAdapter(),
        "jira_create":       JiraAdapter(),
        "jira_comment":      JiraAdapter(),
        "jira_status_change": JiraAdapter(),
    })

    ingestor = Ingestor(
        drv, embedder=embedder, extractor=extractor,
        conflict_judge=judge, episode_judge=episode_judge,
        domain_adapter=adapter,
        episode_gate_min_score=args.gate_min_score,
        episode_gate_topk=args.gate_topk,
        episode_gate_winner_takes_all=False,
    )

    # ---- Phase 1: build a chronological event stream ----
    events: list[tuple[int, str, dict]] = []  # (ts, kind, payload)
    for m in meetings:
        events.append((m.get("started_at_ms", 0), "meeting", m))
    for c in chats:
        events.append((c.get("sent_at_ms", 0), "chat", c))
    for p in pages:
        events.append((p.get("edited_at_ms", 0), "page", p))
    for cmt in commits:
        events.append((cmt.get("committed_at_ms", 0), "commit", cmt))
    for je in jira_events:
        events.append((je.get("occurred_at_ms", 0), "jira", je))
    events.sort(key=lambda e: e[0])
    print(f"\nTotal events to ingest in chronological order: {len(events)}",
          flush=True)

    t0 = time.time()
    ingest_count = 0

    for i, (ts, kind, payload) in enumerate(events, 1):
        if kind == "meeting":
            mtg_args, ep_args_list = teams_meeting_to_episodes(payload)
            with drv.session() as s:
                s.run(CREATE_MEETING, **mtg_args)
            for ep_args in ep_args_list:
                r = ingestor.ingest_episode(**ep_args)
                with drv.session() as s:
                    s.run(LINK_EPISODE_TO_MEETING,
                          meeting_id=mtg_args["meeting_id"],
                          episode_id=r.episode_id)
                ingest_count += 1
        elif kind == "chat":
            ingestor.ingest_episode(**teams_chat_to_episode(payload))
            ingest_count += 1
        elif kind == "page":
            ingestor.ingest_episode(**confluence_to_episode(payload))
            ingest_count += 1
        elif kind == "commit":
            ingestor.ingest_episode(**github_commit_to_episode(payload))
            ingest_count += 1
        elif kind == "jira":
            ingestor.ingest_episode(**jira_event_to_episode(payload))
            ingest_count += 1

        if i % 25 == 0:
            elapsed = time.time() - t0
            print(f"  [{i}/{len(events)}] {kind:8s} {ingest_count} eps ingested "
                  f"({elapsed:.0f}s, {elapsed/max(1, i):.1f}s/event avg)",
                  flush=True)

    elapsed = time.time() - t0
    print(f"\nIngestion complete: {ingest_count} episodes in {elapsed:.0f}s",
          flush=True)

    # ---- Quick graph-stats sanity check ----
    with drv.session() as s:
        stats = s.run("""
            OPTIONAL MATCH (ep:Episode) WITH count(ep) AS n_ep
            OPTIONAL MATCH (m:Meeting) WITH n_ep, count(m) AS n_meet
            OPTIONAL MATCH (c:Claim) WITH n_ep, n_meet, count(c) AS n_cl
            OPTIONAL MATCH (e:Entity) WITH n_ep, n_meet, n_cl, count(e) AS n_ent
            OPTIONAL MATCH (p:Predicate) WITH n_ep, n_meet, n_cl, n_ent, count(p) AS n_pred
            OPTIONAL MATCH ()-[s:SUPERSEDES]->() WITH n_ep, n_meet, n_cl, n_ent, n_pred, count(s) AS n_sup
            OPTIONAL MATCH ()-[se:SUPERSEDES_EP]->() WITH n_ep, n_meet, n_cl, n_ent, n_pred, n_sup, count(se) AS n_sup_ep
            RETURN n_ep, n_meet, n_cl, n_ent, n_pred, n_sup, n_sup_ep
        """).single()
    print(f"\nGraph stats:")
    print(f"  Episodes:        {stats['n_ep']}")
    print(f"  Meetings:        {stats['n_meet']}")
    print(f"  Claims:          {stats['n_cl']}")
    print(f"  Entities:        {stats['n_ent']}")
    print(f"  Predicates:      {stats['n_pred']}")
    print(f"  SUPERSEDES:      {stats['n_sup']}")
    print(f"  SUPERSEDES_EP:   {stats['n_sup_ep']}")
    print(f"\nIngestor stats: {ingestor.stats}", flush=True)

    drv.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true",
                    help="Drop all data + DDL before ingesting "
                         "(use this for a clean run).")
    ap.add_argument("--no-judge", action="store_true",
                    help="Skip the structured episode-level judge "
                         "(faster ingestion for testing topology only).")
    ap.add_argument("--extract-model", default="llama3.1:8b",
                    dest="extract_model")
    ap.add_argument("--judge-model", default="llama3.1:8b",
                    dest="judge_model")
    ap.add_argument("--gate-min-score", type=float, default=0.80,
                    dest="gate_min_score")
    ap.add_argument("--gate-topk", type=int, default=10,
                    dest="gate_topk")
    main(ap.parse_args())
