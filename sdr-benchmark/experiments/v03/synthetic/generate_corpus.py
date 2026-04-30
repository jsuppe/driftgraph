#!/usr/bin/env python3
"""
Synthetic-corpus generator for the Photon project.

Reads project_photon.yaml and produces realistic per-source artifacts
(Teams meetings, Teams chats, Confluence pages, GitHub commits, Jira
tickets) plus a ground-truth labels file mapping planted
contradictions to the episode IDs that establish prior values vs.
the supersession events.

Backends:
  * Anthropic API (preferred — set ANTHROPIC_API_KEY and pip install
    anthropic). Uses claude-sonnet-4-6 by default.
  * Local Ollama (fallback) — uses qwen2.5-coder:32b (if loaded) or
    falls back to gemma4:31b / llama3.1:8b.

Output:
  generated/teams_meetings.jsonl
  generated/teams_chats.jsonl
  generated/confluence_pages.jsonl
  generated/github_commits.jsonl
  generated/jira_tickets.jsonl
  generated/ground_truth.jsonl
  generated/manifest.json   (summary of what got generated, with
                             episode_id → planted_contradiction map)

Usage:
  python generate_corpus.py
  python generate_corpus.py --backend ollama --model qwen2.5-coder:32b
  python generate_corpus.py --only teams_meetings   (regenerate one source)
  python generate_corpus.py --dry-run --limit 2     (smoke-test)
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

import yaml

HERE = Path(__file__).resolve().parent
SPEC_PATH = HERE / "project_photon.yaml"
OUT_DIR = HERE / "generated"


# ────────────────────────────────────────────────────────────────────
#  Backend abstraction
# ────────────────────────────────────────────────────────────────────

class LLMBackend:
    """Common surface for Anthropic and Ollama backends."""

    def complete(self, *, system: str, prompt: str,
                 max_tokens: int = 2000) -> str:
        raise NotImplementedError


class AnthropicBackend(LLMBackend):
    def __init__(self, model: str = "claude-sonnet-4-6"):
        try:
            import anthropic  # noqa
        except ImportError as e:
            raise RuntimeError(
                "Anthropic backend requested but `anthropic` package "
                "not installed. `pip install anthropic`.") from e
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY not set.")
        self._client = anthropic.Anthropic()
        self.model = model
        self.calls = 0

    def complete(self, *, system: str, prompt: str,
                 max_tokens: int = 2000) -> str:
        self.calls += 1
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        # Concat text blocks (single text-block typical).
        return "".join(b.text for b in resp.content
                       if getattr(b, "type", "text") == "text").strip()


class OllamaBackend(LLMBackend):
    def __init__(self, model: str = "qwen2.5-coder:32b",
                 endpoint: str = "http://localhost:11434",
                 timeout: float = 240.0):
        import requests  # noqa
        self._requests = __import__("requests")
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        self.calls = 0

    def complete(self, *, system: str, prompt: str,
                 max_tokens: int = 2000) -> str:
        # Local Ollama runners occasionally crash mid-stream
        # ("llama runner process has terminated"). Retry with a
        # short backoff so the corpus run survives a single restart;
        # raise RuntimeError on persistent failure so caller's
        # `except RuntimeError` skip path engages.
        import time as _time
        self.calls += 1
        full_prompt = f"{system}\n\n{prompt}"
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                r = self._requests.post(
                    f"{self.endpoint}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": full_prompt,
                        "stream": False,
                        "keep_alive": "60m",
                        "options": {
                            "temperature": 0.7,
                            "num_predict": max_tokens,
                        },
                    },
                    timeout=self.timeout,
                )
                r.raise_for_status()
                return (r.json().get("response") or "").strip()
            except Exception as e:
                last_err = e
                if attempt < 2:
                    _time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"ollama failed after retries: {last_err}")


# ────────────────────────────────────────────────────────────────────
#  Helpers
# ────────────────────────────────────────────────────────────────────

def deterministic_id(prefix: str, *parts: str) -> str:
    h = hashlib.sha1("::".join(parts).encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{h}"


def parse_iso(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s)


def to_ms(d: dt.datetime) -> int:
    return int(d.timestamp() * 1000)


def first_json_object(s: str) -> Optional[str]:
    """Return the first balanced JSON object in s."""
    s = s.strip()
    # Strip code fences.
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.DOTALL)
    if m:
        return m.group(1)
    start = s.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start:i + 1]
    return None


def parse_json_or_none(raw: str) -> Optional[dict]:
    s = first_json_object(raw)
    if not s:
        return None
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return None


def state_at_week(decisions: list[dict], week: int) -> dict[str, dict]:
    """For each decision, return the active timeline entry as of `week`
    (or None if not yet established). Used to feed the generator the
    current decision state when it produces a given artifact."""
    out: dict[str, dict] = {}
    for d in decisions:
        active = None
        for entry in d["timeline"]:
            if entry["week"] <= week:
                active = entry
        if active:
            out[d["id"]] = {
                "topic": d["topic"],
                "current_value": active["value"],
                "set_by": active["set_by"],
                "established_in_week": active["week"],
                "rationale": active.get("rationale", ""),
            }
    return out


def week_to_dates(spec_start: dt.datetime, week: int) -> tuple[dt.datetime, dt.datetime]:
    """Week 1 starts at spec_start. Each week is 7 days."""
    s = spec_start + dt.timedelta(days=(week - 1) * 7)
    e = s + dt.timedelta(days=7)
    return s, e


# ────────────────────────────────────────────────────────────────────
#  Generators per source
# ────────────────────────────────────────────────────────────────────

GLOBAL_SYSTEM = """\
You are generating realistic synthetic data for a software-engineering
project named "Photon". You are NOT writing fiction or marketing
copy. The output should look like real project artifacts — terse,
specific, technical. Reference team members by their email-style ID
(alice@lumen, bob@lumen, etc.) when natural; otherwise use first names.

You will be asked for one artifact at a time as JSON. Always return
exactly one JSON object, no prose, no markdown fences.
"""


def gen_teams_meeting(backend: LLMBackend, *, spec: dict,
                      week: int, meeting_type: str,
                      meeting_seq: int,
                      contradictions_to_inject: list[dict]) -> dict:
    state = state_at_week(spec["decisions"], week)
    spec_start = parse_iso(spec["project"]["start_date"])
    week_start, week_end = week_to_dates(spec_start, week)
    # Pick a plausible date inside the week.
    meeting_date = week_start + dt.timedelta(days=1, hours=10)

    decisions_due_this_week = [
        d for d in spec["decisions"]
        for entry in d["timeline"]
        if entry["week"] == week
    ]

    decisions_summary = "\n".join(
        f"- {info['topic']}: currently {info['current_value']} "
        f"(set by {info['set_by']} in week {info['established_in_week']})"
        for info in state.values()
    )

    new_this_week = "\n".join(
        f"- {d['topic']}: this week's change is the value '"
        f"{[e for e in d['timeline'] if e['week'] == week][0]['value']}'"
        for d in decisions_due_this_week
    ) or "(none — discussion of in-flight work; no new top-level decisions this week)"

    contradiction_block = ""
    if contradictions_to_inject:
        contradiction_block = (
            "\n\nIMPORTANT: have one or more participants reference "
            "these specific decisions naturally during the meeting:\n"
            + "\n".join(f"- {c['topic']}: '{c['value']}' "
                        f"(stated by {c['set_by']})"
                        for c in contradictions_to_inject)
        )

    team_block = "\n".join(
        f"- {p['display_name']} ({p['id']}, {p['role']}): "
        f"voice — {p['voice']}"
        for p in spec["team"]
    )

    prompt = f"""\
Generate a Microsoft Teams meeting transcript for the Photon project.

Meeting context:
  type: {meeting_type}
  date: {meeting_date.strftime('%Y-%m-%d %H:%M')} ({meeting_date.strftime('%A')})
  duration: 30–60 minutes
  week: {week} (project week {week} of 12)

Team:
{team_block}

Project state at this point:
{decisions_summary}

Decisions reaching a state change this week (must be discussed and resolved):
{new_this_week}{contradiction_block}

Output a single JSON object with this exact shape:
{{
  "title": "<short meeting title>",
  "duration_minutes": <int>,
  "participants": ["alice@lumen", "bob@lumen", ...],
  "utterances": [
    {{"speaker_id": "alice@lumen",
      "text": "<one natural utterance, 1–4 sentences>",
      "offset_seconds": <int starting at 0, increasing>}},
    ...
  ]
}}

Rules:
- 12–25 utterances total. Mix all participants.
- Specific values must appear as numbers / proper-nouns
  (e.g. "p99 < 250ms", "ClickHouse", "ArgoCD") — not vague phrases.
- Don't summarize at the end; cut off mid-action like real meetings.
- offset_seconds increase realistically (5s–60s gaps).

Return ONLY the JSON object.
"""

    raw = backend.complete(system=GLOBAL_SYSTEM, prompt=prompt,
                           max_tokens=4000)
    obj = parse_json_or_none(raw)
    if obj is None:
        raise RuntimeError(
            f"Failed to parse meeting JSON for week {week} "
            f"({meeting_type}). Raw output start: {raw[:300]!r}")

    meeting_id = deterministic_id("mtg", spec["project"]["name"],
                                  meeting_type, str(meeting_seq))
    obj["meeting_id"] = meeting_id
    obj["meeting_type"] = meeting_type
    obj["started_at"] = meeting_date.isoformat()
    obj["started_at_ms"] = to_ms(meeting_date)
    obj["week"] = week
    return obj


def gen_teams_chat(backend: LLMBackend, *, spec: dict,
                   week: int, channel: str, seq: int,
                   thread_root: Optional[dict] = None,
                   contradictions_to_inject: list[dict] = None) -> dict:
    state = state_at_week(spec["decisions"], week)
    spec_start = parse_iso(spec["project"]["start_date"])
    week_start, _ = week_to_dates(spec_start, week)
    msg_dt = week_start + dt.timedelta(
        days=random.uniform(0, 6.5),
        hours=random.uniform(8, 18))

    if thread_root:
        context = (f"This is a reply in a thread started by "
                   f"{thread_root['sender_id']}: "
                   f"\"{thread_root['text'][:200]}\"")
    else:
        context = "This is a new top-level message in the channel."

    contradiction_block = ""
    if contradictions_to_inject:
        contradiction_block = (
            "\nReference these specific values naturally:\n"
            + "\n".join(f"- {c['topic']}: '{c['value']}'"
                        for c in contradictions_to_inject))

    prompt = f"""\
Generate a Microsoft Teams chat message for the Photon project's
'{channel}' channel.

{context}

Project decisions in flight (current state):
{chr(10).join(f"- {info['topic']}: {info['current_value']}" for info in state.values())}
{contradiction_block}

Output ONE JSON object:
{{
  "sender_id": "<email like alice@lumen>",
  "text": "<message body, 1–6 sentences, conversational, can include emoji>"
}}

Rules:
- Casual tone, not formal documentation.
- Specific technical values when relevant (numbers, tool names).
- Replies should engage with the parent message specifically.
"""

    raw = backend.complete(system=GLOBAL_SYSTEM, prompt=prompt,
                           max_tokens=600)
    obj = parse_json_or_none(raw)
    if obj is None:
        raise RuntimeError(
            f"Failed to parse chat JSON for {channel} week {week}. "
            f"Raw: {raw[:200]!r}")

    msg_id = deterministic_id("chat", channel, str(seq))
    obj.update({
        "message_id": msg_id,
        "channel": channel,
        "thread_root_id": thread_root["message_id"] if thread_root else None,
        "reply_to_id": thread_root["message_id"] if thread_root else None,
        "sent_at": msg_dt.isoformat(),
        "sent_at_ms": to_ms(msg_dt),
        "week": week,
    })
    return obj


def gen_confluence_page(backend: LLMBackend, *, spec: dict,
                        week: int, page_type: str,
                        page_seq: int, revision_seq: int,
                        prior_revision: Optional[dict] = None,
                        decision_to_anchor: Optional[dict] = None) -> dict:
    state = state_at_week(spec["decisions"], week)
    spec_start = parse_iso(spec["project"]["start_date"])
    week_start, _ = week_to_dates(spec_start, week)
    edit_dt = week_start + dt.timedelta(days=random.uniform(0, 6))

    decisions_summary = "\n".join(
        f"- {info['topic']}: {info['current_value']}"
        for info in state.values())

    anchor_block = ""
    if decision_to_anchor:
        anchor_block = (
            f"\nThis page must document the following decision in detail:\n"
            f"- Topic: {decision_to_anchor['topic']}\n"
            f"- Current value: {decision_to_anchor['current_value']}\n"
            f"- Rationale: {decision_to_anchor.get('rationale', '')}\n")

    prior_block = ""
    if prior_revision:
        prior_block = (
            f"\nThis is REVISION {revision_seq} of an existing page. "
            f"The prior revision title was \"{prior_revision['title']}\". "
            f"Maintain continuity but reflect the updated state.\n")

    prompt = f"""\
Generate a Confluence page revision for the Photon project.

Page type: {page_type}
Edited: {edit_dt.strftime('%Y-%m-%d')}, week {week}
{prior_block}{anchor_block}

Current project state:
{decisions_summary}

Output ONE JSON object:
{{
  "title": "<page title>",
  "author_id": "<email>",
  "body_markdown": "<the page body, 200–800 words, markdown>",
  "labels": ["<label>", "<label>", ...]
}}

Rules:
- Tone: formal documentation. Use headings, lists, tables where natural.
- Include specific values and decisions; don't be vague.
- Reference the people involved by name where it makes sense.
- If this is a revision, the body should be DIFFERENT from a hypothetical prior version (reflect the updated decisions).
"""

    raw = backend.complete(system=GLOBAL_SYSTEM, prompt=prompt,
                           max_tokens=2400)
    obj = parse_json_or_none(raw)
    if obj is None:
        raise RuntimeError(
            f"Failed to parse Confluence JSON week {week} {page_type}.")

    page_id = (prior_revision["page_id"] if prior_revision
               else deterministic_id("conf_page", spec["project"]["name"],
                                     page_type, str(page_seq)))
    revision_id = deterministic_id("conf_rev", page_id, str(revision_seq))
    obj.update({
        "page_id": page_id,
        "revision_id": revision_id,
        "revision_seq": revision_seq,
        "parent_revision_id": (prior_revision["revision_id"]
                               if prior_revision else None),
        "page_type": page_type,
        "edited_at": edit_dt.isoformat(),
        "edited_at_ms": to_ms(edit_dt),
        "week": week,
    })
    return obj


def gen_github_commit(backend: LLMBackend, *, spec: dict,
                      week: int, seq: int,
                      decision_to_anchor: Optional[dict] = None,
                      reverts_sha: Optional[str] = None,
                      reverts_subject: Optional[str] = None) -> dict:
    state = state_at_week(spec["decisions"], week)
    spec_start = parse_iso(spec["project"]["start_date"])
    week_start, _ = week_to_dates(spec_start, week)
    commit_dt = week_start + dt.timedelta(days=random.uniform(0, 6.5),
                                          hours=random.uniform(9, 19))

    sha = hashlib.sha1(
        f"{spec['project']['name']}::{week}::{seq}".encode()
    ).hexdigest()

    decisions_summary = "\n".join(
        f"- {info['topic']}: {info['current_value']}"
        for info in state.values())

    revert_block = ""
    if reverts_sha:
        revert_block = (
            f"\nThis commit REVERTS commit {reverts_sha[:12]} "
            f"(subject: \"{reverts_subject}\"). Body MUST start with "
            f"'This reverts commit {reverts_sha}.' and explain why.\n")

    anchor_block = ""
    if decision_to_anchor:
        anchor_block = (
            f"\nThis commit implements the decision: "
            f"{decision_to_anchor['topic']} = "
            f"{decision_to_anchor['current_value']}. The subject and "
            f"body should reflect that.\n")

    prompt = f"""\
Generate a GitHub commit message for the Photon project repo
(lumen-systems/photon).

Author: pick from the team — backend changes by bob@lumen, frontend by
carol@lumen, SRE/infra by david@lumen, leadership-led refactors by
alice@lumen.
Date: {commit_dt.isoformat()}, week {week}.{anchor_block}{revert_block}

Current project state:
{decisions_summary}

Output ONE JSON object:
{{
  "author_id": "<email>",
  "subject": "<commit subject line, 50–72 chars, imperative>",
  "body": "<commit body — 2–6 sentences, can include 'Fixes #N' or 'This reverts commit X' trailers when relevant>"
}}

Rules:
- Conventional commits style (feat:, fix:, refactor:, chore:) when natural.
- For reverts: include 'This reverts commit <SHA>.' as the first body line.
- Specific technical detail; don't be vague.
"""

    raw = backend.complete(system=GLOBAL_SYSTEM, prompt=prompt,
                           max_tokens=900)
    obj = parse_json_or_none(raw)
    if obj is None:
        raise RuntimeError(f"Failed to parse commit JSON week {week}.")

    obj.update({
        "sha": sha,
        "repo": "lumen-systems/photon",
        "committed_at": commit_dt.isoformat(),
        "committed_at_ms": to_ms(commit_dt),
        "week": week,
    })
    if reverts_sha:
        obj["reverts_sha"] = reverts_sha
    return obj


def gen_jira_event(backend: LLMBackend, *, spec: dict,
                   week: int, seq: int, event_type: str,
                   ticket_key: str,
                   parent_ticket_key: Optional[str] = None,
                   duplicate_of: Optional[str] = None,
                   decision_to_anchor: Optional[dict] = None) -> dict:
    state = state_at_week(spec["decisions"], week)
    spec_start = parse_iso(spec["project"]["start_date"])
    week_start, _ = week_to_dates(spec_start, week)
    when = week_start + dt.timedelta(days=random.uniform(0, 6))

    relations = ""
    if parent_ticket_key:
        relations += f"\nThis ticket is a child of {parent_ticket_key}. "
    if duplicate_of:
        relations += f"\nThis ticket is a duplicate of {duplicate_of}. "

    anchor_block = ""
    if decision_to_anchor:
        anchor_block = (
            f"\nThis ticket relates to the decision: "
            f"{decision_to_anchor['topic']} = "
            f"{decision_to_anchor['current_value']}.\n")

    prompt = f"""\
Generate a Jira ticket event for the Photon project (project key PHO).

Event type: {event_type}
Ticket key: {ticket_key}
Date: {when.isoformat()}, week {week}{relations}{anchor_block}

Current project state:
{chr(10).join(f"- {info['topic']}: {info['current_value']}" for info in state.values())}

Output ONE JSON object matching the event_type:

For 'create':
{{
  "author_id": "<email>",
  "title": "<ticket title>",
  "type": "Story | Bug | Task | Spike | Epic",
  "status": "Open",
  "priority": "Highest | High | Medium | Low",
  "description": "<5-12 sentence description>"
}}

For 'comment':
{{
  "author_id": "<email>",
  "comment_text": "<3-8 sentence comment, can reference parent/dup tickets explicitly>"
}}

For 'status_change':
{{
  "author_id": "<email>",
  "from_status": "<previous>",
  "to_status": "<new>",
  "comment_text": "<optional 1-2 sentence note>"
}}

Rules:
- Specific values; reference team members by name when relevant.
- For comments, sometimes reference 'PHO-N' or 'Duplicate of PHO-N' or 'Blocks PHO-N' explicitly.
"""

    raw = backend.complete(system=GLOBAL_SYSTEM, prompt=prompt,
                           max_tokens=900)
    obj = parse_json_or_none(raw)
    if obj is None:
        raise RuntimeError(f"Failed to parse Jira JSON {ticket_key} {event_type}.")

    obj.update({
        "ticket_key": ticket_key,
        "event_id": deterministic_id("jira_evt", ticket_key, str(seq)),
        "event_type": event_type,
        "occurred_at": when.isoformat(),
        "occurred_at_ms": to_ms(when),
        "week": week,
    })
    if parent_ticket_key:
        obj["parent_ticket_key"] = parent_ticket_key
    if duplicate_of:
        obj["duplicate_of"] = duplicate_of
    return obj


# ────────────────────────────────────────────────────────────────────
#  Orchestration
# ────────────────────────────────────────────────────────────────────

def select_backend(args) -> LLMBackend:
    if args.backend == "anthropic":
        return AnthropicBackend(model=args.model or "claude-sonnet-4-6")
    if args.backend == "ollama":
        return OllamaBackend(model=args.model or "qwen2.5-coder:32b")
    # Auto-select.
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return AnthropicBackend()
        except RuntimeError:
            pass
    return OllamaBackend(model=args.model or "qwen2.5-coder:32b")


def write_jsonl(path: Path, records: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, default=str) + "\n")


def main(args):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    spec = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    backend = select_backend(args)
    print(f"Backend: {type(backend).__name__} model={backend.model}",
          flush=True)

    OUT_DIR.mkdir(exist_ok=True)
    only = set(args.only.split(",")) if args.only else None

    # ---- Teams meetings ----
    if not only or "teams_meetings" in only:
        meetings: list[dict] = []
        meeting_seq = 0
        # 12 weekly sprint plannings, plus a few standups, retros, etc.
        plan_types = [
            ("sprint_planning",          range(1, 13)),
            ("standup",                  [2, 4, 6, 8, 10, 12]),
            ("incident_retrospective",   [6, 11]),
            ("design_review",            [3, 9]),
            ("exec_status_update",       [12]),
        ]
        # Don't inject contradictions in normal weeks — those are
        # established naturally by the timeline. Contradictions appear
        # in the demo conversation later.
        target = args.limit or spec["sources"]["teams_meetings"]["target_count"]
        scheduled = []
        for mtype, weeks in plan_types:
            for w in weeks:
                scheduled.append((mtype, w))
        scheduled = scheduled[:target]
        for i, (mtype, week) in enumerate(scheduled, 1):
            print(f"  [{i}/{len(scheduled)}] meeting {mtype} week {week} ...",
                  flush=True)
            meeting_seq += 1
            try:
                meetings.append(gen_teams_meeting(
                    backend, spec=spec, week=week,
                    meeting_type=mtype, meeting_seq=meeting_seq,
                    contradictions_to_inject=[],
                ))
            except RuntimeError as e:
                print(f"    skip: {e}", flush=True)
        write_jsonl(OUT_DIR / "teams_meetings.jsonl", meetings)
        print(f"  wrote {len(meetings)} meetings", flush=True)

    # ---- Teams chats ----
    if not only or "teams_chats" in only:
        chats: list[dict] = []
        target = args.limit or spec["sources"]["teams_chats"]["target_count"]
        channels = spec["sources"]["teams_chats"]["channels"]
        seq = 0
        for i in range(target):
            week = random.randint(1, 12)
            channel = random.choice(channels)
            # ~25% of messages are replies
            thread_root = (random.choice(chats[-12:])
                           if chats and random.random() < 0.25 else None)
            seq += 1
            print(f"  [{i+1}/{target}] chat #{seq} in {channel} ...",
                  flush=True)
            try:
                chats.append(gen_teams_chat(
                    backend, spec=spec, week=week,
                    channel=channel, seq=seq,
                    thread_root=thread_root,
                ))
            except RuntimeError as e:
                print(f"    skip: {e}", flush=True)
        # Sort by sent_at_ms for chronological replay.
        chats.sort(key=lambda c: c.get("sent_at_ms", 0))
        write_jsonl(OUT_DIR / "teams_chats.jsonl", chats)
        print(f"  wrote {len(chats)} chat messages", flush=True)

    # ---- Confluence pages ----
    if not only or "confluence_pages" in only:
        pages: list[dict] = []
        target = args.limit or spec["sources"]["confluence_pages"]["target_count"]
        # Anchor 1/2 of pages to specific decisions for richer content.
        page_types_pool = spec["sources"]["confluence_pages"]["page_types"]
        decisions = spec["decisions"]
        for i in range(target):
            week = random.randint(1, 12)
            page_type = random.choice(page_types_pool)
            anchor = None
            if random.random() < 0.6:
                d = random.choice(decisions)
                state = state_at_week([d], week).get(d["id"])
                if state:
                    anchor = state
            print(f"  [{i+1}/{target}] confluence {page_type} week {week} ...",
                  flush=True)
            try:
                pages.append(gen_confluence_page(
                    backend, spec=spec, week=week,
                    page_type=page_type, page_seq=i + 1,
                    revision_seq=1,
                    decision_to_anchor=anchor,
                ))
            except RuntimeError as e:
                print(f"    skip: {e}", flush=True)
        write_jsonl(OUT_DIR / "confluence_pages.jsonl", pages)
        print(f"  wrote {len(pages)} confluence pages", flush=True)

    # ---- GitHub commits ----
    if not only or "github_commits" in only:
        commits: list[dict] = []
        target = args.limit or spec["sources"]["github_commits"]["target_count"]
        decisions = spec["decisions"]
        for i in range(target):
            week = random.randint(1, 12)
            anchor = None
            if random.random() < 0.5:
                d = random.choice(decisions)
                state = state_at_week([d], week).get(d["id"])
                if state:
                    anchor = state
            # ~15% of commits are reverts of prior commits
            reverts_sha = reverts_subject = None
            if commits and random.random() < 0.15:
                target_commit = random.choice(commits[:-1])
                reverts_sha = target_commit["sha"]
                reverts_subject = target_commit["subject"]
            print(f"  [{i+1}/{target}] commit week {week} "
                  f"{'(revert)' if reverts_sha else ''} ...", flush=True)
            try:
                commits.append(gen_github_commit(
                    backend, spec=spec, week=week, seq=i + 1,
                    decision_to_anchor=anchor,
                    reverts_sha=reverts_sha,
                    reverts_subject=reverts_subject,
                ))
            except RuntimeError as e:
                print(f"    skip: {e}", flush=True)
        commits.sort(key=lambda c: c.get("committed_at_ms", 0))
        write_jsonl(OUT_DIR / "github_commits.jsonl", commits)
        print(f"  wrote {len(commits)} commits", flush=True)

    # ---- Jira tickets ----
    if not only or "jira_tickets" in only:
        events: list[dict] = []
        target = args.limit or spec["sources"]["jira_tickets"]["target_count"]
        decisions = spec["decisions"]
        # Generate a mix of create + comment + status_change events.
        ticket_seq = 0
        ticket_keys: list[str] = []
        for i in range(target):
            week = random.randint(1, 12)
            anchor = None
            if random.random() < 0.5:
                d = random.choice(decisions)
                state = state_at_week([d], week).get(d["id"])
                if state:
                    anchor = state
            if not ticket_keys or random.random() < 0.5:
                ticket_seq += 1
                tkey = f"PHO-{ticket_seq:03d}"
                ticket_keys.append(tkey)
                event_type = "create"
            else:
                tkey = random.choice(ticket_keys)
                event_type = random.choice(["comment", "comment",
                                            "status_change"])
            parent = None
            dup = None
            # Guard: ticket_keys[:-1] is empty when this is the very
            # first create; same for the comment dup filter when the
            # only ticket is the current one.
            if event_type == "create" and len(ticket_keys) > 1 and random.random() < 0.2:
                parent = random.choice(ticket_keys[:-1])
            if event_type == "comment" and random.random() < 0.15:
                dup_pool = [k for k in ticket_keys if k != tkey]
                if dup_pool:
                    dup = random.choice(dup_pool)
            print(f"  [{i+1}/{target}] jira {event_type} {tkey} week {week} ...",
                  flush=True)
            try:
                events.append(gen_jira_event(
                    backend, spec=spec, week=week, seq=i + 1,
                    event_type=event_type, ticket_key=tkey,
                    parent_ticket_key=parent,
                    duplicate_of=dup,
                    decision_to_anchor=anchor,
                ))
            except RuntimeError as e:
                print(f"    skip: {e}", flush=True)
        events.sort(key=lambda e: e.get("occurred_at_ms", 0))
        write_jsonl(OUT_DIR / "jira_tickets.jsonl", events)
        print(f"  wrote {len(events)} jira events", flush=True)

    # ---- Ground-truth labels ----
    # Just dump the planted_contradictions block from spec; ingest
    # phase will resolve to actual episode_ids and write a richer
    # ground_truth.jsonl with episode resolutions.
    write_jsonl(OUT_DIR / "ground_truth.jsonl",
                spec["planted_contradictions"])
    print(f"  wrote {len(spec['planted_contradictions'])} ground-truth entries",
          flush=True)

    # ---- Manifest ----
    manifest = {
        "generated_at": dt.datetime.now().isoformat(),
        "backend": type(backend).__name__,
        "model": getattr(backend, "model", None),
        "backend_calls": getattr(backend, "calls", 0),
        "project": spec["project"],
        "team": [t["id"] for t in spec["team"]],
        "decisions_count": len(spec["decisions"]),
        "planted_contradictions_count": len(spec["planted_contradictions"]),
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(f"\nManifest -> {OUT_DIR / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=["anthropic", "ollama", "auto"],
                    default="auto",
                    help="Generation backend. 'auto' picks anthropic if "
                         "ANTHROPIC_API_KEY is set; else ollama.")
    ap.add_argument("--model", default=None,
                    help="Override model id.")
    ap.add_argument("--only", default=None,
                    help="Comma-separated source names to regenerate "
                         "(teams_meetings, teams_chats, confluence_pages, "
                         "github_commits, jira_tickets).")
    ap.add_argument("--limit", type=int, default=None,
                    help="Cap artifacts per source for smoke-testing.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the plan without calling the backend.")
    main(ap.parse_args())
