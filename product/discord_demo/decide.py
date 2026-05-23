"""
Phase 8 — chat-to-spec promotion (`/decide`).

Turns a chat decision into an ADR (Architecture Decision Record) PR
against the project's GitHub repo. The bot doesn't merge — it only
opens a PR. Human review on GitHub is the actual gate.

Why ADRs and not a single growing file:
  * Each ADR ingests as one episode (matches our H2-chunk model).
  * Standard pattern (see Michael Nygard's ADR template).
  * `status: proposed | accepted | superseded-by NNNN | rejected`
    pairs naturally with Driftgraph's SUPERSEDES semantics — when
    one ADR supersedes another, that's literally a new ADR with
    `status: accepted` and old ADR flipped to `status: superseded-by N`.

This module uses ``gh api`` so we don't need a local clone of the
target repo. All file operations happen as commits on a freshly
created branch.

See docs/roadmap.md Phase 8.
"""
from __future__ import annotations

import json
import logging
import re
import subprocess
import time
from base64 import b64encode
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable, Optional

import requests


log = logging.getLogger("driftgraph.decide")


# ────────────────────────────────────────────────────────────────────
#  Errors + result types
# ────────────────────────────────────────────────────────────────────


class DecideError(Exception):
    """Raised when the decide flow fails. The message is meant to be
    user-facing (gets posted back into Discord)."""


@dataclass
class DecideResult:
    pr_url: str
    pr_number: int
    branch: str
    adr_path: str
    adr_number: int
    summary: str  # discussion-log summary used in the ADR


# ────────────────────────────────────────────────────────────────────
#  GitHub helpers (via `gh api`)
# ────────────────────────────────────────────────────────────────────


def _gh_api(args: list[str], *, input_text: Optional[str] = None) -> dict:
    """Run ``gh api ARGS`` and parse the JSON response. ``input_text``
    is piped to stdin when set (used for `gh api --input -` flows)."""
    cmd = ["gh", "api"] + args
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        input=input_text,
        check=False,
    )
    if proc.returncode != 0:
        raise DecideError(
            f"gh api failed (exit {proc.returncode}): "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    out = proc.stdout.strip()
    if not out:
        return {}
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        raise DecideError(f"gh api returned non-JSON: {out[:200]}")


def _list_existing_adrs(repo: str) -> list[str]:
    """Return list of filenames under ``docs/decisions/``. Returns []
    if the directory doesn't exist yet (404 from gh)."""
    cmd = ["gh", "api", f"repos/{repo}/contents/docs/decisions"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        # Most likely a 404 — directory doesn't exist yet. That's fine
        # for the very first decide call. Anything else surfaces.
        if "404" in (proc.stderr or "") or "Not Found" in (proc.stderr or ""):
            return []
        # Permission errors / network errors / auth errors should fail
        # loudly so the user knows their PR didn't open.
        raise DecideError(
            f"gh api list decisions failed: "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    try:
        items = json.loads(proc.stdout)
    except json.JSONDecodeError:
        raise DecideError("gh api returned non-JSON listing decisions/")
    return [it["name"] for it in items if isinstance(it, dict)]


_ADR_NUM_RE = re.compile(r"^(\d{4})-")


def _next_adr_number(filenames: Iterable[str]) -> int:
    """First unused 4-digit ADR number, starting at 1."""
    used = set()
    for f in filenames:
        m = _ADR_NUM_RE.match(f)
        if m:
            used.add(int(m.group(1)))
    n = 1
    while n in used:
        n += 1
    return n


def _slugify(text: str, *, max_len: int = 60) -> str:
    """Kebab-case slug from a free-form title. Strips punctuation,
    collapses whitespace, lowercase, max_len chars."""
    s = text.lower().strip()
    s = re.sub(r"[^\w\s-]", "", s, flags=re.UNICODE)
    s = re.sub(r"\s+", "-", s)
    s = re.sub(r"-+", "-", s).strip("-")
    return s[:max_len].rstrip("-") or "untitled"


# ────────────────────────────────────────────────────────────────────
#  Discussion-log summarization
# ────────────────────────────────────────────────────────────────────


SUMMARY_PROMPT = """You are summarizing a Discord conversation that led to a project decision. Below are the last few turns of chat. Output 3 short bullet points capturing what was discussed — the questions raised, the alternatives considered, and the reasoning. No more than 3 bullets, no more than 25 words per bullet.

Plain text. No leading text. Each bullet starts with `- `.

CONVERSATION:
{turns}

OUTPUT (3 bullets):"""


def summarize_turns(
    turns: list[str],
    *,
    model: str = "llama3.1:8b",
    endpoint: str = "http://localhost:11434",
    timeout_s: int = 60,
) -> str:
    """LLM summary of a conversation tail. Returns 3 bullet lines.
    Falls back to verbatim turns (truncated) on failure — the ADR
    still gets *something* in its discussion-log section."""
    if not turns:
        return "_(no prior conversation context captured)_"
    formatted = "\n".join(f"- {t.strip()[:280]}" for t in turns if t.strip())
    if not formatted:
        return "_(no prior conversation context captured)_"
    try:
        r = requests.post(
            f"{endpoint.rstrip('/')}/api/generate",
            json={
                "model": model,
                "prompt": SUMMARY_PROMPT.format(turns=formatted),
                "stream": False,
                "options": {"temperature": 0.2, "num_predict": 220},
            },
            timeout=timeout_s,
        )
        r.raise_for_status()
        text = (r.json().get("response") or "").strip()
        # Trust but trim: keep only the first 3 bullet lines.
        bullets = [
            ln for ln in text.splitlines() if ln.strip().startswith("-")
        ][:3]
        if not bullets:
            raise ValueError("model returned no bullets")
        return "\n".join(bullets)
    except Exception:
        log.exception("decide: summarization failed; falling back to "
                      "verbatim turns")
        return formatted[:1200]


# ────────────────────────────────────────────────────────────────────
#  ADR template
# ────────────────────────────────────────────────────────────────────


ADR_TEMPLATE = """---
status: proposed
date: {date}
proposer: {proposer}
proposer_id: {proposer_id}
discord_url: {discord_url}{supersedes_field}
---

# {number}. {title}

## Decision

{decision_oneliner}

## Rationale

{rationale}{supersedes_section}{conflicts_section}

## Discussion log

Summary of the conversation in {channel} that led to this decision:

{summary}

## Status history

- {date} — proposed via `/decide` in {channel} by **{proposer}**.{supersedes_history}
"""


def build_adr_markdown(
    *,
    number: int,
    title: str,
    rationale: str,
    proposer: str,
    proposer_id: int,
    discord_url: str,
    channel: str,
    summary: str,
    date: str,
    supersede_adr_number: int = 0,
    conflict_summary: str = "",
) -> str:
    """Compose the ADR file body. Title becomes the H1; rationale
    fills the Rationale section; summary fills Discussion log.

    When ``supersede_adr_number > 0``, adds a ``supersedes:`` field
    to the frontmatter, a ``## Supersedes`` body section, and an
    extra status-history line. When ``conflict_summary`` is set
    (typically because the proposer used `/decide supersede:N` to
    override a Driftgraph-detected conflict), it's rendered as a
    ``## Conflicts overridden`` section so reviewers see what the
    proposer was aware of."""
    decision_oneliner = title.strip().rstrip(".")
    if supersede_adr_number > 0:
        supersede_str = f"{supersede_adr_number:04d}"
        supersedes_field = f"\nsupersedes: {supersede_str}"
        supersedes_section = (
            f"\n\n## Supersedes\n\nThis ADR explicitly supersedes "
            f"ADR #{supersede_str}. On merge, the prior ADR's "
            f"`status` should be flipped from `accepted` to "
            f"`superseded-by {number:04d}`."
        )
        supersedes_history = (
            f"\n- {date} — explicitly supersedes "
            f"ADR #{supersede_str} (proposer override)."
        )
    else:
        supersedes_field = ""
        supersedes_section = ""
        supersedes_history = ""
    if conflict_summary.strip():
        conflicts_section = (
            "\n\n## Conflicts overridden\n\n"
            "Driftgraph detected the following conflicts with prior "
            "live claims when this decision was proposed. The proposer "
            "knowingly overrode them via `/decide supersede:`:\n\n"
            f"{conflict_summary.strip()}"
        )
    else:
        conflicts_section = ""
    return ADR_TEMPLATE.format(
        number=f"{number:04d}",
        title=title.strip(),
        decision_oneliner=decision_oneliner,
        rationale=rationale.strip(),
        proposer=proposer,
        proposer_id=proposer_id,
        discord_url=discord_url,
        channel=channel,
        summary=summary,
        date=date,
        supersedes_field=supersedes_field,
        supersedes_section=supersedes_section,
        conflicts_section=conflicts_section,
        supersedes_history=supersedes_history,
    )


# ────────────────────────────────────────────────────────────────────
#  Top-level: open the PR
# ────────────────────────────────────────────────────────────────────


def open_decide_pr(
    *,
    repo: str,
    title: str,
    rationale: str,
    proposer_username: str,
    proposer_user_id: int,
    discord_jump_url: str,
    channel_name: str,
    discussion_summary: str,
    base_branch: str = "main",
    supersede_adr_number: int = 0,
    conflict_summary: str = "",
) -> DecideResult:
    """Create an ADR file on a fresh branch in ``repo`` and open a PR
    targeting ``base_branch``. Returns the resulting URL.

    Raises ``DecideError`` on any failure (gh auth missing, repo
    inaccessible, branch already exists, etc.). The error message is
    user-safe to surface in Discord."""

    # 1. Resolve next ADR number.
    existing = _list_existing_adrs(repo)
    n = _next_adr_number(existing)
    slug = _slugify(title)
    adr_path = f"docs/decisions/{n:04d}-{slug}.md"

    # 2. Build file content.
    date_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    body = build_adr_markdown(
        number=n,
        title=title,
        rationale=rationale,
        proposer=proposer_username,
        proposer_id=proposer_user_id,
        discord_url=discord_jump_url,
        channel=f"#{channel_name}",
        summary=discussion_summary,
        date=date_iso,
        supersede_adr_number=supersede_adr_number,
        conflict_summary=conflict_summary,
    )
    content_b64 = b64encode(body.encode("utf-8")).decode("ascii")

    # 3. Get base branch SHA.
    base_ref = _gh_api([f"repos/{repo}/git/ref/heads/{base_branch}"])
    base_sha = (base_ref.get("object") or {}).get("sha")
    if not base_sha:
        raise DecideError(f"could not resolve {base_branch} SHA for {repo}")

    # 4. Create the branch. Branch name includes timestamp so retries
    # don't collide if the user runs /decide twice with the same title.
    ts = int(time.time())
    branch = f"auto/decide-{n:04d}-{slug}-{ts}"
    try:
        _gh_api([
            f"repos/{repo}/git/refs",
            "--method", "POST",
            "-f", f"ref=refs/heads/{branch}",
            "-f", f"sha={base_sha}",
        ])
    except DecideError as exc:
        raise DecideError(f"branch creation failed: {exc}")

    # 5. PUT the ADR file. This creates a single commit on the branch.
    try:
        _gh_api([
            f"repos/{repo}/contents/{adr_path}",
            "--method", "PUT",
            "-f", f"message=Add ADR {n:04d}: {title}",
            "-f", f"branch={branch}",
            "-f", f"content={content_b64}",
        ])
    except DecideError as exc:
        raise DecideError(f"ADR commit failed: {exc}")

    # 6. Open the PR.
    pr_body_parts = [
        f"## What\n\nProposed ADR #{n:04d}: **{title}**\n",
        (f"Opened by `/decide` in `#{channel_name}` by "
         f"**{proposer_username}**.\n"),
        f"## Rationale\n\n{rationale}\n",
    ]
    if supersede_adr_number > 0:
        pr_body_parts.append(
            f"## Supersedes\n\nExplicitly supersedes ADR "
            f"#{supersede_adr_number:04d}. The proposer flagged this "
            f"as a knowing override at `/decide` time. On merge, flip "
            f"the prior ADR's `status` to "
            f"`superseded-by {n:04d}`.\n"
        )
    if conflict_summary.strip():
        pr_body_parts.append(
            f"## Conflicts overridden\n\n"
            f"At `/decide` time Driftgraph flagged the following "
            f"conflicts with prior live claims. The proposer used "
            f"`/decide supersede:` to acknowledge and override:\n\n"
            f"{conflict_summary.strip()}\n"
        )
    pr_body_parts.extend([
        f"## Discussion log\n\n{discussion_summary}\n",
        (f"## Provenance\n\n"
         f"- Original message: {discord_jump_url}\n"
         f"- Discord user id: `{proposer_user_id}`\n"
         f"- ADR file: `{adr_path}`\n"),
        ("---\n\n**This PR was opened automatically by Caspar "
         "(Driftgraph chat-to-spec).** Status is `proposed` — flip to "
         "`accepted` in the ADR frontmatter when you merge."),
    ])
    pr_body = "\n".join(pr_body_parts)
    if supersede_adr_number > 0:
        pr_title = (f"ADR {n:04d}: {title} "
                    f"(supersedes ADR {supersede_adr_number:04d})")
    else:
        pr_title = f"ADR {n:04d}: {title}"
    try:
        pr = _gh_api([
            f"repos/{repo}/pulls",
            "--method", "POST",
            "-f", f"title={pr_title}",
            "-f", f"head={branch}",
            "-f", f"base={base_branch}",
            "-f", f"body={pr_body}",
        ])
    except DecideError as exc:
        raise DecideError(f"PR creation failed: {exc}")

    pr_url = pr.get("html_url") or ""
    pr_number = int(pr.get("number") or 0)
    if not pr_url:
        raise DecideError("PR created but gh api returned no html_url")

    return DecideResult(
        pr_url=pr_url,
        pr_number=pr_number,
        branch=branch,
        adr_path=adr_path,
        adr_number=n,
        summary=discussion_summary,
    )
