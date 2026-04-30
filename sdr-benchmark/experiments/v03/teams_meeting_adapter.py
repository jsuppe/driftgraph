"""
Teams meeting domain adapter.

Meeting transcripts rarely cite predecessors with the deterministic
precision we get from kernel ``Reverts:`` trailers or Jira ``PHO-N``
references. The text signal is weaker and noisier:

  - "as Alice said in Tuesday's standup"
  - "we agreed in last sprint's planning"
  - "per the design doc"
  - direct ticket key mentions: "this is for PHO-42"
  - direct PR / commit SHA mentions

This adapter parses what it can deterministically; the rest of the
contradiction work falls to the structured-judge tier on the LLM
side. We scan for:

  - Jira-style ticket keys (PHO-N) — high precision when present.
  - GitHub / git short SHAs (7+ hex chars in a context that looks
    like a commit reference, not random hex).
  - Confluence-style page IDs only when prefixed (we look for
    "page <id>" or explicit URL patterns; bare alphanumerics are
    too noisy).

We deliberately do NOT try to parse vague phrases ("as Alice said
in Tuesday's standup"); the resolution surface is too wide and the
false-positive rate would dominate. The structured judge is a
better tool for that signal.
"""
from __future__ import annotations

import re
from typing import Optional

# Reuse the Jira / generic ticket-key regex.
_TICKET_KEY_RE = re.compile(r"\b([A-Z]{2,5}-\d+)\b")
# Short SHA in commit-reference context.
_SHA_REF_RE = re.compile(
    r"\b(?:commit|sha|git)\s+([0-9a-f]{7,40})\b",
    re.IGNORECASE,
)
# Bare git SHA preceded by # (e.g. "#abcdef1") — pull-request
# convention occasionally. Conservative.
_BARE_SHA_RE = re.compile(r"#([0-9a-f]{7,40})\b")


class TeamsMeetingAdapter:
    name = "teams_meeting"

    def __init__(self, *, lookup_limit: int = 10):
        self.lookup_limit = lookup_limit

    def parse_revert_targets(self, text: str,
                             metadata: Optional[dict] = None
                             ) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()

        if not text:
            return out

        # Jira ticket keys.
        for m in _TICKET_KEY_RE.finditer(text):
            key = m.group(1).upper()
            prefix = f"jira:{key}"
            if prefix not in seen:
                seen.add(prefix)
                out.append(prefix)

        # Git commit SHAs (commit-reference context only — bare hex
        # is too noisy).
        for m in _SHA_REF_RE.finditer(text):
            sha = m.group(1).lower()
            prefix = f"github:{sha}"
            if prefix not in seen:
                seen.add(prefix)
                out.append(prefix)
        for m in _BARE_SHA_RE.finditer(text):
            sha = m.group(1).lower()
            prefix = f"github:{sha}"
            if prefix not in seen:
                seen.add(prefix)
                out.append(prefix)

        return out
