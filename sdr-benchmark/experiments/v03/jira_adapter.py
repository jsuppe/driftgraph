"""
Jira domain adapter.

Trailer-tier signals on Jira tickets / events:

  Metadata-side (set at ingest from the event JSON):
    - parent_ticket_key  — child ticket points at parent
    - duplicate_of       — explicit dup link

  Text-side (in comment bodies and ticket descriptions):
    - "Duplicate of PHO-N", "Dup of PHO-N"
    - "Blocks PHO-N", "Blocked by PHO-N"
    - "Parent: PHO-N", "Child of PHO-N"
    - "Supersedes PHO-N", "Replaces PHO-N", "Obsoletes PHO-N"
    - "Closes PHO-N", "Resolves PHO-N", "Fixes PHO-N"

We treat all of these as *candidate predecessor* references; the
structured judge decides whether the relationship is supersession.
For "Closes" / "Fixes" specifically, the relationship is more "this
event makes that ticket no-longer-active" rather than strict
supersession; the judge can still find that useful context.

Source-id convention used by the synthetic ingest harness:
    jira:<ticket_key>:<event_id>

Cross-ticket references match by ticket-key prefix, which catches
any event for that ticket.
"""
from __future__ import annotations

import re
from typing import Optional

# Project keys are 2–5 uppercase letters + dash + digits.
_TICKET_KEY = r"[A-Z]{2,5}-\d+"

_PATTERNS = [
    re.compile(rf"\bDuplicate(?:\s+of)?\s+({_TICKET_KEY})\b",
               re.IGNORECASE),
    re.compile(rf"\bDup(?:\s+of)?\s+({_TICKET_KEY})\b",
               re.IGNORECASE),
    re.compile(rf"\bBlock(?:s|ed\s+by)?\s+({_TICKET_KEY})\b",
               re.IGNORECASE),
    re.compile(rf"\bParent(?:\s*:)?\s+({_TICKET_KEY})\b",
               re.IGNORECASE),
    re.compile(rf"\bChild\s+of\s+({_TICKET_KEY})\b",
               re.IGNORECASE),
    re.compile(rf"\b(?:Supersedes|Replaces|Obsoletes)\s+({_TICKET_KEY})\b",
               re.IGNORECASE),
    re.compile(rf"\b(?:Closes|Resolves|Fixes)\s+({_TICKET_KEY})\b",
               re.IGNORECASE),
]


class JiraAdapter:
    name = "jira"

    def __init__(self, *, lookup_limit: int = 10):
        self.lookup_limit = lookup_limit

    def parse_revert_targets(self, text: str,
                             metadata: Optional[dict] = None
                             ) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()

        # Metadata-side references (cleanest, most reliable).
        if metadata:
            for key in ("parent_ticket_key", "duplicate_of"):
                v = metadata.get(key)
                if v and isinstance(v, str):
                    prefix = f"jira:{v.upper()}"
                    if prefix not in seen:
                        seen.add(prefix)
                        out.append(prefix)

        # Text-side patterns.
        for pat in _PATTERNS:
            for m in pat.finditer(text or ""):
                k = m.group(1).upper()
                prefix = f"jira:{k}"
                if prefix not in seen:
                    seen.add(prefix)
                    out.append(prefix)

        return out
