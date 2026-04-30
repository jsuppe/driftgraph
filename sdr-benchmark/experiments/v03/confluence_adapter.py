"""
Confluence domain adapter.

Two trailer-tier signals on Confluence pages:

  1. ``parent_revision_id`` (from metadata) — every revision after
     the first has a direct pointer to its predecessor. This is the
     dominant signal: a page revision N+1 supersedes the prior
     revision N when the new content materially differs.

  2. Inline ``Supersedes: <page_id>`` or ``Obsoletes: <page_id>``
     macros in the body text — Confluence convention for cross-page
     supersession (one RFC obsoletes another, one runbook replaces
     a deprecated one). These are explicit author intent.

Source-id convention used by the synthetic ingest harness:
    confluence:<page_id>:rev:<revision_id>

For revision-chain references the prefix would be the full
revision id; for cross-page references we use just the page id
prefix (which matches all revisions of that page).
"""
from __future__ import annotations

import re
from typing import Optional

# "Supersedes: PAGE-ID" or "Obsoletes: PAGE-ID" — flexible spacing,
# case-insensitive. PAGE-ID is alphanumeric + dashes/underscores.
_SUPERSEDES_RE = re.compile(
    r"\b(?:Supersedes|Obsoletes|Replaces):\s*([A-Za-z0-9_\-]+)\b",
    re.IGNORECASE,
)


class ConfluenceAdapter:
    name = "confluence"

    def __init__(self, *, lookup_limit: int = 10):
        self.lookup_limit = lookup_limit

    def parse_revert_targets(self, text: str,
                             metadata: Optional[dict] = None
                             ) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()

        # Tier 1A — direct parent revision (revision-chain).
        if metadata:
            parent_rev = metadata.get("parent_revision_id")
            page_id = metadata.get("page_id")
            if parent_rev and page_id:
                prefix = f"confluence:{page_id}:rev:{parent_rev}"
                if prefix not in seen:
                    seen.add(prefix)
                    out.append(prefix)

        # Tier 1B — inline 'Supersedes:' or 'Obsoletes:' macros
        # (cross-page references; match by page-id prefix so any
        # revision of that page is a candidate).
        for m in _SUPERSEDES_RE.finditer(text or ""):
            ref = m.group(1)
            prefix = f"confluence:{ref}"
            if prefix not in seen:
                seen.add(prefix)
                out.append(prefix)

        return out
