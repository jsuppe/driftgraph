"""
Multi-source domain adapter — dispatches to per-source adapters
based on the Episode's `source` metadata.

The Ingestor accepts a single `domain_adapter`. For multi-source
ingestion (Teams + Confluence + GitHub + Jira all flowing into the
same graph), we need a single adapter that picks the right
per-source one for each episode.

Usage:

    adapter = MultiSourceAdapter({
        "teams_meeting": TeamsMeetingAdapter(),
        "teams_chat": TeamsChatAdapter(),
        "confluence": ConfluenceAdapter(),
        "github_commit": KernelTrailerAdapter(),  # works on any git
        "jira_create":   JiraAdapter(),
        "jira_comment":  JiraAdapter(),
        "jira_status_change": JiraAdapter(),
    })
    ingestor = Ingestor(..., domain_adapter=adapter)
"""
from __future__ import annotations

from typing import Optional


class MultiSourceAdapter:
    name = "multi_source"

    def __init__(self, by_source: dict, default_lookup_limit: int = 10):
        self._by_source = by_source
        # The Ingestor reads .lookup_limit on the adapter; expose a
        # default value here. Per-source adapters can override.
        self.lookup_limit = default_lookup_limit

    def parse_revert_targets(self, text: str,
                             metadata: Optional[dict] = None
                             ) -> list[str]:
        if not metadata:
            return []
        # The Ingestor merges the `source` parameter into the metadata
        # view it passes here, so this lookup is reliable without the
        # caller having to remember to set it explicitly.
        source = metadata.get("source")
        sub = self._by_source.get(source)
        if sub is None:
            return []
        # Per-adapter lookup_limit applies on this call.
        try:
            self.lookup_limit = getattr(sub, "lookup_limit",
                                        self.lookup_limit)
        except Exception:
            pass
        # Per-source adapters take (text, metadata) — kernel_adapter
        # only takes text, so try both.
        try:
            return sub.parse_revert_targets(text, metadata=metadata)
        except TypeError:
            return sub.parse_revert_targets(text)
