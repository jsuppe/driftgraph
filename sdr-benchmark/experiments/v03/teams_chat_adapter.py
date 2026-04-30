"""
Teams chat domain adapter.

For Microsoft Teams chat messages, the explicit predecessor signal
is the `reply_to_id` field on the metadata: a reply message has a
direct pointer to the message it replies to, in the same channel.
This is a tier-1 (deterministic, 100% precision) supersession
candidate when the reply contradicts the parent.

Note: not every reply is a contradiction — most aren't. The
SUPERSEDES_EP edge from a reply to its parent is fired only when
the structured judge later confirms the reply *contradicts* the
parent (the judge runs after the trailer adapter resolves
candidates). This adapter just surfaces the candidates; the judge
decides.

Source-id convention used by the synthetic ingest harness:
    teams_chat:<channel>:<message_id>

So this adapter constructs that exact format from the metadata
fields. The Ingestor's lookup is a STARTS WITH match, so any prior
episode with a matching source_id surfaces.
"""
from __future__ import annotations

from typing import Optional


class TeamsChatAdapter:
    name = "teams_chat"

    def __init__(self, *, lookup_limit: int = 5):
        self.lookup_limit = lookup_limit

    def parse_revert_targets(self, text: str,
                             metadata: Optional[dict] = None
                             ) -> list[str]:
        """Return source-id prefixes for any prior episodes this chat
        message references via reply_to_id.

        We don't parse anything from the text body for chats — all
        chat references in the synthetic corpus live in the
        message metadata, which is where Teams' actual API exposes
        them too. Text-level "as Alice said earlier" parsing
        belongs in the meeting adapter (different signal shape)."""
        if not metadata:
            return []
        out: list[str] = []
        reply_to = metadata.get("reply_to_id")
        channel = metadata.get("channel")
        if reply_to and channel:
            out.append(f"teams_chat:{channel}:{reply_to}")
        # Also accept thread_root_id as a (weaker) signal when the
        # message is several replies deep — climbing back to the
        # thread root surfaces context the judge can use.
        thread_root = metadata.get("thread_root_id")
        if (thread_root and channel and thread_root != reply_to):
            out.append(f"teams_chat:{channel}:{thread_root}")
        return out
