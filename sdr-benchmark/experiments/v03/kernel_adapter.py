"""
Kernel-domain adapter for v0.4 H2.

Linux kernel commit messages cite the SHA of the commit they revert in
the body, in one of two stable formats:

    This reverts commit 02b682d54598f61cbb7dbb14d98ec1801112b878.
    Reverts: 02b682d54598 ("wifi: iwlegacy: do not skip frames with bad FCS")

This adapter parses those trailers and resolves them to existing
``Episode`` nodes by ``source_id`` prefix match. When a match is found,
the Ingestor fires a ``SUPERSEDES_EP`` edge labelled
``decided_by="trailer"`` *before* the LLM gate runs — bypassing the
judge entirely on cases where the kernel itself has labelled the
relationship explicitly.

Caveat: this is kernel-specific. It does NOT generalize to Loom-style
requirements drift, agent-memory dialogue, or any non-code-versioned
domain. v0.3 supports per-domain adapters via the
``domain_adapter`` slot on ``Ingestor``.
"""
from __future__ import annotations

import re

# 7+ hex chars at the start of a SHA prefix.
_SHA_RE = re.compile(r"\b([0-9a-f]{7,40})\b")

# "This reverts commit XXX" — the canonical kernel trailer.
_REVERT_LINE_RE = re.compile(
    r"^\s*This reverts commit\s+([0-9a-f]{7,40})",
    re.IGNORECASE | re.MULTILINE,
)

# "Reverts: XXX (...)" — alternate form sometimes used.
_REVERTS_TRAILER_RE = re.compile(
    r"^\s*Reverts:\s*([0-9a-f]{7,40})",
    re.IGNORECASE | re.MULTILINE,
)

# 'Revert <sha> ("subject")' — inline form, used by some net-next
# revert series (e.g. "Revert 6916e461e793 (\"net: phy: Introduce
# …\")"). Distinct from the line-start "Revert <subject>" header that
# precedes a "This reverts commit X." trailer; this form has the SHA
# inline after "Revert" with no quotes around it, followed by a
# parenthesized subject. Without this, multi-target reverts that use
# the inline-SHA format produce 0 parsed trailers — the same
# observation that gave the V1 eval its residual ~5-pair recall gap
# (see sdr-docs/16-ROADMAP.md "Substrate migration").
_REVERT_INLINE_SHA_RE = re.compile(
    r"^\s*Revert\s+([0-9a-f]{7,40})\s+\(",
    re.IGNORECASE | re.MULTILINE,
)

# Heuristic for "Fixes: XXX (...)" — NOT a supersession; we explicitly
# do NOT use Fixes trailers as supersession signals because a fix
# typically updates rather than reverts.
_FIXES_TRAILER_RE = re.compile(
    r"^\s*Fixes:\s*([0-9a-f]{7,40})",
    re.IGNORECASE | re.MULTILINE,
)


class KernelTrailerAdapter:
    """Domain adapter for Linux-kernel-style commit messages.

    Public surface:
        parse_revert_targets(text) -> list[str]   # SHA prefixes
        resolve_via_neo4j(sess, episode_id, prefixes, limit=20)
            -> list[dict]   # matching prior episodes
    """

    name = "kernel_trailer"

    def __init__(self, *, min_prefix_len: int = 7,
                 lookup_limit: int = 20):
        self.min_prefix_len = min_prefix_len
        self.lookup_limit = lookup_limit

    def parse_revert_targets(self, text: str) -> list[str]:
        """Return a list of SHA prefixes this episode says it reverts."""
        if not text:
            return []
        seen: set[str] = set()
        out: list[str] = []
        for m in _REVERT_LINE_RE.finditer(text):
            sha = m.group(1).lower()
            if len(sha) >= self.min_prefix_len and sha not in seen:
                seen.add(sha)
                out.append(sha)
        for m in _REVERTS_TRAILER_RE.finditer(text):
            sha = m.group(1).lower()
            if len(sha) >= self.min_prefix_len and sha not in seen:
                seen.add(sha)
                out.append(sha)
        for m in _REVERT_INLINE_SHA_RE.finditer(text):
            sha = m.group(1).lower()
            if len(sha) >= self.min_prefix_len and sha not in seen:
                seen.add(sha)
                out.append(sha)
        return out
