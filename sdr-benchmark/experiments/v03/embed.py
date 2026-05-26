"""
Ollama-backed embedding wrapper for v0.3.

Uses ``mxbai-embed-large`` (1024-d) via the local Ollama daemon. In-process
LRU cache so identical strings (canonical entity names, predicates) hit
once. Batched calls via the /api/embed endpoint when possible.

History: previously nomic-embed-text:latest, but on this Ollama build it
returns identical 768-d vectors for any single-token input ("Helm",
"JWT", "PagerDuty" all collapse to one vector), causing object-side
entities to merge into a mega-entity. mxbai-embed-large produces proper
distinct embeddings on bare entity names.
"""
from __future__ import annotations

import functools
from typing import Iterable

import requests

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "mxbai-embed-large:latest"
EMB_DIM = 1024


class Embedder:
    # mxbai-embed-large is documented at 512 tokens of context.
    # Empirical probing on the kernel V1 corpus shows the actual
    # boundary is ~1900 chars for the densest commits (multibyte
    # Unicode authors + code-heavy bodies push token counts well
    # above the chars-÷-3 rule of thumb). We cap conservatively at
    # 1500 with a retry-and-halve fallback so the rare edge case
    # (heavily code-quoted body with non-ASCII text) still gets an
    # embedding rather than aborting.
    DEFAULT_MAX_CHARS = 1500

    def __init__(self, model: str = EMBED_MODEL,
                 endpoint: str = OLLAMA_URL,
                 cache_size: int = 16384,
                 timeout: float = 180.0,
                 max_chars: int = DEFAULT_MAX_CHARS):
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        self.max_chars = max_chars
        self._cached_one = functools.lru_cache(maxsize=cache_size)(
            self._embed_one_uncached
        )
        self.calls = 0
        self.cache_hits = 0
        self.truncated_calls = 0

    def _embed_one_uncached(self, text: str) -> tuple[float, ...]:
        self.calls += 1
        # Clip oversize inputs — mxbai returns HTTP 400 above its
        # context limit. We use head+tail truncation rather than a
        # plain prefix cut so long commit bodies still encode both
        # the subject (head) and any trailers (tail like
        # "This reverts commit XXX"). The trailer signal is critical
        # for kernel-style revert detection — chopping it eliminates
        # the cosine-similarity boost between a revert and its target.
        if len(text) > self.max_chars:
            self.truncated_calls += 1
            half = self.max_chars // 2
            text = text[:half] + "\n...\n" + text[-half:]
        # Retry-and-halve fallback: if the initial cap still 400s
        # (rare — multibyte Unicode + code-dense bodies), shrink the
        # input until it fits. Bounded so we never go below 256
        # chars; an empty embedding signals "couldn't fit at all"
        # to callers that catch HTTPError.
        attempt = text
        for _ in range(4):
            r = requests.post(
                f"{self.endpoint}/api/embed",
                json={"model": self.model, "input": attempt,
                      "keep_alive": "60m"},
                timeout=self.timeout,
            )
            if r.status_code == 400 and len(attempt) > 256:
                # Context overflow — shrink and retry. Log to stats
                # so it's visible in the run summary.
                self.truncated_calls += 1
                attempt = attempt[: len(attempt) // 2]
                continue
            break
        r.raise_for_status()
        data = r.json()
        emb = (data.get("embeddings") or [[]])[0]
        if not emb or len(emb) != EMB_DIM:
            raise RuntimeError(
                f"Unexpected embedding dim {len(emb) if emb else 0}; "
                f"expected {EMB_DIM}"
            )
        return tuple(emb)  # tuple so it's hashable + LRU-friendly

    def embed(self, text: str) -> list[float]:
        info = self._cached_one.cache_info()
        before_hits = info.hits
        result = self._cached_one(text or "")
        after = self._cached_one.cache_info()
        if after.hits > before_hits:
            self.cache_hits += 1
        return list(result)

    def embed_batch(self, texts: Iterable[str]) -> list[list[float]]:
        """Cache-first; misses go through embed() one at a time. The
        Ollama embed endpoint accepts a list, but we keep this serial
        for now because batch errors (mid-list failure) are messier."""
        return [self.embed(t or "") for t in texts]

    def stats(self) -> dict:
        info = self._cached_one.cache_info()
        return {
            "calls": self.calls,
            "cache_hits": info.hits,
            "cache_misses": info.misses,
            "cache_size": info.currsize,
            "truncated_calls": self.truncated_calls,
        }
