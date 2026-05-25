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
    # mxbai-embed-large is documented at 512 tokens of context. In
    # practice ~3200 ASCII chars fit safely; we cap conservatively at
    # 2500 chars so multi-byte unicode and tokens that count as >1 char
    # don't push us over. Inputs longer than this get truncated before
    # the API call (callers can override per-instance via max_chars=).
    DEFAULT_MAX_CHARS = 2500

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
        # context limit. Tracked separately so callers can monitor
        # truncation rate (high rates suggest a model swap is in
        # order, e.g. to a long-context embedder).
        if len(text) > self.max_chars:
            self.truncated_calls += 1
            text = text[:self.max_chars]
        r = requests.post(
            f"{self.endpoint}/api/embed",
            json={"model": self.model, "input": text,
                  "keep_alive": "60m"},
            timeout=self.timeout,
        )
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
