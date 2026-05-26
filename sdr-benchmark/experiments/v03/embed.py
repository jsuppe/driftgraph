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

# 2026-05-26: hybrid embedder. The V1 kernel-revert eval dropped from
# 92.9% to 50.0% per-pair correct after a substrate-migration-era
# embedder switch to nomic-embed-text (chosen for its 8K context).
# A calibration probe (probe_entity_tau.py) confirmed nomic returns
# cosine=1.0 between unrelated short tokens ("RSS"/"RPS", "TCP"/"UDP"),
# so it cannot do entity resolution at the threshold mxbai was tuned
# for. Hybrid solution per the embed.py docstring's pre-existing
# fallback plan:
#   - episode text (and edge rationales): nomic-embed-text — needs
#     the 8K-token context for long commit bodies.
#   - entity / predicate / claim-subject canonicalization: mxbai-
#     embed-large — short text, must separate same/different.
EPISODE_EMBED_MODEL = "nomic-embed-text:latest"
EPISODE_EMB_DIM = 768

ENTITY_EMBED_MODEL = "mxbai-embed-large:latest"
ENTITY_EMB_DIM = 1024

# Back-compat aliases. Callers that don't care which side they're on
# (e.g. sdr_gate, which sees only episode embeddings) keep using these.
EMBED_MODEL = EPISODE_EMBED_MODEL
EMB_DIM = EPISODE_EMB_DIM


class Embedder:
    # nomic-embed-text supports 8K-token context (~30k chars). We
    # cap at 6000 chars to stay well below the boundary even for
    # multibyte-Unicode-heavy bodies. commit_text() trims commit
    # bodies to 4000 chars at the source so we typically never
    # hit this cap; it's defence in depth.
    DEFAULT_MAX_CHARS = 6000

    def __init__(self, model: str = EMBED_MODEL,
                 endpoint: str = OLLAMA_URL,
                 cache_size: int = 16384,
                 timeout: float = 180.0,
                 max_chars: int = DEFAULT_MAX_CHARS,
                 expected_dim: int | None = None):
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        self.max_chars = max_chars
        # Learned on first successful call when not explicitly passed.
        # Keeping the check soft (rather than tied to a module-level
        # constant) is what makes the hybrid embedder possible — each
        # Embedder instance discovers its own model's dim.
        self.expected_dim = expected_dim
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
        if not emb:
            raise RuntimeError(
                f"Empty embedding from model {self.model!r}"
            )
        if self.expected_dim is None:
            self.expected_dim = len(emb)
        elif len(emb) != self.expected_dim:
            raise RuntimeError(
                f"Embedding dim drift on model {self.model!r}: "
                f"got {len(emb)}, expected {self.expected_dim}"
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
