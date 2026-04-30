"""
LLM backend abstraction for swappable judge / extractor models.

Two backends:
  * OllamaBackend — local, free, default for the prototype.
  * AnthropicBackend — cloud (Claude Haiku / Sonnet / Opus), drop-in
    swap when latency or precision needs the lift.

Both implement the same `complete(...)` surface. Anthropic adds an
optional prompt-caching pathway (system-prompt cache + per-extract
cache) that drops repeat-call latency from ~700ms to ~150–300ms;
we plumb cache_control through optionally so callers that don't
care still get the simple shape.

Used by:
  * `experiments/v03/structured_judge.py` (the hot-path judge in
    the meeting/chat agent prototype).
  * `experiments/v03/synthetic/generate_corpus.py` (offline data
    generation; uses its own copy today, will migrate later).
  * Future Phase-F Opus follow-up reasoning.

Backwards-compatible with the existing `StructuredJudge._call` API:
both backends return a single string of generated text; structured-
output parsing happens at the caller.
"""
from __future__ import annotations

import os
from typing import Optional, Protocol


# ────────────────────────────────────────────────────────────────────
#  Protocol
# ────────────────────────────────────────────────────────────────────

class LLMBackend(Protocol):
    """Minimal common surface across local + cloud backends."""

    name: str
    model: str

    def complete(self, *, system: str, prompt: str,
                 max_tokens: int = 256,
                 temperature: float = 0.0,
                 cache_system: bool = False) -> str:
        """Return a single text completion string. May be empty on
        timeout / error — the caller decides how to handle that.

        ``cache_system=True`` is a hint to caching-aware backends
        (currently Anthropic) that the system prompt is stable across
        calls and should be cached. Other backends ignore it.
        """
        ...


# ────────────────────────────────────────────────────────────────────
#  OllamaBackend (local)
# ────────────────────────────────────────────────────────────────────

class OllamaBackend:
    name = "ollama"

    def __init__(self, model: str = "llama3.1:8b",
                 endpoint: str = "http://localhost:11434",
                 timeout: float = 60.0,
                 keep_alive: str = "30m"):
        # Lazy: don't import requests at module load time.
        import requests  # noqa: F401
        self._requests = __import__("requests")
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        self.keep_alive = keep_alive
        self.calls = 0
        self.errors = 0

    def complete(self, *, system: str, prompt: str,
                 max_tokens: int = 256,
                 temperature: float = 0.0,
                 cache_system: bool = False) -> str:
        # Ollama doesn't have prompt caching at the API level; the
        # local model is just always loaded. cache_system is a no-op.
        self.calls += 1
        full = f"{system}\n\n{prompt}" if system else prompt
        try:
            r = self._requests.post(
                f"{self.endpoint}/api/generate",
                json={
                    "model": self.model,
                    "prompt": full,
                    "stream": False,
                    "keep_alive": self.keep_alive,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens,
                    },
                },
                timeout=self.timeout,
            )
            r.raise_for_status()
            return (r.json().get("response") or "").strip()
        except Exception:
            self.errors += 1
            return ""


# ────────────────────────────────────────────────────────────────────
#  AnthropicBackend (cloud — Haiku / Sonnet / Opus)
# ────────────────────────────────────────────────────────────────────

class AnthropicBackend:
    """Anthropic API backend. Lazily imports `anthropic`; raises a
    clear error if the SDK isn't installed or ANTHROPIC_API_KEY isn't
    set, so callers can fall back gracefully."""

    name = "anthropic"

    def __init__(self, model: str = "claude-haiku-4-5",
                 timeout: float = 30.0,
                 max_retries: int = 2):
        try:
            import anthropic  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "AnthropicBackend requires `anthropic` package. "
                "pip install anthropic"
            ) from e
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError(
                "ANTHROPIC_API_KEY not set. Either set it or pick a "
                "different backend (e.g. OllamaBackend).")
        self._anthropic = __import__("anthropic")
        self._client = self._anthropic.Anthropic(
            timeout=timeout, max_retries=max_retries)
        self.model = model
        self.calls = 0
        self.errors = 0
        # Bookkeeping for cost monitoring; per-call usage is in the
        # response object so we can sum it up if callers care.
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cache_read_tokens = 0
        self.total_cache_creation_tokens = 0

    def complete(self, *, system: str, prompt: str,
                 max_tokens: int = 256,
                 temperature: float = 0.0,
                 cache_system: bool = False) -> str:
        self.calls += 1
        try:
            # Build system param; if caching requested, mark the
            # system prompt with cache_control. The first call will
            # populate the cache; subsequent calls within ~5min hit
            # at ~10x cheaper + lower latency.
            if cache_system and system:
                system_param = [{
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},
                }]
            else:
                system_param = system

            resp = self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system_param,
                messages=[{"role": "user", "content": prompt}],
            )

            # Bookkeeping.
            usage = getattr(resp, "usage", None)
            if usage:
                self.total_input_tokens += getattr(usage, "input_tokens", 0)
                self.total_output_tokens += getattr(usage, "output_tokens", 0)
                self.total_cache_read_tokens += getattr(
                    usage, "cache_read_input_tokens", 0) or 0
                self.total_cache_creation_tokens += getattr(
                    usage, "cache_creation_input_tokens", 0) or 0

            return "".join(
                b.text for b in resp.content
                if getattr(b, "type", "text") == "text"
            ).strip()
        except Exception:
            self.errors += 1
            return ""


# ────────────────────────────────────────────────────────────────────
#  Auto-select factory
# ────────────────────────────────────────────────────────────────────

def auto_backend(*,
                 prefer: str = "auto",
                 ollama_model: str = "llama3.1:8b",
                 anthropic_model: str = "claude-haiku-4-5"
                 ) -> LLMBackend:
    """Pick a backend.

    ``prefer="anthropic"`` — use Anthropic; raise if unavailable.
    ``prefer="ollama"`` — use Ollama, regardless of API-key state.
    ``prefer="auto"`` (default) — Anthropic if API key set AND SDK
    installed; otherwise Ollama. Lets the same code run unchanged in
    local-prototype and cloud-demo environments.
    """
    prefer = (prefer or "auto").lower()
    if prefer == "anthropic":
        return AnthropicBackend(model=anthropic_model)
    if prefer == "ollama":
        return OllamaBackend(model=ollama_model)
    # auto
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return AnthropicBackend(model=anthropic_model)
        except RuntimeError:
            pass
    return OllamaBackend(model=ollama_model)
