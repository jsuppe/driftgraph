"""
Structured judge for v0.4 H1.

The Phase 0 single-call yes/no judge over-fired on revert-framing
similarity ("any two reverts in the same subsystem look alike to it").
This judge uses a two-call protocol that forces the model to commit
to the *target identity* of each side before voting:

    extract(text) → {change_type, target_kind, target_id, summary}
    verify(extract_a, extract_b) → {match, confidence, rationale}

Extractions are cached by episode_id so we re-extract the new episode
once per ingest and re-extract each candidate at most once across the
whole eval.

Defaults to ``qwen2.5-coder:32b`` because:
  * non-thinking model (no reasoning-budget timeouts),
  * trained heavily on JSON / code / commit-style text,
  * 32B at Q4_K_M fits in ~20 GB VRAM next to nomic-embed-text.

Falls back gracefully if the model is unavailable.
"""
from __future__ import annotations

import json
import re
from typing import Optional

import requests


OLLAMA_URL = "http://localhost:11434"
# Default to llama3.1:8b — already loaded for extraction, fits next to
# nomic-embed-text easily. Prompt asks for structured JSON; the model
# is good enough at it. Switch to qwen2.5-coder:32b via constructor
# if recall + precision both need lifting.
DEFAULT_MODEL = "llama3.1:8b"


# ────────────────────────────────────────────────────────────────────
#  Prompts
# ────────────────────────────────────────────────────────────────────

EXTRACT_PROMPT = """You are reading a software-development observation.
Identify the SPECIFIC CHANGE TARGET — the underlying piece of code,
feature, or commit being modified or undone.

Return ONLY a JSON object with this shape:

{{
  "change_type": "revert" | "feature_add" | "bug_fix" | "refactor" | "modify" | "unrelated",
  "target_title": "<the title of the change being introduced or undone — see rules>",
  "target_sha": "<the SHA being introduced or reverted, if mentioned; empty string otherwise>",
  "target_function_or_file": "<the specific function name or file path the change touches, if identifiable; empty string otherwise>",
  "summary": "<one short sentence on what this observation does>"
}}

CRITICAL RULES — get these right or the result is useless:
- For a revert ("Revert ..."): target_title is the title of the
  REVERTED commit (the one being undone), NOT the revert commit's
  own title. target_sha is the SHA of the reverted commit
  (extract from "This reverts commit XXX" or "Reverts: XXX" if
  present).
- For a feature_add or modify or refactor: target_title is the
  observation's own subject line (the change being introduced);
  target_sha is empty unless the text explicitly cites a prior SHA.
- For a bug_fix: target_title is the descriptive subject; if
  "Fixes: XXX" is mentioned, that SHA goes in target_sha.
- target_function_or_file is the most specific named function or
  file path the text mentions, when one stands out. Empty if not
  identifiable.

The point: a revert and the commit it undoes should produce the
SAME target_title (they describe the same underlying change). A
revert and an unrelated commit in the same subsystem should NOT.

No prose, no markdown fences. JSON only.

OBSERVATION:
\"\"\"
{text}
\"\"\"

JSON:"""


VERIFY_PROMPT = """Two software-development observations have been
analyzed. Decide whether they describe the SAME underlying change
target — even if their language is different.

A:
  change_type:               {a_type}
  target_title:              {a_title}
  target_sha:                {a_sha}
  target_function_or_file:   {a_func}
  summary:                   {a_summary}

B:
  change_type:               {b_type}
  target_title:              {b_title}
  target_sha:                {b_sha}
  target_function_or_file:   {b_func}
  summary:                   {b_summary}

Return ONLY a JSON object:

{{
  "supersedes": true | false,
  "rationale": "<one sentence: do A and B target the same change? if yes, are they incompatible?>"
}}

Rules for supersedes=true:
- A and B describe the SAME underlying target (same target_title,
  or same target_sha, or same function/file describing the same
  intent) AND
- One of them undoes / replaces / contradicts the other (typically
  one's change_type is "revert" and the other introduces the change
  the revert undoes).

Rules for supersedes=false:
- Different target_titles describing distinct changes.
- Different target_shas with no shared title or function.
- Both are reverts but of different prior commits (different
  target_titles, different target_shas).
- Same subsystem but different specific change.
- Either is "unrelated".

Be strict on target identity but lenient on phrasing — "remove X
field" and "revert: introduce X field" are the same target if both
mention X.

JSON:"""


# ────────────────────────────────────────────────────────────────────
#  Helpers
# ────────────────────────────────────────────────────────────────────

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _strip_fences(s: str) -> str:
    m = _FENCE.search(s)
    if m:
        return m.group(1).strip()
    return s.strip()


def _first_json_object(s: str) -> Optional[str]:
    s = _strip_fences(s)
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start:i + 1]
    return None


# ────────────────────────────────────────────────────────────────────
#  Judge
# ────────────────────────────────────────────────────────────────────

EMPTY_EXTRACT = {
    "change_type": "unrelated",
    "target_title": "",
    "target_sha": "",
    "target_function_or_file": "",
    "summary": "",
}


class StructuredJudge:
    """v0.4 H1 judge. Backend-pluggable: defaults to local Ollama
    (`llama3.1:8b`); accepts an explicit `LLMBackend` for swapping in
    Anthropic Haiku / Sonnet / Opus or any other backend without
    changing the prompt or the extract-then-verify protocol.

    Same interface as ``EpisodeOllamaJudge`` (the
    ``judge_episode_pair(premise_text=..., hypothesis_text=...)``
    method); internally does extract-then-verify with per-episode
    caching of extract results.

    Construction:

        # Local (current default; behavior unchanged):
        judge = StructuredJudge()

        # Anthropic Haiku (when ANTHROPIC_API_KEY is set + SDK
        # installed):
        from experiments.v03.llm_backend import AnthropicBackend
        judge = StructuredJudge(backend=AnthropicBackend("claude-haiku-4-5"))

        # Auto-select (Anthropic if available, else Ollama):
        from experiments.v03.llm_backend import auto_backend
        judge = StructuredJudge(backend=auto_backend())
    """

    def __init__(self, model: str = DEFAULT_MODEL,
                 endpoint: str = OLLAMA_URL,
                 timeout: float = 180.0,
                 keep_alive: str = "30m",
                 num_predict_extract: int = 200,
                 num_predict_verify: int = 100,
                 max_text: int = 1500,
                 strict: bool = True,
                 strict_min_token_overlap: int = 1,
                 backend=None,
                 cache_system_prompt: bool = True,
                 system_prompt: str = ""):
        # If `backend` is supplied, the model/endpoint/timeout/
        # keep_alive params are unused (the backend has its own).
        # When backend is None we construct a default OllamaBackend
        # for backwards compatibility.
        if backend is None:
            from experiments.v03.llm_backend import OllamaBackend
            backend = OllamaBackend(
                model=model, endpoint=endpoint,
                timeout=timeout, keep_alive=keep_alive,
            )
        self.backend = backend
        # Expose the model id at the judge level for logging.
        self.model = getattr(backend, "model", model)
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        self.keep_alive = keep_alive
        self.num_predict_extract = num_predict_extract
        self.num_predict_verify = num_predict_verify
        self.max_text = max_text
        self.strict = strict
        self.strict_min_token_overlap = strict_min_token_overlap
        # If the backend supports system-prompt caching, ask for it —
        # it makes the extract/verify hot path roughly 2x faster on
        # Anthropic backends (a no-op on Ollama).
        self.cache_system_prompt = cache_system_prompt
        # System prompt to prepend to every call. Default empty.
        # IMPORTANT: leave this empty on Ollama backends — even a
        # benign prefix like "You are a strict structured-output
        # assistant. Return ONLY the JSON requested." collapsed V1
        # kernel-eval per-pair precision from 92.9% to ~50% on
        # llama3.1:8b (the prompts already specify "JSON only"
        # themselves). Anthropic backends tolerate a system prompt
        # AND benefit from prompt caching on it; set this to a
        # stable instruction if you're using AnthropicBackend in a
        # latency-sensitive hot path.
        self.system_prompt = system_prompt
        self._cache: dict[str, dict] = {}
        self.calls = 0
        self.extract_calls = 0
        self.verify_calls = 0
        self.parse_failures = 0

    # ---- backend dispatch ------------------------------------------

    def _call(self, prompt: str, num_predict: int) -> str:
        """Single-LLM-call helper.

        2026-05-26: the original cefece2 backend-abstraction commit
        hard-coded a "You are a strict structured-output assistant…"
        system string. On llama3.1:8b that prefix shifted output
        behavior enough to collapse V1 kernel-revert eval per-pair
        precision from 92.9% to ~50%. The task-specific prompts
        (EXTRACT_PROMPT, VERIFY_PROMPT) already specify "JSON only,
        no prose, no markdown fences" at their tail, so a redundant
        prefix is harmful on small open-weights models.

        We now thread ``self.system_prompt`` through (default ""):
        Ollama callers leave it empty; Anthropic callers can opt in
        to a stable, cacheable system message for latency.
        """
        return self.backend.complete(
            system=self.system_prompt,
            prompt=prompt,
            max_tokens=num_predict,
            temperature=0.0,
            cache_system=self.cache_system_prompt,
        )

    # ---- extract ---------------------------------------------------

    def extract(self, *, episode_id: str, text: str) -> dict:
        if episode_id in self._cache:
            return self._cache[episode_id]
        self.extract_calls += 1
        prompt = EXTRACT_PROMPT.format(text=(text or "")[:self.max_text])
        ans = self._call(prompt, self.num_predict_extract)
        obj = self._parse_obj(ans) or dict(EMPTY_EXTRACT)
        # Normalize fields.
        out = {
            "change_type":             str(obj.get("change_type", "unrelated"))[:32],
            "target_title":            str(obj.get("target_title", ""))[:240],
            "target_sha":              str(obj.get("target_sha", ""))[:60],
            "target_function_or_file": str(obj.get(
                "target_function_or_file", ""))[:160],
            "summary":                 str(obj.get("summary", ""))[:240],
        }
        self._cache[episode_id] = out
        return out

    def _parse_obj(self, raw: str) -> Optional[dict]:
        s = _first_json_object(raw)
        if not s:
            self.parse_failures += 1
            return None
        try:
            o = json.loads(s)
            return o if isinstance(o, dict) else None
        except json.JSONDecodeError:
            self.parse_failures += 1
            return None

    # ---- verify ----------------------------------------------------

    def verify(self, ext_a: dict, ext_b: dict) -> dict:
        # Cheap structural shortcut: if either is "unrelated", no.
        if (ext_a.get("change_type") == "unrelated"
                or ext_b.get("change_type") == "unrelated"):
            return {"supersedes": False, "contradiction_p": 0.0,
                    "rationale": "one_or_both_unrelated",
                    "decided_by": "structural"}
        # Cheap structural match #1: same target_sha, mixed change types.
        sha_a = (ext_a.get("target_sha") or "").strip().lower()
        sha_b = (ext_b.get("target_sha") or "").strip().lower()
        if sha_a and sha_b and (sha_a.startswith(sha_b)
                                or sha_b.startswith(sha_a)):
            kinds = {ext_a.get("change_type"), ext_b.get("change_type")}
            if "revert" in kinds and len(kinds) == 2:
                return {"supersedes": True, "contradiction_p": 1.0,
                        "rationale": f"shared_target_sha: {sha_a or sha_b}",
                        "decided_by": "structural"}
        # Cheap structural match #2: identical target_title, mixed types.
        title_a = (ext_a.get("target_title") or "").strip().lower()
        title_b = (ext_b.get("target_title") or "").strip().lower()
        if title_a and title_b and title_a == title_b:
            kinds = {ext_a.get("change_type"), ext_b.get("change_type")}
            if "revert" in kinds and len(kinds) == 2:
                return {"supersedes": True, "contradiction_p": 1.0,
                        "rationale": f"shared_target_title: {title_a!r}",
                        "decided_by": "structural"}
        # In strict mode: require at least one of (shared sha,
        # exact title, function/file overlap, title token overlap)
        # before invoking the LLM. The LLM is the noisiest step;
        # this gate suppresses noise on completely-disjoint pairs.
        if self.strict:
            func_a = (ext_a.get("target_function_or_file") or "").strip().lower()
            func_b = (ext_b.get("target_function_or_file") or "").strip().lower()
            shared_func = (
                func_a and func_b
                and (func_a == func_b
                     or func_a in func_b or func_b in func_a)
            )
            tok_a = _normalize_tokens(title_a)
            tok_b = _normalize_tokens(title_b)
            shared_tokens = (
                len(tok_a & tok_b) >= self.strict_min_token_overlap
            )
            if not (shared_func or shared_tokens):
                return {"supersedes": False, "contradiction_p": 0.0,
                        "rationale": "strict_no_overlap",
                        "decided_by": "structural"}
        # Otherwise, the LLM verifies.
        self.verify_calls += 1
        prompt = VERIFY_PROMPT.format(
            a_type=ext_a.get("change_type"),
            a_title=ext_a.get("target_title"),
            a_sha=ext_a.get("target_sha"),
            a_func=ext_a.get("target_function_or_file"),
            a_summary=ext_a.get("summary"),
            b_type=ext_b.get("change_type"),
            b_title=ext_b.get("target_title"),
            b_sha=ext_b.get("target_sha"),
            b_func=ext_b.get("target_function_or_file"),
            b_summary=ext_b.get("summary"),
        )
        ans = self._call(prompt, self.num_predict_verify)
        obj = self._parse_obj(ans)
        if obj is None:
            return {"supersedes": False, "contradiction_p": 0.0,
                    "rationale": "verify_parse_fail",
                    "decided_by": "llm_error"}
        sup = bool(obj.get("supersedes", False))
        return {
            "supersedes": sup,
            "contradiction_p": 1.0 if sup else 0.0,
            "rationale": str(obj.get("rationale", ""))[:300],
            "decided_by": "llm",
        }

    # ---- the EpisodeOllamaJudge-compatible API --------------------

    def judge_episode_pair(self, *, premise_text: str,
                           hypothesis_text: str,
                           premise_episode_id: Optional[str] = None,
                           hypothesis_episode_id: Optional[str] = None
                           ) -> dict:
        self.calls += 1
        # The Ingestor doesn't currently pass episode ids through; for
        # a small efficiency win we'd plumb them, but for correctness
        # we can derive a stable cache key from the text itself.
        a_key = premise_episode_id or _hash_key(premise_text)
        b_key = hypothesis_episode_id or _hash_key(hypothesis_text)
        ext_a = self.extract(episode_id=a_key, text=premise_text)
        ext_b = self.extract(episode_id=b_key, text=hypothesis_text)
        return self.verify(ext_a, ext_b)


def _hash_key(text: str) -> str:
    import hashlib
    return "h_" + hashlib.sha1((text or "").encode("utf-8")
                               ).hexdigest()[:16]


_STOP_TOKENS = frozenset({
    # Generic English / common-prose noise.
    "a", "an", "the", "and", "or", "of", "to", "for", "in", "on",
    "as", "by", "is", "was", "be", "with", "without", "this", "that",
    "these", "those", "it", "its", "do", "does", "did", "have", "has",
    "should", "must", "may", "can", "will", "shall",
    # Kernel commit-message noise.
    "revert", "reverts", "fix", "fixes", "add", "adds", "added",
    "remove", "removes", "removed", "use", "uses", "support",
    "supports", "drop", "drops", "drop:", "wifi:", "net:", "drivers:",
    "patch", "commit", "kernel", "linux",
})


def _normalize_tokens(s: str) -> set[str]:
    if not s:
        return set()
    raw = s.lower()
    # Replace anything not alnum/underscore with space, split.
    out: set[str] = set()
    cur: list[str] = []
    for ch in raw:
        if ch.isalnum() or ch == "_":
            cur.append(ch)
        else:
            tok = "".join(cur)
            cur = []
            if len(tok) >= 3 and tok not in _STOP_TOKENS:
                out.add(tok)
    if cur:
        tok = "".join(cur)
        if len(tok) >= 3 and tok not in _STOP_TOKENS:
            out.add(tok)
    return out
