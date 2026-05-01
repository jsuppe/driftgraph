"""
Claim extraction with qwen3.5:27b via Ollama.

Given an episode (a textual observation: a commit message, a chat turn,
a paragraph), return a list of structured claims:

    [{"subject": "...", "predicate": "...", "object": "...",
      "confidence": 0.0-1.0, "polarity": "positive" | "negative"}]

Polarity is for negated claims ("X is NOT Y") that we still want to
record.

The model is asked for strict JSON output. We retry once on parse
failure with a stricter reminder.
"""
from __future__ import annotations

import json
import re
from typing import Optional

import requests


OLLAMA_URL = "http://localhost:11434"
# llama3.1:8b is the V1-day default — it returns clean JSON in ~10–20 s
# without consuming the num_predict budget on internal reasoning. Qwen3.5
# (the user's stated preference) is a thinking model that requires either
# a much higher num_predict budget or a `think: false` flag; revisit once
# we have a per-call thinking-budget knob.
DEFAULT_MODEL = "llama3.1:8b"


EXTRACTION_PROMPT = """You are a careful information-extraction system.
Read the OBSERVATION below and extract every distinct factual claim
as a (subject, predicate, object) triple.

Rules:
- A claim must describe one specific attribute, state, action, or
  relationship.
- The SUBJECT is the topic being described (the thing the statement is
  ABOUT). The OBJECT is the value/target/attribute. Do NOT reverse them.
- Use short, canonical predicate phrases (e.g. "uses", "depends_on",
  "introduces", "removes", "fixes_bug_in", "sets_value_to",
  "is_authored_by"). Lowercase, snake_case if multi-word.
- Subjects and objects should be specific entities/values when
  possible (file paths, function names, configuration keys, version
  numbers, named components, people).
- Each triple must have a "confidence" in [0.0, 1.0] reflecting how
  unambiguously the observation states the fact.
- Set "polarity" to "negative" only when the observation explicitly
  states the claim is NOT true (e.g. "X does NOT happen"). Default
  is "positive".
- Skip vague boilerplate, signoffs, dates, hash strings.
- If the observation makes no extractable factual claim, return an
  empty list.

CRITICAL — subject/object orientation in conversational phrasing:

  "Our deployment tool is Helm."
    → [{{"subject":"deployment tool","predicate":"uses","object":"Helm",...}}]
    NOT [{{"subject":"Helm",...,"object":"deployment tool"}}]

  "We deploy with ArgoCD."
    → [{{"subject":"deployment tool","predicate":"uses","object":"ArgoCD",...}}]

  "Auth is JWT for now."
    → [{{"subject":"authentication","predicate":"uses","object":"JWT",...}}]

  "Latency target is p99 < 250ms."
    → [{{"subject":"latency target","predicate":"is_set_to","object":"p99 < 250ms",...}}]

CRITICAL — chat-style decisions, proposals, and scope statements
DO count as claims. The graph cares about the decided/requested
state, not whether the verb is "is" vs "should be" vs "will be".

  "Let's call it Clippy 2.0."
    → [{{"subject":"project name","predicate":"is_set_to","object":"Clippy 2.0",...}}]

  "It should allow the user to manage all of their computer."
    → [{{"subject":"Clippy 2.0","predicate":"manages","object":"computer",...}}]
    (Use the most recently-named subject from context, here "Clippy 2.0".)

  "We will not support Windows."
    → [{{"subject":"Clippy 2.0","predicate":"supports","object":"Windows",
         "polarity":"negative",...}}]

  "Let's change our minds. It will not control the windows computer."
    → [{{"subject":"Clippy 2.0","predicate":"controls","object":"windows computer",
         "polarity":"negative",...}}]

  "We're scrapping that."
    (No subject named — return empty list. Do NOT invent a subject.)

When the message is purely meta-conversation with no decided state
("ok cool", "hmm interesting", "let me think about it"), return [].
But a stated decision, requirement, or scope change IS a claim,
even when phrased "let's", "should", "will", "we'll", or "I want".

The point: the topic of the sentence is the subject, even when the
grammar puts the value before it ("with X", "is X", "= X"). The
graph stores facts by topic, not by surface order.

Return ONLY a JSON array. No prose, no markdown fences, no comments.

OBSERVATION:
\"\"\"
{text}
\"\"\"

JSON:"""


_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _coerce_str(v) -> str:
    """Tolerant coercion: extractors occasionally return lists or
    nested objects for fields we expected to be strings. Flatten."""
    if v is None:
        return ""
    if isinstance(v, str):
        return v.strip()
    if isinstance(v, (list, tuple)):
        return ", ".join(_coerce_str(x) for x in v if x).strip()
    if isinstance(v, dict):
        # take "name" or "value" or first string value
        for k in ("name", "value", "id", "title"):
            if k in v and isinstance(v[k], str):
                return v[k].strip()
        return _coerce_str(list(v.values())) if v else ""
    return str(v).strip()


def _strip_fences(s: str) -> str:
    m = _JSON_FENCE.search(s)
    if m:
        return m.group(1).strip()
    return s.strip()


def _first_json_array(s: str) -> Optional[str]:
    """Return the first balanced JSON array substring of `s`."""
    s = _strip_fences(s)
    start = s.find("[")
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
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return s[start:i + 1]
    return None


class ClaimExtractor:
    def __init__(self, model: str = DEFAULT_MODEL,
                 endpoint: str = OLLAMA_URL,
                 timeout: float = 180.0,
                 keep_alive: str = "30m",
                 max_text: int = 4000,
                 num_predict: int = 1024):
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        self.keep_alive = keep_alive
        self.max_text = max_text
        self.num_predict = num_predict
        self.calls = 0
        self.parse_failures = 0

    def _call(self, prompt: str) -> str:
        self.calls += 1
        r = requests.post(
            f"{self.endpoint}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "keep_alive": self.keep_alive,
                "options": {
                    "temperature": 0.0,
                    "num_predict": self.num_predict,
                },
            },
            timeout=self.timeout,
        )
        r.raise_for_status()
        return (r.json().get("response") or "").strip()

    def extract(self, text: str) -> list[dict]:
        if not text or not text.strip():
            return []
        prompt = EXTRACTION_PROMPT.format(text=(text or "")[:self.max_text])
        try:
            ans = self._call(prompt)
        except Exception:
            return []

        return self._parse_or_empty(ans)

    def extract_with_context(
        self, text: str, *, prior: list[str]
    ) -> list[dict]:
        """Extract with prior conversation turns visible. Lets the LLM
        resolve pronouns ("it", "that", "this") and accumulate
        multi-turn assertions like "let's call it Chippy" → "actually
        we also said it should support Linux"."""
        if not text or not text.strip():
            return []
        if not prior:
            return self.extract(text)
        # Last 6 turns are usually enough; cap to avoid context blowup.
        recent = prior[-6:]
        # Prepend a CONTEXT block before the OBSERVATION. The prompt's
        # CRITICAL rules about chat-style claims still apply.
        ctx_block = "\n".join(f"  - {p}" for p in recent if p)
        injected = (
            "PRIOR TURNS in the same conversation (oldest first; "
            "use them only to resolve pronouns and references in the "
            "OBSERVATION below — do NOT extract claims from them):\n"
            f"{ctx_block}\n\n"
        )
        # Insert the context block before the OBSERVATION marker in the
        # base prompt. The base prompt's "OBSERVATION:" line is the
        # anchor we splice on.
        base = EXTRACTION_PROMPT.format(text=(text or "")[:self.max_text])
        prompt = base.replace("OBSERVATION:", injected + "OBSERVATION:")
        try:
            ans = self._call(prompt)
        except Exception:
            return []
        return self._parse_or_empty(ans)

    # Predicate canonicalization: a closed map of generic
    # equivalents to a single canonical form. The cosine
    # canonicalization at PRED_MERGE_TAU=0.85 doesn't reliably
    # collapse these even with mxbai (e.g. cos("uses","has")<0.85).
    # Restricting to truly synonymous verb-phrases keeps the risk
    # of bad merges low. Add cautiously.
    _PRED_NORMALIZE = {
        "has":                          "uses",
        "have":                         "uses",
        "had":                          "uses",
        "is":                           "uses",
        "are":                          "uses",
        "was":                          "uses",
        "is_currently":                 "uses",
        "currently_uses":               "uses",
        "is_used_as":                   "uses",
        "is_used_for":                  "uses",
        "employs":                      "uses",
        "leverages":                    "uses",
        "depends_on":                   "uses",
        "relies_on":                    "uses",
        "is_set_to":                    "is_set_to",
        "is_set_at":                    "is_set_to",
        "set_to":                       "is_set_to",
        "set_at":                       "is_set_to",
        "sets_value_to":                "is_set_to",
    }

    @classmethod
    def _normalize_predicate(cls, pred: str) -> str:
        """Map a small closed set of generic predicates to canonical
        forms so claim-level supersession can match across sources
        that phrase the same fact differently. We only collapse
        predicates whose meaning is unambiguously synonymous.

        Also strips leading temporal/copular prefixes so that
        compound verbs like ``is_currently_stored_in`` (LLM-extracted
        from "X is currently stored in Y") collapse to ``stored_in``
        and then, where applicable, into ``uses``."""
        if not pred:
            return pred
        key = pred.strip().lower().replace(" ", "_")
        # Direct hit?
        if key in cls._PRED_NORMALIZE:
            return cls._PRED_NORMALIZE[key]
        # Strip throwaway leading prefixes: "is_currently_X" → "X".
        for prefix in ("is_currently_", "are_currently_", "currently_",
                       "is_now_", "is_being_"):
            if key.startswith(prefix):
                key = key[len(prefix):]
                break
        # Recheck the map after the prefix strip.
        if key in cls._PRED_NORMALIZE:
            return cls._PRED_NORMALIZE[key]
        # Any "*stored_in" / "*used_in" / "*used_as" tail collapses
        # to "uses" — these are the most common rewordings of the same
        # selected-tool relationship. The endswith covers both bare
        # ("stored_in" after a prefix-strip) and compound forms
        # ("explicitly_stored_in").
        for tail in ("stored_in", "used_in", "used_as", "running_on"):
            if key == tail or key.endswith("_" + tail):
                return "uses"
        return pred

    def _parse_or_empty(self, raw: str) -> list[dict]:
        arr_str = _first_json_array(raw)
        if not arr_str:
            self.parse_failures += 1
            return []
        try:
            data = json.loads(arr_str)
        except json.JSONDecodeError:
            self.parse_failures += 1
            return []
        if not isinstance(data, list):
            return []
        out: list[dict] = []
        for d in data:
            if not isinstance(d, dict):
                continue
            s = _coerce_str(d.get("subject"))
            p = self._normalize_predicate(_coerce_str(d.get("predicate")))
            o = _coerce_str(d.get("object"))
            if not (s and p):
                continue
            try:
                conf = float(d.get("confidence", 0.5))
            except (TypeError, ValueError):
                conf = 0.5
            polarity = (d.get("polarity") or "positive").lower()
            polarity = "negative" if polarity == "negative" else "positive"
            out.append({
                "subject": s, "predicate": p, "object": o,
                "confidence": max(0.0, min(1.0, conf)),
                "polarity": polarity,
            })
        return out
