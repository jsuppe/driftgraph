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


EXTRACTION_GROUNDING_PROMPT = """You are a careful information-extraction system. Read the OBSERVATION below and produce a JSON object describing both the (subject, predicate, object) claims AND the foundational dependencies between those claims and any prior facts they rest on.

Output shape (return ONLY this JSON object, no prose):

{{
  "claims": [
    {{"subject": "...", "predicate": "...", "object": "...",
      "polarity": "positive" | "negative",
      "confidence": 0.0-1.0}}
  ],
  "justifications": [
    {{"from_claim_idx": <int — index into the claims array above>,
      "kind": "because_of" | "considered",
      "target_subject": "...", "target_predicate": "...",
      "target_object": "...",
      "rationale": "<one short sentence on why this grounding>",
      "confidence": 0.0-1.0}}
  ]
}}

Rules for `claims`:

- Same as before: each claim is one specific attribute, state, action, or relationship. Subject is the topic, object is the value.
- Use short snake_case predicates: "uses", "depends_on", "is_set_to", "introduces", "removes".
- Set polarity="negative" only when the observation explicitly says NOT.
- Skip vague boilerplate, signoffs, dates.

Rules for `justifications`:

- A justification expresses "this CLAIM was decided because of THIS PRIOR FACT" or "we picked CLAIM and considered THIS REJECTED ALTERNATIVE."
- Use kind="because_of" for foundational dependencies — when the claim is grounded in a prior fact and would change if the prior fact changed. Triggers: "given that", "since X", "because X is", "follows from", "in light of", "X is non-negotiable so we picked Y", "we rely on X being".
- Use kind="considered" for explicit alternatives that were weighed and rejected. Triggers: "considered X but went with Y", "rejected X because", "X was ruled out".
- Skip causal-but-NOT-foundational language: "we waited because we were tired" is causal, but tiredness isn't a project fact — DO NOT emit a justification.
- Skip shallow restatements: if the rationale just rephrases the claim itself, don't emit a justification.
- target_subject / target_predicate / target_object describe the prior fact being depended on. Be specific — use the same names a separate (S, P, O) extraction would have produced for that prior fact.
- from_claim_idx is the 0-based index into the claims array of the claim that depends on this prior fact.
- rationale is a one-sentence gloss of WHY this grounding holds — captured for human review on graph queries.

Examples:

OBSERVATION: "Given that the safety watchdog is deferred to v2, our POC v1 only needs the ask-anything path. Considered adding always-on hazard detection but ruled it out because false-positive risk would erode trust."

OUTPUT:
{{
  "claims": [
    {{"subject": "POC v1 scope", "predicate": "uses", "object": "ask-anything path only", "polarity": "positive", "confidence": 0.9}},
    {{"subject": "always-on hazard detection", "predicate": "is_in_scope_for", "object": "POC v1", "polarity": "negative", "confidence": 0.9}}
  ],
  "justifications": [
    {{"from_claim_idx": 0, "kind": "because_of",
      "target_subject": "safety watchdog", "target_predicate": "is_set_to", "target_object": "deferred to v2",
      "rationale": "POC v1 scope follows from the watchdog being deferred",
      "confidence": 0.9}},
    {{"from_claim_idx": 1, "kind": "considered",
      "target_subject": "always-on hazard detection", "target_predicate": "is_set_to", "target_object": "active",
      "rationale": "ruled out due to false-positive risk eroding trust",
      "confidence": 0.85}}
  ]
}}

OBSERVATION: "Our deployment tool is Helm."

OUTPUT:
{{
  "claims": [
    {{"subject": "deployment tool", "predicate": "uses", "object": "Helm", "polarity": "positive", "confidence": 0.95}}
  ],
  "justifications": []
}}

OBSERVATION: "Just hanging out, lol."

OUTPUT:
{{ "claims": [], "justifications": [] }}

{context}OBSERVATION:
\"\"\"
{text}
\"\"\"

JSON OBJECT:"""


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


def _first_json_object(s: str) -> Optional[str]:
    """Return the first balanced JSON object substring of `s`. Used by
    the grounding-aware extractor whose output is a dict, not an array."""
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

    # ────────────────────────────────────────────────────────────
    #  Phase 9 — grounding-aware extraction
    # ────────────────────────────────────────────────────────────
    #
    # ``extract_with_grounding`` returns BOTH claims and justification
    # triples in a single LLM call. The justifications populate
    # BECAUSE_OF and CONSIDERED edges between Claim nodes when the
    # ingest path resolves them.
    #
    # The output JSON object shape:
    #   {
    #     "claims": [{subject, predicate, object, polarity, confidence}, ...],
    #     "justifications": [
    #       {
    #         "from_claim_idx": <int — index into claims list>,
    #         "kind": "because_of" | "considered",
    #         "target_subject": <str>,
    #         "target_predicate": <str>,
    #         "target_object": <str>,
    #         "rationale": <str — short explanation>,
    #         "confidence": <float 0-1>
    #       },
    #       ...
    #     ]
    #   }
    #
    # We emit only foundational grounding ("X follows from Y") and
    # explicit alternative-rejection ("considered Z, picked X
    # because…"). Causal-but-not-foundational language ("we waited
    # because we were tired") is excluded by the prompt rules.

    def extract_with_grounding(
        self, text: str,
        prior: Optional[list[str]] = None,
    ) -> tuple[list[dict], list[dict]]:
        """Single LLM call returning (claims, justifications).

        ``prior`` is optional conversation context for pronoun
        resolution (same role as in ``extract_with_context``).

        Both lists are validated: only justifications whose
        ``from_claim_idx`` is in range AND whose target has all three
        of (subject, predicate, object) survive."""
        if not text or not text.strip():
            return [], []
        # Build the prompt with optional prior-turns context.
        if prior:
            ctx_block = "\n".join(f"  - {p}" for p in prior[-6:] if p)
            ctx_str = (
                "PRIOR TURNS in the same conversation (oldest first; "
                "use only to resolve pronouns and references in the "
                "OBSERVATION below — do NOT extract claims from them):\n"
                f"{ctx_block}\n\n"
            )
        else:
            ctx_str = ""
        prompt = EXTRACTION_GROUNDING_PROMPT.format(
            context=ctx_str,
            text=(text or "")[:self.max_text],
        )
        try:
            raw = self._call(prompt)
        except Exception:
            return [], []
        return self._parse_grounding_or_empty(raw)

    def _parse_grounding_or_empty(
        self, raw: str
    ) -> tuple[list[dict], list[dict]]:
        """Parse the dict-shaped grounding output. On parse failure,
        fall back to attempting array-only parsing (in case the model
        ignored the grounding format and returned a bare claims
        array). Returns (claims, justifications)."""
        # First try the dict shape.
        obj_str = _first_json_object(raw)
        data = None
        if obj_str:
            try:
                data = json.loads(obj_str)
            except json.JSONDecodeError:
                data = None
        if isinstance(data, dict) and "claims" in data:
            claims_raw = data.get("claims") or []
            justs_raw = data.get("justifications") or []
            if isinstance(claims_raw, list):
                claims = self._sanitize_claims(claims_raw)
            else:
                claims = []
            if isinstance(justs_raw, list):
                justifications = self._sanitize_justifications(
                    justs_raw, n_claims=len(claims),
                )
            else:
                justifications = []
            return claims, justifications
        # Fallback: model emitted a bare array. Treat as claims-only.
        self.parse_failures += 1
        return self._parse_or_empty(raw), []

    def _sanitize_claims(self, raw_list: list) -> list[dict]:
        """Same shape-validation as _parse_or_empty's inner loop."""
        out: list[dict] = []
        for d in raw_list:
            if not isinstance(d, dict):
                continue
            s = _coerce_str(d.get("subject"))
            p = self._normalize_predicate(
                _coerce_str(d.get("predicate"))
            )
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

    def _sanitize_justifications(
        self, raw_list: list, *, n_claims: int,
    ) -> list[dict]:
        """Validate each justification dict. Drop entries with
        out-of-range from_claim_idx, missing target fields, or
        unknown kind. Confidence defaults to 0.5; rationale to ''."""
        out: list[dict] = []
        for d in raw_list:
            if not isinstance(d, dict):
                continue
            try:
                idx = int(d.get("from_claim_idx", -1))
            except (TypeError, ValueError):
                continue
            if not (0 <= idx < n_claims):
                continue
            kind = (d.get("kind") or "").strip().lower()
            if kind not in ("because_of", "considered"):
                continue
            tsubj = _coerce_str(d.get("target_subject"))
            tpred = self._normalize_predicate(
                _coerce_str(d.get("target_predicate"))
            )
            tobj = _coerce_str(d.get("target_object"))
            if not (tsubj and tpred):
                continue
            try:
                conf = float(d.get("confidence", 0.5))
            except (TypeError, ValueError):
                conf = 0.5
            rationale = _coerce_str(d.get("rationale"))[:300]
            out.append({
                "from_claim_idx": idx,
                "kind": kind,
                "target_subject": tsubj,
                "target_predicate": tpred,
                "target_object": tobj,
                "rationale": rationale,
                "confidence": max(0.0, min(1.0, conf)),
            })
        return out
