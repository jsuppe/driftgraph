"""
Supersession judge for v0.3 (V1-day slice).

Two-stage:
  1. Cheap structural rule: if the premise and hypothesis share the same
     subject + canonicalized predicate but DIFFERENT (object | polarity),
     they conflict. No LLM needed.
  2. LLM verdict (Ollama) for the residual cases — runs only when the
     structural rule was inconclusive but the predicate canonicalized
     to the same node (i.e. the system already thinks they describe
     the same attribute).

Returns a dict:
    {
      "supersedes": bool,
      "contradiction_p": float,        # 1.0 for structural; LLM-derived otherwise
      "rationale": str,                # short reason string for audit
      "decided_by": "structural" | "llm",
    }
"""
from __future__ import annotations

from typing import Optional

import requests


# Stricter target-identity prompt (Phase 0 step 5). The earlier prompt
# (audit-listener "are they incompatible requirements") fired yes on
# any pair of reverts in the same subsystem — the judge pattern-matched
# on "this is a revert about kernel stuff" rather than checking whether
# A and B target the same code/feature/component.
EPISODE_SUPERSESSION_PROMPT = """Two software-development observations:

A: {premise}

B: {hypothesis}

Question: Does observation B undo, remove, or directly contradict the
SAME specific change that observation A introduces?

To answer YES, B must reverse the exact code, feature, function,
component, or behavior change A makes. Be strict: requiring the
target identity to match.

Answer NO if any of the following:
  * A and B are reverts of DIFFERENT prior commits / changes.
  * A and B are different changes in the same subsystem or driver.
  * A and B describe similar-sounding but distinct modifications.
  * A introduces feature X and B reverts feature Y, even when X and Y
    are in the same module.
  * Either is unrelated to the other's specific target.

Answer "yes" or "no", then in one sentence name the specific target
(file/function/feature) both reference, or why they don't match."""


SUPERSESSION_PROMPT = """Two factual claims about a software system:

A:
  subject: {p_subj}
  predicate: {p_pred}
  object: {p_obj}
  polarity: {p_pol}

B:
  subject: {h_subj}
  predicate: {h_pred}
  object: {h_obj}
  polarity: {h_pol}

Question: Does claim B SUPERSEDE claim A — meaning A and B describe the
same attribute of the same subject in incompatible ways, so that
implementing both at once is impossible? (Answer NO if A and B describe
different aspects, sequential steps, complementary capabilities, or are
unrelated.)

Answer "yes" or "no", then briefly explain why in one sentence."""


class StructuralOnly:
    """Stub judge that only applies the cheap structural rule. Useful
    for ablations + smoke tests."""

    def __init__(self):
        self.calls = 0

    def judge(self, **kw) -> dict:
        self.calls += 1
        return _structural_verdict(kw)


class EpisodeOllamaJudge:
    """Judge that operates on full episode text — used by the
    episode-level conflict gate. Same protocol style as
    StructuralPlusOllama.judge() but takes (premise_text, hypothesis_text)
    instead of (s,p,o) triples."""

    def __init__(self, model: str = "llama3.1:8b",
                 endpoint: str = "http://localhost:11434",
                 timeout: float = 60.0,
                 keep_alive: str = "30m",
                 num_predict: int = 120,
                 max_text: int = 1500):
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        self.keep_alive = keep_alive
        self.num_predict = num_predict
        self.max_text = max_text
        self.calls = 0

    def judge_episode_pair(self, *, premise_text: str,
                           hypothesis_text: str) -> dict:
        self.calls += 1
        prompt = EPISODE_SUPERSESSION_PROMPT.format(
            premise=(premise_text or "")[:self.max_text],
            hypothesis=(hypothesis_text or "")[:self.max_text],
        )
        try:
            r = requests.post(
                f"{self.endpoint}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "keep_alive": self.keep_alive,
                    "options": {"temperature": 0.0,
                                "num_predict": self.num_predict},
                },
                timeout=self.timeout,
            )
            r.raise_for_status()
            ans = (r.json().get("response") or "").strip()
        except Exception as e:
            return {"supersedes": False, "contradiction_p": 0.0,
                    "rationale": f"llm_error: {e}",
                    "decided_by": "llm_error"}
        first = ""
        for tok in ans.replace(",", " ").split():
            first = tok.lower()
            break
        if first.startswith("yes"):
            return {"supersedes": True, "contradiction_p": 1.0,
                    "rationale": ans[:300], "decided_by": "llm"}
        return {"supersedes": False, "contradiction_p": 0.0,
                "rationale": ans[:300] or "llm_no",
                "decided_by": "llm"}


class StructuralPlusOllama:
    def __init__(self, model: str = "llama3.1:8b",
                 endpoint: str = "http://localhost:11434",
                 timeout: float = 60.0,
                 keep_alive: str = "30m",
                 num_predict: int = 80,
                 contradiction_threshold: float = 0.5):
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        self.keep_alive = keep_alive
        self.num_predict = num_predict
        self.contradiction_threshold = contradiction_threshold
        self.calls = 0
        self.llm_calls = 0
        self.structural_decisions = 0

    def judge(self, **kw) -> dict:
        self.calls += 1
        struct = _structural_verdict(kw)
        if struct["decided_by"] == "structural":
            self.structural_decisions += 1
            return struct
        # Predicate canonicalized to same node but objects/polarity look
        # the same too — we have to ask the LLM.
        return self._llm_verdict(kw)

    def _llm_verdict(self, kw: dict) -> dict:
        self.llm_calls += 1
        prompt = SUPERSESSION_PROMPT.format(
            p_subj=kw["premise_subject"], p_pred=kw["premise_predicate"],
            p_obj=kw["premise_object"] or "(none)",
            p_pol=kw.get("premise_polarity", "positive"),
            h_subj=kw["hypothesis_subject"], h_pred=kw["hypothesis_predicate"],
            h_obj=kw["hypothesis_object"] or "(none)",
            h_pol=kw.get("hypothesis_polarity", "positive"),
        )
        try:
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
            ans = (r.json().get("response") or "").strip()
        except Exception as e:
            return {"supersedes": False, "contradiction_p": 0.0,
                    "rationale": f"llm_error: {e}",
                    "decided_by": "llm_error"}
        first_token = ""
        for tok in ans.replace(",", " ").split():
            first_token = tok.lower()
            break
        if first_token.startswith("yes"):
            return {"supersedes": True, "contradiction_p": 1.0,
                    "rationale": ans[:300],
                    "decided_by": "llm"}
        return {"supersedes": False, "contradiction_p": 0.0,
                "rationale": ans[:300] or "llm_no",
                "decided_by": "llm"}


def _structural_verdict(kw: dict) -> dict:
    """Cheap rule: same canonical predicate, different object or polarity
    → contradiction. Same canonical predicate AND same object AND same
    polarity → noop (duplicate). Different canonical predicate → not our
    problem (caller shouldn't have called us).

    Returns ``decided_by="structural"`` when the rule fires (positive or
    negative); ``decided_by="needs_llm"`` when both polarity AND object
    look identical (so the LLM has to confirm it's truly redundant vs
    a subtle paraphrase that supersedes)."""
    pp = (kw.get("premise_polarity") or "positive").lower()
    hp = (kw.get("hypothesis_polarity") or "positive").lower()
    p_obj = (kw.get("premise_object") or "").strip().lower()
    h_obj = (kw.get("hypothesis_object") or "").strip().lower()

    if pp != hp:
        return {"supersedes": True, "contradiction_p": 1.0,
                "rationale": f"polarity_flip: {pp} -> {hp}",
                "decided_by": "structural"}
    if p_obj and h_obj and p_obj != h_obj:
        return {"supersedes": True, "contradiction_p": 1.0,
                "rationale": f"object_change: {p_obj!r} -> {h_obj!r}",
                "decided_by": "structural"}
    return {"supersedes": False, "contradiction_p": 0.0,
            "rationale": "structurally_indistinguishable",
            "decided_by": "needs_llm"}
