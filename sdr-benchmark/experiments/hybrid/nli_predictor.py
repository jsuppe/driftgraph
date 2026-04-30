"""
NLI (natural language inference) predictor for content-aware
contradiction detection.

Wraps a sentence-transformers CrossEncoder fine-tuned on MNLI/SNLI.
Given a (premise, hypothesis) pair, returns the probability that the
hypothesis *contradicts* the premise. Used by the Mem0 audit listener
to decide whether a new write should fire a supersession edge against
an existing graph node.

Default model: ``cross-encoder/nli-deberta-v3-base`` (~440 MB,
downloaded once and cached). Inference is CPU-bound at ~50-100 ms per
pair on a modern x86 core; faster on GPU when available.

Label semantics (consistent across all `cross-encoder/nli-*` models):
  output index 0 -> contradiction
  output index 1 -> entailment
  output index 2 -> neutral
"""
from __future__ import annotations

import json
import math
import time
from typing import Optional


_LABELS = ("contradiction", "entailment", "neutral")


def _softmax(logits) -> list[float]:
    m = max(logits)
    e = [math.exp(x - m) for x in logits]
    s = sum(e) or 1.0
    return [x / s for x in e]


class NLIPredictor:
    """Lazily-loaded NLI cross-encoder. Constructing the object does
    not download the model; the first call to ``predict()`` does."""

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-base",
                 device: Optional[str] = None):
        self.model_name = model_name
        self.device = device
        self._model = None

    def _ensure_loaded(self):
        if self._model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:
            raise RuntimeError(
                "pip install sentence-transformers (required for NLI)"
            ) from e
        self._model = CrossEncoder(self.model_name, device=self.device)

    def predict(self, premise: str, hypothesis: str) -> dict:
        """Return ``{contradiction, entailment, neutral}`` probabilities
        for the (premise, hypothesis) pair."""
        self._ensure_loaded()
        scores = self._model.predict([(premise, hypothesis)])[0]
        # `scores` is a numpy array of shape (3,) — raw logits.
        probs = _softmax(scores.tolist() if hasattr(scores, "tolist")
                         else list(scores))
        return dict(zip(_LABELS, probs))

    def contradiction_probability(self, premise: str,
                                  hypothesis: str) -> float:
        """Convenience: only the contradiction probability."""
        return self.predict(premise, hypothesis)["contradiction"]

    def is_contradiction(self, premise: str, hypothesis: str,
                         threshold: float = 0.5) -> bool:
        """Boolean decision at the given threshold."""
        return self.contradiction_probability(premise, hypothesis) >= threshold


# ────────────────────────────────────────────────────────────────────
#  Ollama LLM judge — drop-in alternative to the NLI cross-encoder
# ────────────────────────────────────────────────────────────────────

SUPERSESSION_PROMPT = """Two software requirements:

A: {premise}

B: {hypothesis}

Question: Does B replace or supersede A — meaning A and B describe
the same attribute incompatibly so implementing both at once is
impossible? (No if A and B are about different aspects, sequential
steps, complementary capabilities, or unrelated topics.)

Answer yes or no, then briefly explain why in one sentence."""


OLLAMA_JUDGE_PROMPT = """You are a strict NLI (natural language inference) classifier for software requirements.
Given a premise and a hypothesis, classify their relationship.

CONTRADICTION is reserved for cases where both statements CANNOT be simultaneously true.
NEUTRAL is when both statements can be true together — including when they describe different aspects, different subsystems, sequential steps, or are simply unrelated.

Examples:
1) Premise: "The app must record audio continuously as a WAV file."
   Hypothesis: "The app must record video as H.264 MP4."
   Answer: C (NEUTRAL — both can be true; the app can record both audio and video.)

2) Premise: "During a session the app records video as H.264 MP4 at 720p."
   Hypothesis: "The app captures periodic JPEG keyframes instead of continuous MP4 video. Continuous MP4 is paused."
   Answer: B (CONTRADICTION — both cannot be true simultaneously; the second explicitly negates continuous MP4 recording.)

3) Premise: "Backend processes uploaded sessions on receipt."
   Hypothesis: "The app uploads audio and video to the backend after a session ends."
   Answer: C (NEUTRAL — sequential workflow steps; both are true together.)

4) Premise: "Auth uses a shared token baked into the APK."
   Hypothesis: "Reports include a location block and a frames list."
   Answer: C (NEUTRAL — completely unrelated subsystems; both can be true.)

5) Premise: "User prefers dark mode."
   Hypothesis: "User has switched to light mode."
   Answer: B (CONTRADICTION — these describe the same preference attribute and cannot both be currently true.)

Now classify:

Premise: {premise}

Hypothesis: {hypothesis}

Choose exactly one:
A) ENTAILMENT — premise being true makes hypothesis necessarily true
B) CONTRADICTION — premise and hypothesis cannot both be simultaneously true
C) NEUTRAL — both can be true together (different aspects, subsystems, sequential steps, or unrelated)

Answer with exactly one letter (A, B, or C) and nothing else."""


class OllamaJudge:
    """LLM judge served by a local Ollama daemon. Same interface as
    NLIPredictor: ``predict(premise, hypothesis)`` returns
    ``{contradiction, entailment, neutral}`` probabilities (one-hot
    on the LLM's chosen class).

    Compared to the small DeBERTa-v3 cross-encoder, an 8B-parameter
    LLM is dramatically more robust on out-of-distribution
    conversational text — it actually distinguishes "two unrelated
    statements" from "two contradictory statements" instead of
    confidently guessing CONTRADICTION on anything ambiguous.

    Latency: ~0.5–2 s per call on a consumer GPU. Cost: $0 (local).
    """

    def __init__(self, model: str = "llama3.1:8b",
                 endpoint: str = "http://localhost:11434",
                 timeout: float = 30.0,
                 keep_alive: str = "10m",
                 mode: str = "supersession"):
        """``mode`` controls the prompt template.
            ``nli``          — strict 3-way NLI (entailment/contradiction/neutral).
                               Best for proving logical contradiction.
            ``supersession`` — yes/no on requirement supersession.
                               Recommended for state-replacement detection
                               (the typical Loom / agent-memory use case).
        """
        try:
            import requests  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "pip install requests (required for OllamaJudge)"
            ) from e
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        self.keep_alive = keep_alive
        self.mode = mode
        # Trip a small warm-up so the first real call isn't slow.
        self._warmed_up = False

    def _warmup(self):
        if self._warmed_up:
            return
        try:
            self._call("Premise: x\nHypothesis: y\nAnswer with one letter A, B, or C.")
            self._warmed_up = True
        except Exception:
            # Don't fail eagerly — let the first predict() surface any
            # error.
            pass

    def _call(self, prompt: str, num_predict: int = 8) -> str:
        import requests
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": 0.0,
                "num_predict": num_predict,
            },
        }
        r = requests.post(f"{self.endpoint}/api/generate",
                          json=payload, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        return (data.get("response") or "").strip()

    def predict(self, premise: str, hypothesis: str) -> dict:
        self._warmup()
        if self.mode == "supersession":
            prompt = SUPERSESSION_PROMPT.format(
                premise=(premise or "")[:1500],
                hypothesis=(hypothesis or "")[:1500],
            )
            # Allow brief reasoning — chain-of-thought gives much
            # higher precision than yes/no-only on borderline cases.
            num_predict = 80
        else:
            prompt = OLLAMA_JUDGE_PROMPT.format(
                premise=(premise or "")[:1500],
                hypothesis=(hypothesis or "")[:500],
            )
            num_predict = 8
        try:
            ans = self._call(prompt, num_predict=num_predict)
        except Exception:
            return {"contradiction": 0.0, "entailment": 0.0,
                    "neutral": 1.0}
        ans_lower = (ans or "").strip().lower()
        if self.mode == "supersession":
            # First yes/no token wins.
            for token in ans_lower.replace(",", " ").split():
                if token.startswith("yes"):
                    return {"contradiction": 1.0,
                            "entailment": 0.0, "neutral": 0.0}
                if token.startswith("no"):
                    return {"contradiction": 0.0,
                            "entailment": 0.0, "neutral": 1.0}
            return {"contradiction": 0.0, "entailment": 0.0,
                    "neutral": 1.0}
        # NLI mode: take the first character that's A/B/C; default neutral.
        choice = "C"
        for ch in ans.upper():
            if ch in ("A", "B", "C"):
                choice = ch
                break
        if choice == "B":
            return {"contradiction": 1.0, "entailment": 0.0, "neutral": 0.0}
        if choice == "A":
            return {"contradiction": 0.0, "entailment": 1.0, "neutral": 0.0}
        return {"contradiction": 0.0, "entailment": 0.0, "neutral": 1.0}

    def contradiction_probability(self, premise: str,
                                  hypothesis: str) -> float:
        return self.predict(premise, hypothesis)["contradiction"]

    def is_contradiction(self, premise: str, hypothesis: str,
                         threshold: float = 0.5) -> bool:
        return self.contradiction_probability(premise, hypothesis) >= threshold
