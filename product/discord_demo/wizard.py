"""
Phase 12 — guided `/spec` wizard.

Multi-turn flow in a Discord thread that walks the user through
filling out the structured pieces of a new decision: rationale,
dependencies, alternatives, falsifier. The result is the same kind
of ADR PR that `/decide` opens, but with richer body sections that
the Phase 9 grounding-aware extractor turns into BECAUSE_OF and
CONSIDERED edges on the next `/sync`.

The wizard is for **green-field decisions only**. Conflicts get
surfaced at confirm time, and if any are detected the wizard
aborts with a pointer to `/decide supersede:N` — explicit
supersession is a different mental model.

State is in-memory (per-thread). Bot restart loses any in-flight
wizards; the thread becomes orphan. Acceptable for the prototype.

Steps:
  1. awaiting_rationale  — "Why this decision?"
  2. awaiting_dependencies — "What prior facts does this rest on? ('none' if foundational)"
  3. awaiting_alternatives — "What alternatives did you consider?"
  4. awaiting_falsifier   — "What would prove this wrong? ('skip' to omit)"
  5. confirming           — bot summarizes; user types 'yes' / 'no'
  6. done                 — PR opened or wizard cancelled

The wizard ignores all-bot messages and any thread message from a
user other than the one who started it. Other team members can
still post in the thread to comment, just not advance the flow.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional


log = logging.getLogger("driftgraph.wizard")


STEP_RATIONALE = "awaiting_rationale"
STEP_DEPENDENCIES = "awaiting_dependencies"
STEP_ALTERNATIVES = "awaiting_alternatives"
STEP_FALSIFIER = "awaiting_falsifier"
STEP_CONFIRMING = "confirming"
STEP_DONE = "done"

STEP_ORDER = [
    STEP_RATIONALE, STEP_DEPENDENCIES, STEP_ALTERNATIVES,
    STEP_FALSIFIER, STEP_CONFIRMING, STEP_DONE,
]


WIZARD_TIMEOUT_S = 30 * 60   # 30 minutes idle before we evict state


@dataclass
class WizardState:
    """Per-thread wizard state. Indexed in the bot by thread_id."""
    thread_id: int
    user_id: int
    user_name: str
    project_name: str
    title: str
    started_at: float
    last_activity: float
    step: str = STEP_RATIONALE
    rationale: str = ""
    dependencies: list[str] = field(default_factory=list)
    alternatives: list[str] = field(default_factory=list)
    falsifier: str = ""
    cancelled: bool = False

    def is_expired(self, now: Optional[float] = None) -> bool:
        now = now or time.time()
        return (now - self.last_activity) > WIZARD_TIMEOUT_S

    def touch(self) -> None:
        self.last_activity = time.time()


# ────────────────────────────────────────────────────────────────────
#  Step prompts
# ────────────────────────────────────────────────────────────────────

INTRO_PROMPT = (
    "📝 **Let's capture this decision properly.**\n\n"
    "I'll ask you a few questions. Reply in this thread — one "
    "answer per question, in order. Type `cancel` at any time to "
    "abort.\n\n"
    "**Step 1 of 4 — Rationale.** Why this decision? Be specific "
    "about the reasoning, not just the conclusion. (Type your "
    "answer as a normal message.)"
)

STEP_PROMPTS = {
    STEP_DEPENDENCIES: (
        "**Step 2 of 4 — Dependencies.** What prior facts or "
        "decisions does this rest on? List them one per line, or as "
        "a comma-separated list. Reply `none` if this is "
        "foundational and doesn't depend on prior state."
    ),
    STEP_ALTERNATIVES: (
        "**Step 3 of 4 — Alternatives.** What did you consider and "
        "reject? One per line or comma-separated. Reply `none` if "
        "this was the only viable option you weighed."
    ),
    STEP_FALSIFIER: (
        "**Step 4 of 4 — Falsifier.** What would prove this decision "
        "wrong? A specific observation, metric, or condition that "
        "should make us revisit. Reply `skip` to omit (but it's "
        "valuable to capture if you can)."
    ),
}


def cancel_message() -> str:
    return (
        "🛑 Wizard cancelled. No PR opened. Run `/spec start "
        "<title>` to try again."
    )


def expired_message() -> str:
    return (
        "⏰ Wizard timed out (no reply for 30 minutes). State "
        "discarded; no PR opened. Run `/spec start <title>` to "
        "start over."
    )


def wrong_user_message(user_name: str) -> str:
    return (
        f"👀 This wizard was started by **{user_name}**. Other team "
        f"members can comment, but only the proposer can advance "
        f"the flow."
    )


# ────────────────────────────────────────────────────────────────────
#  Step transitions + summary
# ────────────────────────────────────────────────────────────────────

def _split_list(text: str) -> list[str]:
    """Split a free-form list answer into items. Accepts comma- or
    newline-separated. Strips blanks. Returns [] for 'none'."""
    text = (text or "").strip()
    if not text or text.lower() in ("none", "n/a", "nothing"):
        return []
    parts: list[str] = []
    for line in text.splitlines():
        for piece in line.split(","):
            piece = piece.strip().lstrip("-•*").strip()
            if piece:
                parts.append(piece)
    return parts


def advance(state: WizardState, reply_text: str) -> tuple[str, str]:
    """Process a user reply. Mutates state. Returns
    ``(next_message_to_post, next_step)`` where ``next_message_to_post``
    is what the bot should send back. ``next_step`` is the new step
    name (also stored on state)."""
    state.touch()
    text = (reply_text or "").strip()

    if text.lower() == "cancel":
        state.cancelled = True
        state.step = STEP_DONE
        return cancel_message(), STEP_DONE

    if state.step == STEP_RATIONALE:
        if len(text) < 10:
            return (
                "Rationale is too short — give me at least a "
                "sentence. Why this decision?",
                STEP_RATIONALE,
            )
        state.rationale = text
        state.step = STEP_DEPENDENCIES
        return STEP_PROMPTS[STEP_DEPENDENCIES], STEP_DEPENDENCIES

    if state.step == STEP_DEPENDENCIES:
        state.dependencies = _split_list(text)
        state.step = STEP_ALTERNATIVES
        return STEP_PROMPTS[STEP_ALTERNATIVES], STEP_ALTERNATIVES

    if state.step == STEP_ALTERNATIVES:
        state.alternatives = _split_list(text)
        state.step = STEP_FALSIFIER
        return STEP_PROMPTS[STEP_FALSIFIER], STEP_FALSIFIER

    if state.step == STEP_FALSIFIER:
        if text.lower() != "skip":
            state.falsifier = text
        state.step = STEP_CONFIRMING
        return _confirm_summary(state), STEP_CONFIRMING

    if state.step == STEP_CONFIRMING:
        ans = text.lower()
        if ans in ("yes", "y", "confirm", "ship", "open"):
            state.step = STEP_DONE
            # The bot caller is responsible for opening the PR after
            # seeing STEP_DONE. The wizard module produces the body;
            # the bot calls decide.open_decide_pr.
            return (
                "📡 Opening the PR — this can take 5–15 seconds.",
                STEP_DONE,
            )
        if ans in ("no", "n", "cancel", "abort"):
            state.cancelled = True
            state.step = STEP_DONE
            return cancel_message(), STEP_DONE
        # Unknown response — stay at confirm
        return (
            "Reply `yes` to open the PR, or `no` to cancel.",
            STEP_CONFIRMING,
        )

    # STEP_DONE — wizard is finished, ignore further input
    return ("", STEP_DONE)


def _confirm_summary(state: WizardState) -> str:
    """Build the confirm-step summary the bot posts before asking
    yes/no."""
    lines = [
        "✅ **Ready to open the PR.** Here's what I have:",
        "",
        f"**Title:** _{state.title}_",
        "",
        f"**Rationale:**",
        f"> {state.rationale}",
        "",
    ]
    if state.dependencies:
        lines.append("**Depends on:**")
        for d in state.dependencies:
            lines.append(f"- {d}")
    else:
        lines.append("**Depends on:** _(none — foundational)_")
    lines.append("")
    if state.alternatives:
        lines.append("**Alternatives considered:**")
        for a in state.alternatives:
            lines.append(f"- {a}")
    else:
        lines.append("**Alternatives considered:** _(none weighed)_")
    lines.append("")
    if state.falsifier:
        lines.append("**Falsifier:**")
        lines.append(f"> {state.falsifier}")
    else:
        lines.append("**Falsifier:** _(skipped)_")
    lines.append("")
    lines.append(
        "Reply **`yes`** to open the PR, or **`no`** to cancel."
    )
    return "\n".join(lines)


# ────────────────────────────────────────────────────────────────────
#  ADR body composer
# ────────────────────────────────────────────────────────────────────


def compose_adr_rationale(state: WizardState) -> str:
    """Combine the wizard's structured pieces into the rationale
    string the ADR template will receive. The Phase 9 grounding-
    aware extractor reads this on the next /sync and turns the
    'Depends on' and 'Alternatives' sections into BECAUSE_OF and
    CONSIDERED edges automatically — so the wizard doesn't write
    graph edges directly; it just produces the structured text."""
    parts = [state.rationale.strip()]
    if state.dependencies:
        parts.append("")
        parts.append("**Depends on:**")
        for d in state.dependencies:
            parts.append(f"- {d}")
    if state.alternatives:
        parts.append("")
        parts.append("**Alternatives considered:**")
        for a in state.alternatives:
            parts.append(f"- {a}")
    if state.falsifier:
        parts.append("")
        parts.append("**Falsifier (would prove this wrong):**")
        parts.append(state.falsifier.strip())
    return "\n".join(parts)
