"""V2 Deterministic Termination Engine.

Evaluates whether an interview session should continue, warn that termination
conditions are approaching, or terminate.

Authority model:
  - Deterministic rules are authoritative (hard max, safety, candidate end, cost).
  - Advisory signals may recommend termination (evidence sufficiency, target time).
  - LLM is NEVER the final authority.

TurnController remains the orchestrator. This engine is a component — it does NOT:
  - generate questions
  - call DynamicInterviewer
  - call Critic
  - call Planner
  - modify PlannerDecision
  - import evaluator modules

Phase 3.0.3 — Deterministic Termination Engine.
"""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime
from enum import StrEnum

from app.schemas.interview_budget import InterviewBudget, create_budget
from app.schemas.interview_plan import CoverageStatus, InterviewPlanState
from app.schemas.termination import (
    TerminationAuthority,
    TerminationDecision,
    TerminationReason,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Termination status (controller-facing)
# ---------------------------------------------------------------------------

class TerminationStatus(StrEnum):
    """Whether to continue, warn, or terminate."""

    CONTINUE = "continue"
    WARN = "warn"
    TERMINATE = "terminate"


# ---------------------------------------------------------------------------
# Candidate-end detection phrases (deterministic)
# ---------------------------------------------------------------------------

_CANDIDATE_END_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(?:i(?:'d| would)? like to|want to|would like to)\b.*?\b(?:end|stop|wrap up|finish|conclude)\b", re.IGNORECASE),
    re.compile(r"\bthat(?:'s| is) all (?:i have|for now|from me|for today)\b", re.IGNORECASE),
    re.compile(r"\b(?:i(?:'m| am)? done|that(?:'s| is) it|that(?:'s| is) everything)\b", re.IGNORECASE),
    re.compile(r"\bno (?:more |further )?(?:questions|concerns|follow[- ]?ups)\b", re.IGNORECASE),
    re.compile(r"\bi think we can (?:end|stop|wrap up|conclude)\b", re.IGNORECASE),
]


# ---------------------------------------------------------------------------
# TerminationEngine
# ---------------------------------------------------------------------------

class TerminationEngine:
    """Evaluates termination conditions and returns a typed decision.

    This is a stateless, deterministic component. It receives typed inputs
    and returns a typed output. It does not hold session state between calls.
    """

    def evaluate(
        self,
        *,
        budget: InterviewBudget,
        plan: InterviewPlanState | None = None,
        analysis_quality: str | None = None,
        user_requested_end: bool = False,
        system_error: str | None = None,
        cost_cap_reached: bool = False,
        guardrail_stop: bool = False,
    ) -> TerminationDecision:
        """Evaluate all termination conditions and return a decision.

        Precedence order (highest authority first):
          1. System error / Guardrail stop
          2. Cost cap (hard deterministic)
          3. Hard maximum (time or turns)
          4. Explicit candidate end
          5. Advisory: evidence sufficiency + over target time
          6. Advisory: target time reached
          7. Continue

        Returns a TerminationDecision with:
          - should_terminate: True if the interview must stop
          - reason: the applicable TerminationReason
          - authority: who/what made the decision
          - rationale: human-readable explanation
        """
        # --- 1. System error / guardrail stop (highest priority) ---
        if system_error:
            return TerminationDecision(
                should_terminate=True,
                reason=TerminationReason.SYSTEM_ERROR,
                authority=TerminationAuthority.DETERMINISTIC,
                rationale=f"System error: {system_error}",
                confidence=1.0,
                session_elapsed_minutes=budget.elapsed_minutes,
                session_elapsed_turns=budget.elapsed_turns,
            )

        if guardrail_stop:
            return TerminationDecision(
                should_terminate=True,
                reason=TerminationReason.GUARDRAIL_STOP,
                authority=TerminationAuthority.DETERMINISTIC,
                rationale="Guardrail stop triggered",
                confidence=1.0,
                session_elapsed_minutes=budget.elapsed_minutes,
                session_elapsed_turns=budget.elapsed_turns,
            )

        # --- 2. Cost cap (hard deterministic) ---
        if cost_cap_reached:
            return TerminationDecision(
                should_terminate=True,
                reason=TerminationReason.COST_CAP,
                authority=TerminationAuthority.DETERMINISTIC,
                rationale="Session cost cap reached",
                confidence=1.0,
                session_elapsed_minutes=budget.elapsed_minutes,
                session_elapsed_turns=budget.elapsed_turns,
            )

        # --- 3. Hard maximum (time or turns) ---
        if budget.is_over_hard_max:
            return TerminationDecision(
                should_terminate=True,
                reason=TerminationReason.HARD_MAX_REACHED,
                authority=TerminationAuthority.DETERMINISTIC,
                rationale=(
                    f"Hard maximum time ({budget.hard_max_minutes} min) reached. "
                    f"Elapsed: {budget.elapsed_minutes:.1f} min."
                ),
                confidence=1.0,
                session_elapsed_minutes=budget.elapsed_minutes,
                session_elapsed_turns=budget.elapsed_turns,
            )

        if budget.is_turn_budget_exhausted:
            return TerminationDecision(
                should_terminate=True,
                reason=TerminationReason.SAFETY_TURN_BUDGET,
                authority=TerminationAuthority.DETERMINISTIC,
                rationale=(
                    f"Safety turn budget ({budget.safety_max_turns} turns) exhausted. "
                    f"Elapsed turns: {budget.elapsed_turns}."
                ),
                confidence=1.0,
                session_elapsed_minutes=budget.elapsed_minutes,
                session_elapsed_turns=budget.elapsed_turns,
            )

        # --- 4. Explicit candidate end ---
        if user_requested_end:
            return TerminationDecision(
                should_terminate=True,
                reason=TerminationReason.USER_ENDED,
                authority=TerminationAuthority.USER,
                rationale="Candidate explicitly requested to end the interview",
                confidence=1.0,
                session_elapsed_minutes=budget.elapsed_minutes,
                session_elapsed_turns=budget.elapsed_turns,
            )

        # --- 5. Advisory: evidence sufficiency + over target time ---
        evidence_sufficient = self._check_evidence_sufficiency(plan, analysis_quality)
        if evidence_sufficient and budget.is_over_target:
            return TerminationDecision(
                should_terminate=True,
                reason=TerminationReason.EVIDENCE_SUFFICIENT,
                authority=TerminationAuthority.ADVISORY,
                rationale=(
                    f"Evidence appears sufficient and target time "
                    f"({budget.target_minutes} min) has been reached. "
                    f"Elapsed: {budget.elapsed_minutes:.1f} min."
                ),
                confidence=0.8,
                session_elapsed_minutes=budget.elapsed_minutes,
                session_elapsed_turns=budget.elapsed_turns,
            )

        # --- 6. Advisory: target time reached (warning) ---
        if budget.is_over_target:
            return TerminationDecision(
                should_terminate=False,
                reason=TerminationReason.TARGET_DURATION_REACHED,
                authority=TerminationAuthority.ADVISORY,
                rationale=(
                    f"Target time ({budget.target_minutes} min) reached. "
                    f"Elapsed: {budget.elapsed_minutes:.1f} min. "
                    f"Continuing toward hard max ({budget.hard_max_minutes} min). "
                    f"Turns remaining: {budget.remaining_turns}."
                ),
                confidence=0.6,
                session_elapsed_minutes=budget.elapsed_minutes,
                session_elapsed_turns=budget.elapsed_turns,
            )

        # --- 7. Continue ---
        return TerminationDecision(
            should_terminate=False,
            reason=None,
            authority=TerminationAuthority.DETERMINISTIC,
            rationale="No termination conditions met. Interview continues.",
            confidence=1.0,
            session_elapsed_minutes=budget.elapsed_minutes,
            session_elapsed_turns=budget.elapsed_turns,
        )

    # ------------------------------------------------------------------
    # Internal: advisory signal evaluation
    # ------------------------------------------------------------------

    def _check_evidence_sufficiency(
        self,
        plan: InterviewPlanState | None,
        analysis_quality: str | None,
    ) -> bool:
        """Evaluate whether evidence appears sufficient for advisory termination.

        This is a deterministic signal based on coverage state. It does NOT
        access evaluator state, hidden root cause, or private scoring.

        Evidence is considered sufficient when:
          - At least one dimension has STRONG coverage, AND
          - No dimensions remain UNPROBED, OR
          - Overall analysis quality is STRONG with all probed dimensions adequate+.
        """
        if plan is None:
            return False

        coverage = plan.coverage
        if not coverage:
            return False

        has_strong = False
        all_probed = True
        has_weak = False

        for _dim_id, dim_cov in coverage.items():
            if dim_cov.status == CoverageStatus.UNPROBED:
                all_probed = False
            elif dim_cov.status == CoverageStatus.PROBED_STRONG:
                has_strong = True
            elif dim_cov.status == CoverageStatus.PROBED_WEAK:
                has_weak = True

        # Strong evidence in at least one dimension, all probed, no weak
        if has_strong and all_probed and not has_weak:
            return True

        # Strong evidence with analysis confirming quality
        return has_strong and all_probed and analysis_quality == "strong"


# ---------------------------------------------------------------------------
# Candidate end detection (deterministic)
# ---------------------------------------------------------------------------

def detect_candidate_end(answer_text: str) -> bool:
    """Detect whether the candidate explicitly wants to end the interview.

    Uses deterministic pattern matching — no LLM involved.
    Returns True if an explicit end signal is detected.
    """
    if not answer_text:
        return False

    text = answer_text.strip()

    # Very short answers are unlikely to be explicit end signals
    if len(text.split()) < 2:
        return False

    for pattern in _CANDIDATE_END_PATTERNS:
        if pattern.search(text):
            return True

    return False


# ---------------------------------------------------------------------------
# Convenience: build budget from session context
# ---------------------------------------------------------------------------

def build_budget_from_session(
    *,
    depth: str,
    elapsed_turns: int,
    started_at: datetime | None,
    paused_seconds: int = 0,
    safety_max_turns: int | None = None,
) -> InterviewBudget:
    """Build an InterviewBudget from session fields.

    Follows the same logic as planner_service.build_planner_input but
    returns the budget object directly for termination evaluation.
    """
    budget = create_budget(depth=depth)  # type: ignore[arg-type]
    budget.elapsed_turns = elapsed_turns

    # Session-level override of safety_max_turns (legacy path compat)
    if safety_max_turns is not None:
        budget.safety_max_turns = safety_max_turns

    if started_at is not None:
        now = datetime.now(UTC).replace(tzinfo=None)
        elapsed = now - started_at
        budget.elapsed_minutes = max(0.0, elapsed.total_seconds() / 60.0)

    budget.paused_minutes = paused_seconds / 60.0

    return budget


# ---------------------------------------------------------------------------
# Service function: check termination (called by TurnController)
# ---------------------------------------------------------------------------

def check_termination(
    *,
    session_id: str,
    depth: str,
    elapsed_turns: int,
    started_at: datetime | None,
    paused_seconds: int = 0,
    safety_max_turns: int | None = None,
    plan: InterviewPlanState | None = None,
    analysis_quality: str | None = None,
    user_requested_end: bool = False,
    system_error: str | None = None,
    cost_cap_reached: bool = False,
    guardrail_stop: bool = False,
    budget: InterviewBudget | None = None,
) -> TerminationDecision:
    """High-level termination check called by TurnController.

    Builds budget from session fields (or accepts a pre-built budget
    from the runtime budget update), evaluates all conditions,
    and returns a typed TerminationDecision. This is the main
    integration point for the V2 turn pipeline.

    Phase 4.3.2: accepts an optional ``budget`` parameter. When provided
    (i.e., the caller has already run the runtime budget update), this
    function uses it directly rather than rebuilding from scratch.

    The decision is transient — it is NOT persisted to the database
    unless the approved implementation plan explicitly requires it.
    The TurnController reads the decision and acts on it within
    the current turn lifecycle.
    """
    started = datetime.now(UTC)

    if budget is None:
        # Legacy path: build from session fields
        budget = build_budget_from_session(
            depth=depth,
            elapsed_turns=elapsed_turns,
            started_at=started_at,
            paused_seconds=paused_seconds,
            safety_max_turns=safety_max_turns,
        )

    engine = TerminationEngine()
    decision = engine.evaluate(
        budget=budget,
        plan=plan,
        analysis_quality=analysis_quality,
        user_requested_end=user_requested_end,
        system_error=system_error,
        cost_cap_reached=cost_cap_reached,
        guardrail_stop=guardrail_stop,
    )

    elapsed_ms = int((datetime.now(UTC) - started).total_seconds() * 1000)

    # Log for observability (never expose to candidate)
    logger.info(
        "TerminationEngine session=%s should_terminate=%s reason=%s authority=%s "
        "elapsed_ms=%d elapsed_min=%.1f elapsed_turns=%d",
        session_id,
        decision.should_terminate,
        decision.reason,
        decision.authority,
        elapsed_ms,
        budget.elapsed_minutes,
        budget.elapsed_turns,
    )

    return decision
