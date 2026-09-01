"""V2 Termination schema.

Typed termination information supporting approved reasons.
The LLM is NEVER the authoritative termination mechanism.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class TerminationReason(StrEnum):
    """Approved termination reasons."""

    EVIDENCE_SUFFICIENT = "evidence_sufficient"
    TARGET_DURATION_REACHED = "target_duration_reached"
    HARD_MAX_REACHED = "hard_max_reached"
    USER_ENDED = "user_ended"
    COST_CAP = "cost_cap"
    SAFETY_TURN_BUDGET = "safety_turn_budget"
    SYSTEM_ERROR = "system_error"
    GUARDRAIL_STOP = "guardrail_stop"


class TerminationAuthority(StrEnum):
    """Who/what has authority to terminate."""

    DETERMINISTIC = "deterministic"  # Code-level check (budget, turns, criteria)
    ADVISORY = "advisory"  # LLM recommendation, code decides
    USER = "user"  # Explicit user action


class TerminationDecision(BaseModel):
    """A termination decision with authority and rationale."""

    model_config = ConfigDict(extra="ignore")

    should_terminate: bool = False
    reason: TerminationReason | None = None
    authority: TerminationAuthority = TerminationAuthority.DETERMINISTIC
    rationale: str = ""
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    # For advisory decisions, the recommending component
    recommender: str | None = None  # "planner" | "interviewer" | "critic" | "budget"

    # Metadata
    decided_at: str = ""
    session_elapsed_minutes: float = 0.0
    session_elapsed_turns: int = 0


class TerminationWarning(BaseModel):
    """A warning that termination may be imminent."""

    model_config = ConfigDict(extra="ignore")

    reason: TerminationReason
    estimated_turns_remaining: int
    estimated_minutes_remaining: float
    message: str = ""
    issued_at: str = ""


class TerminationResult(BaseModel):
    """Final termination result for persistence/API."""

    model_config = ConfigDict(extra="ignore")

    session_id: str
    reason: TerminationReason
    authority: TerminationAuthority
    final_turn_index: int
    total_turns: int
    total_duration_minutes: float
    total_cost_usd: float = 0.0
    termination_summary: str = ""
    decided_at: str = ""


class TerminationCheckInput(BaseModel):
    """Input for termination check."""

    model_config = ConfigDict(extra="ignore")

    session_id: str
    budget: dict[str, Any]  # InterviewBudget
    coverage_state: dict[str, dict]
    interview_plan: dict[str, Any]
    last_turn_analysis: dict[str, Any] | None = None
    user_requested_end: bool = False
    system_error: str | None = None
    cost_cap_reached: bool = False
    guardrail_flags: list[dict] = Field(default_factory=list)
