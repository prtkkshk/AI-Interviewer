"""V2 TurnController contract schemas.

Typed input/output for the V2 TurnController orchestration boundary.
The Controller receives a clean input and returns a candidate-safe public output.
Internal component outputs (TurnAnalysis, PlannerDecision, CriticResult) are
orchestrated inside the Controller and NEVER exposed through the public output.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# TurnController Output — the ONLY thing the router sees
# ---------------------------------------------------------------------------


class V2TurnOutput(BaseModel):
    """Public candidate-safe output from the TurnController.

    Contains exactly what the client needs:
    - turn acceptance confirmation
    - next candidate-facing question
    - session progress
    - termination status

    Does NOT contain:
    - TurnAnalysis, PlannerDecision, CriticResult
    - analyzer metadata, planner rationale, critic reasoning
    - model names, prompt versions, cost, retry counts
    - hidden Metrics root cause, evaluator state
    """

    model_config = ConfigDict(extra="forbid")

    # Turn acceptance
    turn_accepted: bool = Field(description="Whether the turn was accepted")
    client_turn_id: str | None = Field(default=None, description="Echo of client turn ID")
    turn_index: int = Field(description="Server-assigned turn index")

    # Session summary (candidate-safe)
    session_id: str = Field(description="Session ID")
    session_status: str = Field(description="Session status")
    session_mode: str = Field(description="Interview mode")
    session_role: str = Field(description="Target role")
    session_depth: str = Field(description="Interview depth label")
    session_difficulty_label: str = Field(description="Current difficulty label")
    session_modality: str = Field(description="Interview modality")
    session_target_duration_minutes: int = Field(description="Target duration in minutes")
    session_current_turn_index: int = Field(description="Current turn index (0-based)")
    session_total_turns_completed: int = Field(description="Total turns answered")
    session_max_turns: int = Field(description="Maximum allowed turns")
    session_status_message: str = Field(default="", description="Candidate-facing status")
    session_created_at: Any = Field(description="Session creation timestamp")
    session_started_at: Any = Field(default=None, description="Session start timestamp")
    session_ended_at: Any = Field(default=None, description="Session end timestamp")

    # Next question (if interview continues)
    next_question: str | None = Field(
        default=None, description="Next question text, null if finished"
    )
    next_question_id: str | None = Field(default=None, description="Next question identifier")
    next_turn_type: str | None = Field(
        default=None, description="Next turn type: main, follow_up, etc."
    )

    # Termination
    is_finished: bool = Field(description="Whether the interview is complete")
    termination_reason: str | None = Field(
        default=None,
        description="Termination reason if finished. Candidate-safe wording.",
    )
    termination_warning: str | None = Field(
        default=None,
        description="Warning message if termination conditions are approaching. Candidate-safe.",
    )

    # Status
    status_message: str = Field(default="", description="Candidate-facing status message")
