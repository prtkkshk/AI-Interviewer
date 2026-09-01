"""V2 API Contract Schemas.

Public request/response models for the V2 interview engine API boundary.
These schemas define what the client may send and what it may receive.
Internal state (TurnAnalysis, PlannerDecision, DifficultyVector internals,
hidden root cause, critic reasoning, budget mechanics, etc.) is explicitly excluded.

Phase 1.3 — Contract scaffolding only. No engine services behind these yet.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Enums (string-typed for wire serialization, internal-only where marked)
# ---------------------------------------------------------------------------

# Public — candidate-facing depth label
InterviewDepth = Literal["short", "medium", "complete", "expert"]

# Public — candidate-facing modality
InterviewModality = Literal["text", "voice"]

# Public — candidate-facing difficulty label
DifficultyLabel = Literal["beginner", "standard", "hard", "expert"]

# Internal — used by planner/analyzer, never exposed
# DifficultyVector lives in app.schemas.difficulty and stays internal.


# ---------------------------------------------------------------------------
# V2 Interview Creation — Request
# ---------------------------------------------------------------------------


class V2CreateInterviewRequest(BaseModel):
    """Request to create a V2 interview session.

    Mirrors V1's CreateSessionRequest shape but adds V2-specific
    configuration fields (depth, modality, starting difficulty).

    The server owns: blueprint generation, budget allocation,
    difficulty vector computation, and all internal state.
    """

    model_config = ConfigDict(extra="forbid")

    role: str = Field(
        default="pm",
        description="Target role: 'pm' or 'ai_pm'",
    )
    mode: str = Field(
        default="standard",
        description="Interview mode: 'standard', 'product_sense', 'metrics', 'behavioral'",
    )
    depth: InterviewDepth = Field(
        default="medium",
        description="Interview depth: 'short' (~20 min), 'medium' (~30 min), 'complete' (~60 min), 'expert' (~60 min)",
    )
    starting_difficulty: DifficultyLabel = Field(
        default="standard",
        description="Starting difficulty label. Server adjusts internally.",
    )
    modality: InterviewModality = Field(
        default="text",
        description="Interview modality: 'text' or 'voice'",
    )
    profile_id: str | None = Field(
        default=None,
        description="Approved candidate profile ID. Server loads snapshot.",
    )
    jd_text: str | None = Field(
        default=None,
        description="Optional job description text. Server wraps as untrusted data.",
    )


# ---------------------------------------------------------------------------
# V2 Session — Public Response
# ---------------------------------------------------------------------------


class V2SessionTurnResponse(BaseModel):
    """Candidate-safe session turn for turns list."""

    model_config = ConfigDict(extra="forbid")

    id: str
    index: int
    turn_type: str
    question_text: str
    answer_text: str | None = None
    asked_at: datetime
    answered_at: datetime | None = None


class V2SessionResponse(BaseModel):
    """Public-facing session information.

    Contains only candidate-visible data. No internal state, no blueprint
    internals, no difficulty vector dimensions, no budget mechanics.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(description="Session ID")
    status: str = Field(description="Session status: created, in_progress, completed, abandoned")
    mode: str = Field(description="Interview mode")
    role: str = Field(description="Target role")
    depth: str = Field(description="Interview depth label")
    difficulty_label: str = Field(description="Current difficulty label")
    modality: str = Field(description="Interview modality")
    target_duration_minutes: int = Field(description="Target duration in minutes")
    current_turn_index: int = Field(description="Current turn index (0-based)")
    total_turns_completed: int = Field(description="Total turns answered")
    max_turns: int = Field(description="Maximum allowed turns")
    status_message: str = Field(default="", description="Candidate-facing status message")
    created_at: datetime = Field(description="Session creation timestamp")
    started_at: datetime | None = Field(default=None, description="Session start timestamp")
    ended_at: datetime | None = Field(default=None, description="Session end timestamp")
    termination_reason: str | None = Field(default=None, description="Candidate-safe termination reason")
    turns: list[V2SessionTurnResponse] = Field(default_factory=list, description="Session turns")


# ---------------------------------------------------------------------------
# V2 Session — List Response
# ---------------------------------------------------------------------------


class V2SessionListItem(BaseModel):
    """Summary of a V2 session for list views."""

    model_config = ConfigDict(extra="forbid")

    id: str
    status: str
    mode: str
    role: str
    depth: str
    difficulty_label: str
    modality: str
    total_turns_completed: int
    created_at: datetime
    started_at: datetime | None = None
    ended_at: datetime | None = None


class V2SessionListResponse(BaseModel):
    """List of V2 sessions."""

    model_config = ConfigDict(extra="forbid")

    items: list[V2SessionListItem]


# ---------------------------------------------------------------------------
# V2 Turn — Submission Request
# ---------------------------------------------------------------------------


class V2SubmitTurnRequest(BaseModel):
    """Candidate's turn submission.

    The client may only provide:
    - The answer text (or audio reference for voice)
    - A client turn ID for idempotency

    The client must NOT provide:
    - Coverage, difficulty vector, planner decision, termination reason,
      critic decision, or any hidden state. These are server-owned.
    """

    model_config = ConfigDict(extra="forbid")

    answer_text: str = Field(
        min_length=0,
        max_length=20000,
        description=(
            "Candidate's answer. An empty string is the opening-question bootstrap "
            "the frontend sends when it lands on a fresh session; TurnController "
            "handles it via _bootstrap_opening_question."
        ),
    )
    client_turn_id: str | None = Field(
        default=None,
        max_length=64,
        description="Client-generated turn ID for idempotency. Server deduplicates.",
    )


# ---------------------------------------------------------------------------
# V2 Session — Lifecycle Control (Pause/Resume/End)
# ---------------------------------------------------------------------------


class V2PauseSessionRequest(BaseModel):
    """Request to pause an in-progress session."""

    model_config = ConfigDict(extra="forbid")

    reason: str | None = Field(
        default=None,
        max_length=500,
        description="Optional reason for pausing",
    )


class V2PauseSessionResponse(BaseModel):
    """Response after pausing a session."""

    model_config = ConfigDict(extra="forbid")

    session: V2SessionResponse = Field(description="Updated session state")
    paused_at: datetime = Field(description="Timestamp when session was paused")
    status_message: str = Field(default="", description="Candidate-facing status message")


class V2ResumeSessionRequest(BaseModel):
    """Request to resume a paused session."""

    model_config = ConfigDict(extra="forbid")


class V2ResumeSessionResponse(BaseModel):
    """Response after resuming a session."""

    model_config = ConfigDict(extra="forbid")

    session: V2SessionResponse = Field(description="Updated session state")
    resumed_at: datetime = Field(description="Timestamp when session was resumed")
    status_message: str = Field(default="", description="Candidate-facing status message")


class V2EndSessionRequest(BaseModel):
    """Request to end a session early (candidate-initiated)."""

    model_config = ConfigDict(extra="forbid")

    reason: str | None = Field(
        default=None,
        max_length=500,
        description="Optional reason for ending early",
    )


class V2EndSessionResponse(BaseModel):
    """Response after ending a session early."""

    model_config = ConfigDict(extra="forbid")

    session: V2SessionResponse = Field(description="Final session state")
    ended_at: datetime = Field(description="Timestamp when session was ended")
    termination_reason: str = Field(description="Termination reason (candidate-safe)")
    status_message: str = Field(default="", description="Candidate-facing status message")


# ---------------------------------------------------------------------------
# V2 Turn — Response
# ---------------------------------------------------------------------------


class V2TurnResponse(BaseModel):
    """Response after a candidate submits a turn.

    Contains the accepted turn status, the next assistant question,
    safe progress information, and termination status.

    Does NOT expose: TurnAnalysis, PlannerDecision, DifficultyVector
    internals, budget mechanics, critic reasoning, or internal prompts.
    """

    model_config = ConfigDict(extra="forbid")

    # Turn acceptance
    turn_accepted: bool = Field(description="Whether the turn was accepted")
    client_turn_id: str | None = Field(default=None, description="Echo of client turn ID")
    turn_index: int = Field(description="Server-assigned turn index")

    # Session progress
    session: V2SessionResponse = Field(description="Updated session state")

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

    # Status
    status_message: str = Field(default="", description="Candidate-facing status message")


# ---------------------------------------------------------------------------
# V2 Voice — Request Contracts (Phase 7 implementation, contracts only)
# ---------------------------------------------------------------------------


class V2AudioTurnRequest(BaseModel):
    """Voice turn submission.

    For Phase 7 voice implementation. Contracts defined now for API stability.
    Actual STT/TTS providers are NOT implemented in Phase 1.3.
    """

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(description="Session ID")
    audio_data: str | None = Field(default=None, description="Base64-encoded audio payload")
    audio_file_ref: str | None = Field(default=None, description="Reference to stored audio file")
    mime_type: str = Field(default="audio/webm", description="Audio MIME type")
    language: str = Field(default="en", description="Language code")
    client_turn_id: str | None = Field(default=None, description="Client turn ID for idempotency")


class V2AudioTurnResponse(BaseModel):
    """Response after audio submission.

    Contains STT result metadata (safe) and the next question.
    Does NOT expose: STT provider internals, model names, or raw confidence scores.
    """

    model_config = ConfigDict(extra="forbid")

    turn_accepted: bool
    transcript_text: str = Field(description="What the candidate said (after STT)")
    turn_index: int
    session: V2SessionResponse
    next_question: str | None = None
    next_question_audio_b64: str | None = Field(
        default=None, description="Base64-encoded audio of the next question"
    )
    next_question_audio_mime: str | None = Field(
        default=None, description="MIME type of the next question audio"
    )
    is_finished: bool = False
    status_message: str = ""


# ---------------------------------------------------------------------------
# V2 Voice — PTT Control Contracts
# ---------------------------------------------------------------------------


class V2PTTStartRequest(BaseModel):
    """Prepare for a push-to-talk voice turn.

    Server signals readiness (STT configured, TTS warmed up).
    Client then records audio and submits via V2AudioTurnRequest.
    """

    model_config = ConfigDict(extra="forbid")

    session_id: str


class V2PTTStartResponse(BaseModel):
    """Server readiness for PTT turn."""

    model_config = ConfigDict(extra="forbid")

    ready: bool = Field(description="Whether voice turn is ready")
    session_id: str
    turn_index: int
    stt_language: str = "en"
    max_audio_duration_seconds: int = 120
    status_message: str = ""


# ---------------------------------------------------------------------------
# V2 SSE Event — Streaming Contract
# ---------------------------------------------------------------------------


class V2SSEEvent(BaseModel):
    """Base SSE event for V2 streaming.

    The streaming lifecycle follows:
    1. session.created — session established
    2. turn.started — server begins processing
    3. question.generating — question generation started
    4. question.token — individual token streamed
    5. question.complete — question finalized
    6. OR question.fallback — fell back to seed bank
    7. turn.completed — turn fully resolved
    8. termination.warning — may terminate soon (optional)
    9. termination.final — session ended
    10. error — recoverable or fatal error

    Internal-only events (cost.update, heartbeat) are NOT part of the
    public contract. cost.update remains internal unless product
    requirements explicitly make it user-visible.
    """

    model_config = ConfigDict(extra="forbid")

    event: str = Field(description="Event type identifier")
    session_id: str
    sequence: int = Field(default=0, description="Monotonically increasing sequence number")
    timestamp: str = Field(default="", description="ISO 8601 timestamp")


class V2SSEStatusEvent(V2SSEEvent):
    """General status update."""

    event: Literal["status"] = "status"
    status: str
    message: str | None = None
    progress: float | None = Field(default=None, ge=0.0, le=1.0)


class V2SSESessionCreatedEvent(V2SSEEvent):
    """Session created and first question ready."""

    event: Literal["session.created"] = "session.created"
    role: str
    mode: str
    depth: str
    target_turns: int
    first_question: str


class V2SSETurnStartedEvent(V2SSEEvent):
    """Server began processing a turn."""

    event: Literal["turn.started"] = "turn.started"
    turn_index: int
    turn_type: str = "main"


class V2SSEQuestionGeneratingEvent(V2SSEEvent):
    """Question generation started."""

    event: Literal["question.generating"] = "question.generating"
    turn_index: int


class V2SSEQuestionTokenEvent(V2SSEEvent):
    """Single token from streaming question generation."""

    event: Literal["question.token"] = "question.token"
    token: str
    turn_index: int
    accumulated_text: str


class V2SSEQuestionCompleteEvent(V2SSEEvent):
    """Question generation completed and validated."""

    event: Literal["question.complete"] = "question.complete"
    turn_index: int
    question_text: str


class V2SSEQuestionFallbackEvent(V2SSEEvent):
    """Question generation fell back to seed bank."""

    event: Literal["question.fallback"] = "question.fallback"
    turn_index: int
    question_text: str
    fallback_reason: str


class V2SSETurnCompletedEvent(V2SSEEvent):
    """Turn fully resolved."""

    event: Literal["turn.completed"] = "turn.completed"
    turn_index: int
    turn_type: str
    question_text: str
    answer_text: str


class V2SSETerminationWarningEvent(V2SSEEvent):
    """Warning that session may terminate soon."""

    event: Literal["termination.warning"] = "termination.warning"
    reason: str
    estimated_turns_remaining: int
    message: str


class V2SSETerminationFinalEvent(V2SSEEvent):
    """Session terminated."""

    event: Literal["termination.final"] = "termination.final"
    reason: str
    final_turn_index: int
    total_turns: int
    termination_summary: str


class V2SSEErrorEvent(V2SSEEvent):
    """Error occurred."""

    event: Literal["error"] = "error"
    error_code: str
    message: str
    recoverable: bool = True


# Union type for all V2 public SSE events
V2SSEEventUnion = (
    V2SSEStatusEvent
    | V2SSESessionCreatedEvent
    | V2SSETurnStartedEvent
    | V2SSEQuestionGeneratingEvent
    | V2SSEQuestionTokenEvent
    | V2SSEQuestionCompleteEvent
    | V2SSEQuestionFallbackEvent
    | V2SSETurnCompletedEvent
    | V2SSETerminationWarningEvent
    | V2SSETerminationFinalEvent
    | V2SSEErrorEvent
)
