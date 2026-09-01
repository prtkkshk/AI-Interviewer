from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from app.models.enums import Mode, Role


class CreateSessionRequest(BaseModel):
    role: Role = Role.PM
    mode: Mode = Mode.STANDARD
    target_turns: int = Field(default=6, ge=5, le=8)
    profile_id: str | None = None


class SubmitAnswerRequest(BaseModel):
    answer_text: str = Field(min_length=1, max_length=20000)


class TurnOut(BaseModel):
    id: str
    index: int
    turn_type: str
    question_text: str
    answer_text: str | None
    asked_at: datetime
    answered_at: datetime | None


class SessionOut(BaseModel):
    """Built from PublicTranscript. Hidden state has no serializer anywhere in the app."""

    id: str
    role: str
    mode: str
    status: str
    target_turns: int
    answered_count: int
    current_index: int
    model_name: str
    created_at: datetime
    started_at: datetime | None = None
    ended_at: datetime | None = None
    turns: list[TurnOut]
    revealed_findings: list[str] = Field(default_factory=list)
    depth: str | None = None
    difficulty_label: str | None = None
    modality: str | None = None
    target_duration_minutes: int | None = None
    max_turns: int | None = None
    status_message: str | None = None
    total_turns_completed: int | None = None
    termination_reason: str | None = None


class SubmitAnswerResponse(BaseModel):
    session: SessionOut
    next_turn: TurnOut | None
    finished: bool
