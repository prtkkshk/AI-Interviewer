from __future__ import annotations

from datetime import datetime
from uuid import uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from app.db import Base, utcnow
from app.models.enums import SessionStatus


class InterviewSession(Base):
    __tablename__ = "interview_sessions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: uuid4().hex)
    # Present from the first migration. Auth arrives in Phase 8; isolation is designed in now.
    user_id: Mapped[str] = mapped_column(String(64), ForeignKey("users.id"), index=True)
    role: Mapped[str] = mapped_column(String(64))
    mode: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(64), default=SessionStatus.CREATED)
    profile_snapshot: Mapped[dict | None] = mapped_column(JSON, default=None)
    target_turns: Mapped[int] = mapped_column(Integer, default=6)
    model_profile: Mapped[str] = mapped_column(String(64), default="fast")
    model_name: Mapped[str] = mapped_column(String(120), default="")
    total_cost_usd: Mapped[float] = mapped_column(Float, default=0.0, server_default="0.0")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, default=None)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime, default=None)

    # V2 fields — additive, nullable for V1 compatibility
    depth: Mapped[str | None] = mapped_column(String(64), default=None)
    modality: Mapped[str | None] = mapped_column(String(64), default=None)
    difficulty_label: Mapped[str | None] = mapped_column(String(64), default=None)
    difficulty_vector: Mapped[dict | None] = mapped_column(JSON, default=None)
    blueprint_id: Mapped[str | None] = mapped_column(String(64), default=None)
    target_duration_min: Mapped[int | None] = mapped_column(Integer, default=None)
    hard_max_duration_min: Mapped[int | None] = mapped_column(Integer, default=None)
    safety_max_turns: Mapped[int | None] = mapped_column(Integer, default=None)
    termination_reason: Mapped[str | None] = mapped_column(String(64), default=None)
    paused_seconds: Mapped[int] = mapped_column(Integer, default=0)
    paused_at: Mapped[datetime | None] = mapped_column(DateTime, default=None)

    turns: Mapped[list[SessionTurn]] = relationship(
        back_populates="session",
        order_by="SessionTurn.index",
        cascade="all, delete-orphan",
    )
    state: Mapped[SessionState | None] = relationship(
        back_populates="session", uselist=False, cascade="all, delete-orphan"
    )
    blueprint: Mapped[InterviewBlueprint | None] = relationship(
        back_populates="session", uselist=False, cascade="all, delete-orphan"
    )
    turn_analyses: Mapped[list[TurnAnalysis]] = relationship(
        back_populates="session",
        order_by="TurnAnalysis.turn_index",
        cascade="all, delete-orphan",
    )
    audio_turns: Mapped[list[AudioTurn]] = relationship(
        back_populates="session",
        order_by="AudioTurn.turn_index",
        cascade="all, delete-orphan",
    )


class SessionTurn(Base):
    __tablename__ = "session_turns"
    __table_args__ = (
        UniqueConstraint("session_id", "index", name="uq_session_turns_session_id_index"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: uuid4().hex)
    session_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("interview_sessions.id", ondelete="CASCADE"), index=True
    )
    user_id: Mapped[str] = mapped_column(String(64), ForeignKey("users.id"), index=True)
    index: Mapped[int] = mapped_column(Integer)
    turn_type: Mapped[str] = mapped_column(String(64))

    @validates("turn_type")
    def _clean_turn_type(self, _key: str, value: str) -> str:
        # The model sometimes echoes a whole option list ("a|b|c"); keep the first option.
        value = (value or "main").split("|")[0].strip() or "main"
        return value[:60]
    question_id: Mapped[str | None] = mapped_column(String(64), default=None)
    scenario_id: Mapped[str | None] = mapped_column(String(64), default=None)
    question_text: Mapped[str] = mapped_column(Text)
    answer_text: Mapped[str | None] = mapped_column(Text, default=None)
    asked_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    answered_at: Mapped[datetime | None] = mapped_column(DateTime, default=None)
    latency_ms: Mapped[int | None] = mapped_column(Integer, default=None)

    # V2 fields — additive, nullable for V1 compatibility
    modality: Mapped[str | None] = mapped_column(String(64), default=None)
    target_dimension: Mapped[str | None] = mapped_column(String(64), default=None)
    move_type: Mapped[str | None] = mapped_column(String(64), default=None)
    objective: Mapped[str | None] = mapped_column(Text, default=None)
    difficulty_snapshot: Mapped[dict | None] = mapped_column(JSON, default=None)
    turn_status: Mapped[str | None] = mapped_column(String(64), default=None)
    total_latency_ms: Mapped[int | None] = mapped_column(Integer, default=None)
    first_token_latency_ms: Mapped[int | None] = mapped_column(Integer, default=None)
    first_audio_latency_ms: Mapped[int | None] = mapped_column(Integer, default=None)
    client_turn_id: Mapped[str | None] = mapped_column(String(64), default=None)

    session: Mapped[InterviewSession] = relationship(back_populates="turns")
    analysis: Mapped[TurnAnalysis | None] = relationship(
        back_populates="turn", uselist=False, cascade="all, delete-orphan"
    )
    audio: Mapped[AudioTurn | None] = relationship(
        back_populates="turn", uselist=False, cascade="all, delete-orphan"
    )


class SessionState(Base):
    """Hidden state. Deliberately a separate table with a separate accessor so that
    "the evaluator must never read this" is enforceable at the data-access layer
    (design.md s4.1, s5.1). It has no serializer and no API surface.
    """

    __tablename__ = "session_state"

    session_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("interview_sessions.id", ondelete="CASCADE"), primary_key=True
    )
    pushback_state: Mapped[dict] = mapped_column(JSON, default=dict)
    scenario_state: Mapped[dict] = mapped_column(JSON, default=dict)
    follow_up_queue: Mapped[list] = mapped_column(JSON, default=list)
    guardrail_counters: Mapped[dict] = mapped_column(JSON, default=dict)
    follow_up_used: Mapped[bool] = mapped_column(Boolean, default=False)
    interview_plan: Mapped[dict | None] = mapped_column(JSON, default=None)

    # V2 fields — additive, stored in the existing JSON plan/state object
    # These are not separate columns to avoid a parallel persistence system
    # per the task requirements: "Where the repository already uses a JSON plan/state object,
    # add V2 state fields there rather than creating parallel persistence systems."
    # The following fields are stored within interview_plan JSON:
    # - interview_objective (str)
    # - weakness_focus (list[str])
    # - strength_evidence (list[str])
    # - emergent_targets (list[dict])
    # - active_follow_up_chain (dict)
    # - budget_state (dict)
    # - recent_dimension (str)
    # - planner_last_decision (dict)
    # - termination_advisor_status (dict)

    session: Mapped[InterviewSession] = relationship(back_populates="state")


class InterviewBlueprint(Base):
    """V2 Interview Blueprint — planning prior generated from approved profile + JD."""
    __tablename__ = "interview_blueprints"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: uuid4().hex)
    session_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("interview_sessions.id", ondelete="CASCADE"), unique=True, index=True
    )
    user_id: Mapped[str] = mapped_column(String(64), ForeignKey("users.id"), index=True)
    role: Mapped[str] = mapped_column(String(64))
    mode: Mapped[str] = mapped_column(String(64))

    # Profile revision reference
    profile_revision_id: Mapped[str | None] = mapped_column(String(64), default=None)
    profile_version: Mapped[int] = mapped_column(Integer, default=1)
    jd_version: Mapped[int] = mapped_column(Integer, default=1)

    # Role requirements
    jd_requirements: Mapped[dict] = mapped_column(JSON, default=dict)
    must_have_competencies: Mapped[list] = mapped_column(JSON, default=list)
    nice_to_have_competencies: Mapped[list] = mapped_column(JSON, default=list)

    # Candidate analysis
    candidate_evidence: Mapped[dict] = mapped_column(JSON, default=dict)
    candidate_gaps: Mapped[list] = mapped_column(JSON, default=list)
    competency_priorities: Mapped[list] = mapped_column(JSON, default=list)

    # Difficulty & depth
    difficulty_floor: Mapped[int] = mapped_column(Integer, default=1)
    recommended_depth: Mapped[str] = mapped_column(String(64), default="medium")
    estimated_duration_minutes: Mapped[int] = mapped_column(Integer, default=30)

    # Mode-specific guidance
    mode_specific_notes: Mapped[dict] = mapped_column(JSON, default=dict)

    # Metadata
    source_model: Mapped[str] = mapped_column(String(120), default="")
    source_prompt_version: Mapped[int] = mapped_column(Integer, default=1)
    is_fallback: Mapped[bool] = mapped_column(Boolean, default=False)
    fallback_reason: Mapped[str | None] = mapped_column(Text, default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    session: Mapped[InterviewSession] = relationship(back_populates="blueprint")


class TurnAnalysis(Base):
    """V2 Turn Analysis — internal interview-engine state, never exposed to evaluator."""
    __tablename__ = "turn_analysis"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: uuid4().hex)
    session_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("interview_sessions.id", ondelete="CASCADE"), index=True
    )
    user_id: Mapped[str] = mapped_column(String(64), ForeignKey("users.id"), index=True)
    turn_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("session_turns.id", ondelete="CASCADE"), unique=True, index=True
    )
    turn_index: Mapped[int] = mapped_column(Integer)

    # Coverage classification
    coverage_classifications: Mapped[list] = mapped_column(JSON, default=list)
    overall_turn_quality: Mapped[str] = mapped_column(String(64), default="adequate")

    # Signal extraction
    strength_signals: Mapped[list] = mapped_column(JSON, default=list)
    weakness_signals: Mapped[list] = mapped_column(JSON, default=list)
    uncertainty_signals: Mapped[list] = mapped_column(JSON, default=list)
    contradiction_flags: Mapped[list] = mapped_column(JSON, default=list)
    emergent_targets: Mapped[list] = mapped_column(JSON, default=list)

    # Mode-specific signals
    mode_specific_signals: Mapped[dict] = mapped_column(JSON, default=dict)

    # Difficulty snapshot at this turn
    difficulty_snapshot: Mapped[dict] = mapped_column(JSON, default=dict)

    # Metadata
    analyzer_model: Mapped[str] = mapped_column(String(120), default="")
    analyzer_prompt_version: Mapped[int] = mapped_column(Integer, default=1)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    analyzed_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    session: Mapped[InterviewSession] = relationship(back_populates="turn_analyses")
    turn: Mapped[SessionTurn] = relationship(back_populates="analysis")


class AudioTurn(Base):
    """V2 Audio Turn metadata — voice turn metadata only, no raw audio storage."""
    __tablename__ = "audio_turns"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: uuid4().hex)
    session_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("interview_sessions.id", ondelete="CASCADE"), index=True
    )
    user_id: Mapped[str] = mapped_column(String(64), ForeignKey("users.id"), index=True)
    turn_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("session_turns.id", ondelete="CASCADE"), unique=True, index=True
    )
    turn_index: Mapped[int] = mapped_column(Integer)

    # Modality
    modality: Mapped[str] = mapped_column(String(64), default="text")

    # STT metadata
    stt_provider: Mapped[str | None] = mapped_column(String(64), default=None)
    stt_model: Mapped[str | None] = mapped_column(String(64), default=None)
    stt_latency_ms: Mapped[int | None] = mapped_column(Integer, default=None)
    stt_confidence: Mapped[float | None] = mapped_column(Float, default=None)

    # TTS metadata
    tts_provider: Mapped[str | None] = mapped_column(String(64), default=None)
    tts_model: Mapped[str | None] = mapped_column(String(64), default=None)
    tts_voice: Mapped[str | None] = mapped_column(String(64), default=None)
    tts_first_audio_latency_ms: Mapped[int | None] = mapped_column(Integer, default=None)
    tts_total_latency_ms: Mapped[int | None] = mapped_column(Integer, default=None)
    tts_latency_ms: Mapped[int | None] = mapped_column(Integer, default=None)

    # Audio metadata
    audio_duration_ms: Mapped[int | None] = mapped_column(Integer, default=None)
    audio_mime_type: Mapped[str | None] = mapped_column(String(64), default=None)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    session: Mapped[InterviewSession] = relationship(back_populates="audio_turns")
    turn: Mapped[SessionTurn] = relationship(back_populates="audio")
