"""Phase 1.2 persistence verification tests for V2 models.

Tests InterviewBlueprint, TurnAnalysis, AudioTurn models:
- CRUD (create, persist, retrieve)
- Session and turn associations
- User ownership / scoping
- Required vs nullable fields
- JSON / structured fields
- Relationship behavior (cascade, back_populates)
- Uniqueness constraints
- V1 compatibility (legacy sessions/turns without V2 fields)

All tests use the in-memory SQLite ``db`` fixture from conftest.py.
"""

from __future__ import annotations

import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models import (
    AudioTurn,
    InterviewBlueprint,
    InterviewSession,
    SessionState,
    SessionTurn,
    TurnAnalysis,
)
from tests.conftest import OTHER_USER_ID, TEST_USER_ID

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _create_session(db: Session, user_id: str = TEST_USER_ID) -> InterviewSession:
    session = InterviewSession(
        user_id=user_id,
        role="pm",
        mode="standard",
        target_turns=6,
    )
    db.add(session)
    db.flush()
    return session


def _create_turn(db: Session, session: InterviewSession, index: int = 0) -> SessionTurn:
    turn = SessionTurn(
        session_id=session.id,
        user_id=session.user_id,
        index=index,
        turn_type="main",
        question_text="What product do you admire and why?",
    )
    db.add(turn)
    db.flush()
    return turn


def _create_blueprint(db: Session, session: InterviewSession) -> InterviewBlueprint:
    bp = InterviewBlueprint(
        session_id=session.id,
        user_id=session.user_id,
        role="pm",
        mode="standard",
    )
    db.add(bp)
    db.flush()
    return bp


def _create_turn_analysis(db: Session, session: InterviewSession, turn: SessionTurn) -> TurnAnalysis:
    ta = TurnAnalysis(
        session_id=session.id,
        user_id=session.user_id,
        turn_id=turn.id,
        turn_index=turn.index,
    )
    db.add(ta)
    db.flush()
    return ta


def _create_audio_turn(db: Session, session: InterviewSession, turn: SessionTurn) -> AudioTurn:
    at = AudioTurn(
        session_id=session.id,
        user_id=session.user_id,
        turn_id=turn.id,
        turn_index=turn.index,
    )
    db.add(at)
    db.flush()
    return at


# ============================================================================
# InterviewBlueprint tests
# ============================================================================

class TestInterviewBlueprint:
    """InterviewBlueprint CRUD, associations, user ownership, fields, constraints."""

    def test_create_and_persist(self, db: Session):
        session = _create_session(db)
        bp = _create_blueprint(db, session)
        db.commit()

        loaded = db.query(InterviewBlueprint).filter_by(id=bp.id).one()
        assert loaded is not None
        assert loaded.id == bp.id

    def test_session_association(self, db: Session):
        session = _create_session(db)
        _create_blueprint(db, session)
        db.commit()

        loaded = db.query(InterviewBlueprint).filter_by(session_id=session.id).one()
        assert loaded.session_id == session.id

    def test_user_ownership(self, db: Session):
        session = _create_session(db)
        bp = _create_blueprint(db, session)
        db.commit()

        loaded = db.query(InterviewBlueprint).filter_by(id=bp.id).one()
        assert loaded.user_id == TEST_USER_ID

    def test_required_fields(self, db: Session):
        session = _create_session(db)
        bp = InterviewBlueprint(
            session_id=session.id,
            user_id=session.user_id,
            role="pm",
            mode="standard",
        )
        db.add(bp)
        db.commit()
        assert bp.role == "pm"
        assert bp.mode == "standard"

    def test_nullable_v2_fields_default_to_none(self, db: Session):
        session = _create_session(db)
        bp = _create_blueprint(db, session)
        db.commit()

        loaded = db.query(InterviewBlueprint).filter_by(id=bp.id).one()
        assert loaded.profile_revision_id is None
        assert loaded.fallback_reason is None

    def test_json_structured_fields(self, db: Session):
        session = _create_session(db)
        bp = InterviewBlueprint(
            session_id=session.id,
            user_id=session.user_id,
            role="pm",
            mode="standard",
            jd_requirements={"must_have": ["LLM experience"], "nice_to_have": ["SQL"]},
            must_have_competencies=["problem_framing", "metric_literacy"],
            nice_to_have_competencies=["tradeoff_awareness"],
            candidate_evidence={"re_1": "Built a recommendation system"},
            candidate_gaps=["no A/B testing experience"],
            competency_priorities=["problem_framing", "metric_literacy"],
            mode_specific_notes={"pushback_max": 3},
        )
        db.add(bp)
        db.commit()

        loaded = db.query(InterviewBlueprint).filter_by(id=bp.id).one()
        assert loaded.jd_requirements == {"must_have": ["LLM experience"], "nice_to_have": ["SQL"]}
        assert loaded.must_have_competencies == ["problem_framing", "metric_literacy"]
        assert loaded.nice_to_have_competencies == ["tradeoff_awareness"]
        assert loaded.candidate_evidence == {"re_1": "Built a recommendation system"}
        assert loaded.candidate_gaps == ["no A/B testing experience"]
        assert loaded.competency_priorities == ["problem_framing", "metric_literacy"]
        assert loaded.mode_specific_notes == {"pushback_max": 3}

    def test_fallback_marker(self, db: Session):
        session = _create_session(db)
        bp = InterviewBlueprint(
            session_id=session.id,
            user_id=session.user_id,
            role="pm",
            mode="standard",
            is_fallback=True,
            fallback_reason="LLM unavailable, using rule-based plan",
        )
        db.add(bp)
        db.commit()

        loaded = db.query(InterviewBlueprint).filter_by(id=bp.id).one()
        assert loaded.is_fallback is True
        assert loaded.fallback_reason == "LLM unavailable, using rule-based plan"

    def test_model_prompt_metadata(self, db: Session):
        session = _create_session(db)
        bp = InterviewBlueprint(
            session_id=session.id,
            user_id=session.user_id,
            role="pm",
            mode="standard",
            source_model="qwen2.5:3b-instruct-q4_K_M",
            source_prompt_version=2,
        )
        db.add(bp)
        db.commit()

        loaded = db.query(InterviewBlueprint).filter_by(id=bp.id).one()
        assert loaded.source_model == "qwen2.5:3b-instruct-q4_K_M"
        assert loaded.source_prompt_version == 2

    def test_difficulty_and_depth_fields(self, db: Session):
        session = _create_session(db)
        bp = InterviewBlueprint(
            session_id=session.id,
            user_id=session.user_id,
            role="pm",
            mode="standard",
            difficulty_floor=2,
            recommended_depth="deep",
            estimated_duration_minutes=25,
        )
        db.add(bp)
        db.commit()

        loaded = db.query(InterviewBlueprint).filter_by(id=bp.id).one()
        assert loaded.difficulty_floor == 2
        assert loaded.recommended_depth == "deep"
        assert loaded.estimated_duration_minutes == 25

    def test_unique_session_constraint(self, db: Session):
        session = _create_session(db)
        _create_blueprint(db, session)
        db.commit()

        # Second blueprint for the same session must fail (unique=True on session_id)
        dup = InterviewBlueprint(
            session_id=session.id,
            user_id=session.user_id,
            role="pm",
            mode="standard",
        )
        db.add(dup)
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

    def test_created_at_auto(self, db: Session):
        session = _create_session(db)
        bp = _create_blueprint(db, session)
        db.commit()

        loaded = db.query(InterviewBlueprint).filter_by(id=bp.id).one()
        assert loaded.created_at is not None

    def test_session_relationship_back_populates(self, db: Session):
        session = _create_session(db)
        bp = _create_blueprint(db, session)
        db.commit()

        db.refresh(session)
        assert session.blueprint is not None
        assert session.blueprint.id == bp.id

    def test_profile_version_fields(self, db: Session):
        session = _create_session(db)
        bp = InterviewBlueprint(
            session_id=session.id,
            user_id=session.user_id,
            role="pm",
            mode="standard",
            profile_revision_id="rev-abc-123",
            profile_version=3,
            jd_version=2,
        )
        db.add(bp)
        db.commit()

        loaded = db.query(InterviewBlueprint).filter_by(id=bp.id).one()
        assert loaded.profile_revision_id == "rev-abc-123"
        assert loaded.profile_version == 3
        assert loaded.jd_version == 2


# ============================================================================
# TurnAnalysis tests
# ============================================================================

class TestTurnAnalysis:
    """TurnAnalysis CRUD, associations, user ownership, fields, constraints."""

    def test_create_and_persist(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        ta = _create_turn_analysis(db, session, turn)
        db.commit()

        loaded = db.query(TurnAnalysis).filter_by(id=ta.id).one()
        assert loaded is not None
        assert loaded.id == ta.id

    def test_session_association(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        _create_turn_analysis(db, session, turn)
        db.commit()

        loaded = db.query(TurnAnalysis).filter_by(session_id=session.id).one()
        assert loaded.session_id == session.id

    def test_turn_association(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        _create_turn_analysis(db, session, turn)
        db.commit()

        loaded = db.query(TurnAnalysis).filter_by(turn_id=turn.id).one()
        assert loaded.turn_id == turn.id

    def test_user_ownership(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        ta = _create_turn_analysis(db, session, turn)
        db.commit()

        loaded = db.query(TurnAnalysis).filter_by(id=ta.id).one()
        assert loaded.user_id == TEST_USER_ID

    def test_coverage_status(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        ta = TurnAnalysis(
            session_id=session.id,
            user_id=session.user_id,
            turn_id=turn.id,
            turn_index=0,
            overall_turn_quality="strong",
            coverage_classifications=[
                {"dimension": "problem_framing", "assessed_quality": "strong"}
            ],
        )
        db.add(ta)
        db.commit()

        loaded = db.query(TurnAnalysis).filter_by(id=ta.id).one()
        assert loaded.overall_turn_quality == "strong"
        assert len(loaded.coverage_classifications) == 1
        assert loaded.coverage_classifications[0]["dimension"] == "problem_framing"

    def test_quality_category(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        ta = TurnAnalysis(
            session_id=session.id,
            user_id=session.user_id,
            turn_id=turn.id,
            turn_index=0,
            overall_turn_quality="weak",
        )
        db.add(ta)
        db.commit()

        loaded = db.query(TurnAnalysis).filter_by(id=ta.id).one()
        assert loaded.overall_turn_quality == "weak"

    def test_structured_analysis_fields(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        ta = TurnAnalysis(
            session_id=session.id,
            user_id=session.user_id,
            turn_id=turn.id,
            turn_index=0,
            strength_signals=["strong_metrics_reasoning", "clear_framing"],
            weakness_signals=["missed_tradeoffs"],
            uncertainty_signals=["unclear_prioritization"],
            contradiction_flags=[],
            emergent_targets=[{"dimension": "tradeoff_awareness", "reason": "candidate skipped"}],
            mode_specific_signals={"pushback_state": "PROBE_ASSUMPTION"},
        )
        db.add(ta)
        db.commit()

        loaded = db.query(TurnAnalysis).filter_by(id=ta.id).one()
        assert loaded.strength_signals == ["strong_metrics_reasoning", "clear_framing"]
        assert loaded.weakness_signals == ["missed_tradeoffs"]
        assert loaded.uncertainty_signals == ["unclear_prioritization"]
        assert loaded.contradiction_flags == []
        assert len(loaded.emergent_targets) == 1
        assert loaded.mode_specific_signals == {"pushback_state": "PROBE_ASSUMPTION"}

    def test_difficulty_snapshot(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        ta = TurnAnalysis(
            session_id=session.id,
            user_id=session.user_id,
            turn_id=turn.id,
            turn_index=0,
            difficulty_snapshot={"current_level": 2, "recent_trend": "stable"},
        )
        db.add(ta)
        db.commit()

        loaded = db.query(TurnAnalysis).filter_by(id=ta.id).one()
        assert loaded.difficulty_snapshot == {"current_level": 2, "recent_trend": "stable"}

    def test_analyzer_metadata(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        ta = TurnAnalysis(
            session_id=session.id,
            user_id=session.user_id,
            turn_id=turn.id,
            turn_index=0,
            analyzer_model="qwen2.5:3b-instruct-q4_K_M",
            analyzer_prompt_version=3,
        )
        db.add(ta)
        db.commit()

        loaded = db.query(TurnAnalysis).filter_by(id=ta.id).one()
        assert loaded.analyzer_model == "qwen2.5:3b-instruct-q4_K_M"
        assert loaded.analyzer_prompt_version == 3

    def test_latency_metadata(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        ta = TurnAnalysis(
            session_id=session.id,
            user_id=session.user_id,
            turn_id=turn.id,
            turn_index=0,
            latency_ms=4500,
        )
        db.add(ta)
        db.commit()

        loaded = db.query(TurnAnalysis).filter_by(id=ta.id).one()
        assert loaded.latency_ms == 4500

    def test_analyzed_at_auto(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        ta = _create_turn_analysis(db, session, turn)
        db.commit()

        loaded = db.query(TurnAnalysis).filter_by(id=ta.id).one()
        assert loaded.analyzed_at is not None

    def test_unique_turn_constraint(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        _create_turn_analysis(db, session, turn)
        db.commit()

        dup = TurnAnalysis(
            session_id=session.id,
            user_id=session.user_id,
            turn_id=turn.id,
            turn_index=0,
        )
        db.add(dup)
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

    def test_turn_relationship_back_populates(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        ta = _create_turn_analysis(db, session, turn)
        db.commit()

        db.refresh(turn)
        assert turn.analysis is not None
        assert turn.analysis.id == ta.id

    def test_session_relationship_back_populates(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        ta = _create_turn_analysis(db, session, turn)
        db.commit()

        db.refresh(session)
        assert len(session.turn_analyses) == 1
        assert session.turn_analyses[0].id == ta.id

    def test_turn_index_field(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session, index=3)
        ta = _create_turn_analysis(db, session, turn)
        db.commit()

        loaded = db.query(TurnAnalysis).filter_by(id=ta.id).one()
        assert loaded.turn_index == 3


# ============================================================================
# AudioTurn tests
# ============================================================================

class TestAudioTurn:
    """AudioTurn CRUD, associations, user ownership, metadata, constraints."""

    def test_create_and_persist(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        at = _create_audio_turn(db, session, turn)
        db.commit()

        loaded = db.query(AudioTurn).filter_by(id=at.id).one()
        assert loaded is not None
        assert loaded.id == at.id

    def test_session_association(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        _create_audio_turn(db, session, turn)
        db.commit()

        loaded = db.query(AudioTurn).filter_by(session_id=session.id).one()
        assert loaded.session_id == session.id

    def test_turn_association(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        _create_audio_turn(db, session, turn)
        db.commit()

        loaded = db.query(AudioTurn).filter_by(turn_id=turn.id).one()
        assert loaded.turn_id == turn.id

    def test_user_ownership(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        at = _create_audio_turn(db, session, turn)
        db.commit()

        loaded = db.query(AudioTurn).filter_by(id=at.id).one()
        assert loaded.user_id == TEST_USER_ID

    def test_stt_metadata(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        at = AudioTurn(
            session_id=session.id,
            user_id=session.user_id,
            turn_id=turn.id,
            turn_index=0,
            stt_provider="whisper",
            stt_model="whisper-small",
            stt_latency_ms=1200,
            stt_confidence=0.95,
        )
        db.add(at)
        db.commit()

        loaded = db.query(AudioTurn).filter_by(id=at.id).one()
        assert loaded.stt_provider == "whisper"
        assert loaded.stt_model == "whisper-small"
        assert loaded.stt_latency_ms == 1200
        assert loaded.stt_confidence == pytest.approx(0.95)

    def test_tts_metadata(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        at = AudioTurn(
            session_id=session.id,
            user_id=session.user_id,
            turn_id=turn.id,
            turn_index=0,
            tts_provider="piper",
            tts_model="piper-en",
            tts_first_audio_latency_ms=300,
            tts_total_latency_ms=800,
        )
        db.add(at)
        db.commit()

        loaded = db.query(AudioTurn).filter_by(id=at.id).one()
        assert loaded.tts_provider == "piper"
        assert loaded.tts_model == "piper-en"
        assert loaded.tts_first_audio_latency_ms == 300
        assert loaded.tts_total_latency_ms == 800

    def test_latency_fields(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        at = AudioTurn(
            session_id=session.id,
            user_id=session.user_id,
            turn_id=turn.id,
            turn_index=0,
            stt_latency_ms=1500,
            tts_first_audio_latency_ms=200,
            tts_total_latency_ms=700,
        )
        db.add(at)
        db.commit()

        loaded = db.query(AudioTurn).filter_by(id=at.id).one()
        assert loaded.stt_latency_ms == 1500
        assert loaded.tts_first_audio_latency_ms == 200
        assert loaded.tts_total_latency_ms == 700

    def test_audio_metadata(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        at = AudioTurn(
            session_id=session.id,
            user_id=session.user_id,
            turn_id=turn.id,
            turn_index=0,
            audio_duration_ms=5000,
            audio_mime_type="audio/webm",
        )
        db.add(at)
        db.commit()

        loaded = db.query(AudioTurn).filter_by(id=at.id).one()
        assert loaded.audio_duration_ms == 5000
        assert loaded.audio_mime_type == "audio/webm"

    def test_modality_default(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        _create_audio_turn(db, session, turn)
        db.commit()

        loaded = db.query(AudioTurn).filter_by(session_id=session.id).one()
        assert loaded.modality == "text"

    def test_nullable_stt_tts_fields(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        _create_audio_turn(db, session, turn)
        db.commit()

        loaded = db.query(AudioTurn).filter_by(session_id=session.id).one()
        assert loaded.stt_provider is None
        assert loaded.stt_model is None
        assert loaded.stt_latency_ms is None
        assert loaded.stt_confidence is None
        assert loaded.tts_provider is None
        assert loaded.tts_model is None
        assert loaded.tts_first_audio_latency_ms is None
        assert loaded.tts_total_latency_ms is None
        assert loaded.audio_duration_ms is None
        assert loaded.audio_mime_type is None

    def test_unique_turn_constraint(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        _create_audio_turn(db, session, turn)
        db.commit()

        dup = AudioTurn(
            session_id=session.id,
            user_id=session.user_id,
            turn_id=turn.id,
            turn_index=0,
        )
        db.add(dup)
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

    def test_turn_relationship_back_populates(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        _create_audio_turn(db, session, turn)
        db.commit()

        db.refresh(turn)
        assert turn.audio is not None
        assert turn.audio.id is not None

    def test_session_relationship_back_populates(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        _create_audio_turn(db, session, turn)
        db.commit()

        db.refresh(session)
        assert len(session.audio_turns) == 1

    def test_created_at_auto(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        at = _create_audio_turn(db, session, turn)
        db.commit()

        loaded = db.query(AudioTurn).filter_by(id=at.id).one()
        assert loaded.created_at is not None

    def test_turn_index_field(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session, index=5)
        _create_audio_turn(db, session, turn)
        db.commit()

        loaded = db.query(AudioTurn).filter_by(turn_index=5).one()
        assert loaded.turn_index == 5


# ============================================================================
# V1 Compatibility tests
# ============================================================================

class TestV1Compatibility:
    """Verify legacy V1-style objects work without V2 fields."""

    def test_v1_session_without_v2_fields(self, db: Session):
        """A legacy V1-style InterviewSession can be created without supplying V2 fields."""
        session = InterviewSession(
            user_id=TEST_USER_ID,
            role="pm",
            mode="standard",
            target_turns=6,
        )
        db.add(session)
        db.commit()

        loaded = db.query(InterviewSession).filter_by(id=session.id).one()
        assert loaded.role == "pm"
        assert loaded.mode == "standard"
        # V2 fields should be None/0 as defaults
        assert loaded.depth is None
        assert loaded.modality is None
        assert loaded.difficulty_label is None
        assert loaded.difficulty_vector is None
        assert loaded.blueprint_id is None
        assert loaded.target_duration_min is None
        assert loaded.hard_max_duration_min is None
        assert loaded.safety_max_turns is None
        assert loaded.termination_reason is None
        assert loaded.paused_seconds == 0

    def test_v1_turn_without_v2_fields(self, db: Session):
        """A legacy V1-style SessionTurn can be created without supplying V2 fields."""
        session = _create_session(db)
        turn = SessionTurn(
            session_id=session.id,
            user_id=session.user_id,
            index=0,
            turn_type="main",
            question_text="What product do you admire and why?",
        )
        db.add(turn)
        db.commit()

        loaded = db.query(SessionTurn).filter_by(id=turn.id).one()
        assert loaded.turn_type == "main"
        assert loaded.question_text == "What product do you admire and why?"
        # V2 fields should be None
        assert loaded.modality is None
        assert loaded.target_dimension is None
        assert loaded.move_type is None
        assert loaded.objective is None
        assert loaded.difficulty_snapshot is None
        assert loaded.turn_status is None
        assert loaded.total_latency_ms is None
        assert loaded.first_token_latency_ms is None
        assert loaded.first_audio_latency_ms is None
        assert loaded.client_turn_id is None

    def test_session_state_json_readable(self, db: Session):
        """Existing SessionState JSON remains readable."""
        session = _create_session(db)
        state = SessionState(
            session_id=session.id,
            pushback_state={"state": "OPEN", "pushback_count": 0},
            scenario_state={"revealed_clues": ["c_segment_channel"]},
            follow_up_queue=["question about metrics"],
            guardrail_counters={"contradiction": 0, "injection_attempt": 0},
        )
        db.add(state)
        db.commit()

        loaded = db.query(SessionState).filter_by(session_id=session.id).one()
        assert loaded.pushback_state["state"] == "OPEN"
        assert loaded.pushback_state["pushback_count"] == 0
        assert loaded.scenario_state["revealed_clues"] == ["c_segment_channel"]
        assert loaded.follow_up_queue == ["question about metrics"]
        assert loaded.guardrail_counters["contradiction"] == 0

    def test_session_state_interview_plan_v2_json(self, db: Session):
        """SessionState interview_plan JSON can store V2 state fields."""
        session = _create_session(db)
        v2_plan = {
            "interview_objective": "Assess problem framing",
            "weakness_focus": ["tradeoff_awareness", "metric_literacy"],
            "strength_evidence": ["clear_structured_thinking"],
            "emergent_targets": [{"dimension": "tradeoff_awareness", "reason": "skipped"}],
            "active_follow_up_chain": {"parent_turn": "turn_003", "depth": 1},
            "budget_state": {"turns_used": 3, "max_turns": 8},
            "recent_dimension": "problem_framing",
            "planner_last_decision": {"action": "continue", "reason": "adequate quality"},
            "termination_advisor_status": {"should_terminate": False},
        }
        state = SessionState(
            session_id=session.id,
            pushback_state={},
            scenario_state={},
            follow_up_queue=[],
            guardrail_counters={},
            interview_plan=v2_plan,
        )
        db.add(state)
        db.commit()

        loaded = db.query(SessionState).filter_by(session_id=session.id).one()
        assert loaded.interview_plan["interview_objective"] == "Assess problem framing"
        assert loaded.interview_plan["weakness_focus"] == ["tradeoff_awareness", "metric_literacy"]
        assert loaded.interview_plan["budget_state"]["turns_used"] == 3

    def test_v2_session_fields_can_be_populated(self, db: Session):
        """V2 fields can be populated when explicitly supplied."""
        session = InterviewSession(
            user_id=TEST_USER_ID,
            role="pm",
            mode="standard",
            target_turns=6,
            depth="deep",
            modality="voice",
            difficulty_label="hard",
            difficulty_vector={"problem_framing": 0.8, "metric_literacy": 0.6},
            blueprint_id="bp-abc-123",
            target_duration_min=25,
            hard_max_duration_min=35,
            safety_max_turns=10,
            termination_reason="budget_exhausted",
            paused_seconds=45,
        )
        db.add(session)
        db.commit()

        loaded = db.query(InterviewSession).filter_by(id=session.id).one()
        assert loaded.depth == "deep"
        assert loaded.modality == "voice"
        assert loaded.difficulty_label == "hard"
        assert loaded.difficulty_vector == {"problem_framing": 0.8, "metric_literacy": 0.6}
        assert loaded.blueprint_id == "bp-abc-123"
        assert loaded.target_duration_min == 25
        assert loaded.hard_max_duration_min == 35
        assert loaded.safety_max_turns == 10
        assert loaded.termination_reason == "budget_exhausted"
        assert loaded.paused_seconds == 45

    def test_v2_turn_fields_can_be_populated(self, db: Session):
        """V2 turn fields can be populated when explicitly supplied."""
        session = _create_session(db)
        turn = SessionTurn(
            session_id=session.id,
            user_id=session.user_id,
            index=0,
            turn_type="main",
            question_text="What metrics would you track?",
            modality="voice",
            target_dimension="metric_literacy",
            move_type="probe_assumption",
            objective="Test candidate's ability to identify key metrics",
            difficulty_snapshot={"current_level": 2},
            turn_status="completed",
            total_latency_ms=5000,
            first_token_latency_ms=800,
            first_audio_latency_ms=300,
            client_turn_id="client-turn-42",
        )
        db.add(turn)
        db.commit()

        loaded = db.query(SessionTurn).filter_by(id=turn.id).one()
        assert loaded.modality == "voice"
        assert loaded.target_dimension == "metric_literacy"
        assert loaded.move_type == "probe_assumption"
        assert loaded.objective == "Test candidate's ability to identify key metrics"
        assert loaded.difficulty_snapshot == {"current_level": 2}
        assert loaded.turn_status == "completed"
        assert loaded.total_latency_ms == 5000
        assert loaded.first_token_latency_ms == 800
        assert loaded.first_audio_latency_ms == 300
        assert loaded.client_turn_id == "client-turn-42"

    def test_v1_fields_retain_previous_meaning(self, db: Session):
        """Existing V1 fields retain their previous meaning."""
        session = _create_session(db)
        turn = SessionTurn(
            session_id=session.id,
            user_id=session.user_id,
            index=0,
            turn_type="main",
            question_id="q-001",
            scenario_id=None,
            question_text="What is your favorite product?",
            answer_text="I like Google Photos because...",
            latency_ms=12000,
        )
        db.add(turn)
        db.commit()

        loaded = db.query(SessionTurn).filter_by(id=turn.id).one()
        assert loaded.question_id == "q-001"
        assert loaded.scenario_id is None
        assert loaded.question_text == "What is your favorite product?"
        assert loaded.answer_text == "I like Google Photos because..."
        assert loaded.latency_ms == 12000


# ============================================================================
# User scoping tests
# ============================================================================

class TestUserScoping:
    """Verify V2 models are correctly scoped by user_id."""

    def test_blueprint_contains_correct_user_id(self, db: Session):
        session = _create_session(db, user_id=TEST_USER_ID)
        bp = _create_blueprint(db, session)
        db.commit()

        loaded = db.query(InterviewBlueprint).filter_by(id=bp.id).one()
        assert loaded.user_id == TEST_USER_ID

    def test_turn_analysis_contains_correct_user_id(self, db: Session):
        session = _create_session(db, user_id=TEST_USER_ID)
        turn = _create_turn(db, session)
        ta = _create_turn_analysis(db, session, turn)
        db.commit()

        loaded = db.query(TurnAnalysis).filter_by(id=ta.id).one()
        assert loaded.user_id == TEST_USER_ID

    def test_audio_turn_contains_correct_user_id(self, db: Session):
        session = _create_session(db, user_id=TEST_USER_ID)
        turn = _create_turn(db, session)
        at = _create_audio_turn(db, session, turn)
        db.commit()

        loaded = db.query(AudioTurn).filter_by(id=at.id).one()
        assert loaded.user_id == TEST_USER_ID

    def test_session_ownership_relationship(self, db: Session):
        """Session ownership chain is correct for V2 models."""
        session = _create_session(db, user_id=TEST_USER_ID)
        bp = _create_blueprint(db, session)
        db.commit()

        loaded = db.query(InterviewBlueprint).filter_by(id=bp.id).one()
        # The blueprint's session belongs to the same user
        session_loaded = db.query(InterviewSession).filter_by(id=loaded.session_id).one()
        assert session_loaded.user_id == TEST_USER_ID

    def test_turn_ownership_relationship(self, db: Session):
        """Turn ownership chain is correct for TurnAnalysis and AudioTurn."""
        session = _create_session(db, user_id=TEST_USER_ID)
        turn = _create_turn(db, session)
        ta = _create_turn_analysis(db, session, turn)
        at = _create_audio_turn(db, session, turn)
        db.commit()

        # Both analysis and audio turn reference the correct user
        ta_loaded = db.query(TurnAnalysis).filter_by(id=ta.id).one()
        at_loaded = db.query(AudioTurn).filter_by(id=at.id).one()
        assert ta_loaded.user_id == TEST_USER_ID
        assert at_loaded.user_id == TEST_USER_ID

        # The referenced turn belongs to the same user
        turn_loaded = db.query(SessionTurn).filter_by(id=turn.id).one()
        assert turn_loaded.user_id == TEST_USER_ID

    def test_another_user_blueprint_different_user_id(self, db: Session):
        """A blueprint for a different user has a different user_id."""
        session_a = _create_session(db, user_id=TEST_USER_ID)
        bp_a = _create_blueprint(db, session_a)

        session_b = _create_session(db, user_id=OTHER_USER_ID)
        bp_b = _create_blueprint(db, session_b)
        db.commit()

        assert bp_a.user_id == TEST_USER_ID
        assert bp_b.user_id == OTHER_USER_ID
        assert bp_a.user_id != bp_b.user_id


# ============================================================================
# Foreign key / cascade tests
# ============================================================================

class TestForeignKeyCascade:
    """Verify CASCADE behavior matches the migration definition."""

    def test_session_delete_cascades_to_blueprint(self, db: Session):
        session = _create_session(db)
        bp = _create_blueprint(db, session)
        db.commit()

        bp_id = bp.id
        db.delete(session)
        db.commit()

        assert db.query(InterviewBlueprint).filter_by(id=bp_id).one_or_none() is None

    def test_session_delete_cascades_to_turn_analysis(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        ta = _create_turn_analysis(db, session, turn)
        db.commit()

        ta_id = ta.id
        db.delete(session)
        db.commit()

        assert db.query(TurnAnalysis).filter_by(id=ta_id).one_or_none() is None

    def test_session_delete_cascades_to_audio_turn(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        at = _create_audio_turn(db, session, turn)
        db.commit()

        at_id = at.id
        db.delete(session)
        db.commit()

        assert db.query(AudioTurn).filter_by(id=at_id).one_or_none() is None

    def test_turn_delete_cascades_to_turn_analysis(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        ta = _create_turn_analysis(db, session, turn)
        db.commit()

        ta_id = ta.id
        db.delete(turn)
        db.commit()

        assert db.query(TurnAnalysis).filter_by(id=ta_id).one_or_none() is None

    def test_turn_delete_cascades_to_audio_turn(self, db: Session):
        session = _create_session(db)
        turn = _create_turn(db, session)
        at = _create_audio_turn(db, session, turn)
        db.commit()

        at_id = at.id
        db.delete(turn)
        db.commit()

        assert db.query(AudioTurn).filter_by(id=at_id).one_or_none() is None

    def test_cascade_through_session_turns_relationship(self, db: Session):
        """Deleting session via relationship cascade also removes V2 children."""
        session = _create_session(db)
        turn = _create_turn(db, session)
        _create_turn_analysis(db, session, turn)
        _create_audio_turn(db, session, turn)
        _create_blueprint(db, session)
        db.commit()

        ta_count_before = db.query(TurnAnalysis).filter_by(session_id=session.id).count()
        at_count_before = db.query(AudioTurn).filter_by(session_id=session.id).count()
        bp_count_before = db.query(InterviewBlueprint).filter_by(session_id=session.id).count()
        assert ta_count_before == 1
        assert at_count_before == 1
        assert bp_count_before == 1

        db.delete(session)
        db.commit()

        assert db.query(TurnAnalysis).filter_by(session_id=session.id).count() == 0
        assert db.query(AudioTurn).filter_by(session_id=session.id).count() == 0
        assert db.query(InterviewBlueprint).filter_by(session_id=session.id).count() == 0
