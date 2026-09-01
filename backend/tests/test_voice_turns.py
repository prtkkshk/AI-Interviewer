"""Tests for V2 voice turn path endpoints."""

from __future__ import annotations

import base64
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.orm import Session as DBSession

from app.models.enums import SessionStatus
from app.models.session import AudioTurn, InterviewSession, SessionTurn
from app.schemas.speech import SpeechProvider, STTResult, TTSResult
from tests.conftest import TEST_USER_ID


def _create_v2_session(
    db: DBSession,
    *,
    status: SessionStatus = SessionStatus.IN_PROGRESS,
    modality: str = "voice",
) -> InterviewSession:
    """Helper to create a V2 session."""
    from app.config import get_settings

    settings = get_settings()
    now = __import__("datetime").datetime.now(__import__("datetime").UTC).replace(tzinfo=None)

    session = InterviewSession(
        user_id=TEST_USER_ID,
        role="pm",
        mode="standard",
        status=status,
        target_turns=6,
        model_profile=settings.model_profile,
        model_name=settings.resolved_model_name,
        depth="medium",
        modality=modality,
        difficulty_label="standard",
        target_duration_min=30,
        hard_max_duration_min=40,
        safety_max_turns=12,
        created_at=now,
    )
    db.add(session)
    db.flush()

    # Add initial turn for IN_PROGRESS sessions
    if status == SessionStatus.IN_PROGRESS:
        turn = SessionTurn(
            session_id=session.id,
            user_id=TEST_USER_ID,
            index=0,
            turn_type="main",
            question_text="Welcome question",
            answer_text="Candidate answer",
            client_turn_id="init-001",
        )
        db.add(turn)
        db.flush()

    return session


class TestPTTStartEndpoint:
    """Tests for PTT start endpoint."""

    @pytest.mark.asyncio
    async def test_ptt_start_ready_when_voice_configured(
        self, db: DBSession, client, monkeypatch
    ) -> None:
        """PTT start returns ready when STT/TTS are configured."""
        session = _create_v2_session(db)

        # Enable voice config
        import os

        os.environ["AIC_V2_STT_PROVIDER"] = "local"
        os.environ["AIC_V2_TTS_PROVIDER"] = "local"
        from app.config import get_settings

        get_settings.cache_clear()

        import os

        os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
        os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
        get_settings.cache_clear()

        try:
            response = client.post(
                f"/api/v2/sessions/{session.id}/ptt/start",
                json={"session_id": session.id},
            )
            assert response.status_code == 200
            data = response.json()
            assert data["ready"] is True
            assert data["session_id"] == session.id
            assert data["turn_index"] >= 0
            assert "Voice turn ready" in data["status_message"]
        finally:
            get_settings.cache_clear()
            for key in [
                "AIC_V2_STT_PROVIDER",
                "AIC_V2_TTS_PROVIDER",
                "AIC_V2_ENGINE_ENABLED",
                "AIC_V2_STREAMING_ENABLED",
            ]:
                os.environ.pop(key, None)
            get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_ptt_start_not_ready_when_voice_not_configured(
        self, db: DBSession, client, monkeypatch
    ) -> None:
        """PTT start returns 400 when STT/TTS not configured."""
        session = _create_v2_session(db)

        import os

        os.environ["AIC_V2_STT_PROVIDER"] = "none"
        os.environ["AIC_V2_TTS_PROVIDER"] = "none"
        from app.config import get_settings

        get_settings.cache_clear()

        import os

        os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
        os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
        get_settings.cache_clear()

        try:
            response = client.post(
                f"/api/v2/sessions/{session.id}/ptt/start",
                json={"session_id": session.id},
            )
            assert response.status_code == 400
            data = response.json()
            # FastAPI HTTPException with dict detail returns the dict directly
            assert data["code"] == "voice_not_configured"
        finally:
            get_settings.cache_clear()
            for key in [
                "AIC_V2_STT_PROVIDER",
                "AIC_V2_TTS_PROVIDER",
                "AIC_V2_ENGINE_ENABLED",
                "AIC_V2_STREAMING_ENABLED",
            ]:
                os.environ.pop(key, None)
            get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_ptt_start_invalid_state(
        self, db: DBSession, client, monkeypatch
    ) -> None:
        """PTT start returns 409 for invalid session state."""
        session = _create_v2_session(db, status=SessionStatus.COMPLETED)

        import os

        os.environ["AIC_V2_STT_PROVIDER"] = "local"
        os.environ["AIC_V2_TTS_PROVIDER"] = "local"
        from app.config import get_settings

        get_settings.cache_clear()

        import os

        os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
        os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
        get_settings.cache_clear()

        try:
            response = client.post(
                f"/api/v2/sessions/{session.id}/ptt/start",
                json={"session_id": session.id},
            )
            assert response.status_code == 409
            data = response.json()
            assert data["code"] == "invalid_state"
        finally:
            get_settings.cache_clear()
            for key in [
                "AIC_V2_STT_PROVIDER",
                "AIC_V2_TTS_PROVIDER",
                "AIC_V2_ENGINE_ENABLED",
                "AIC_V2_STREAMING_ENABLED",
            ]:
                os.environ.pop(key, None)
            get_settings.cache_clear()


class TestSubmitAudioTurn:
    """Tests for submit audio turn endpoint."""

    @pytest.fixture
    def mock_audio_base64(self) -> str:
        """Base64 encoded mock audio data."""
        return base64.b64encode(b"mock audio data").decode("utf-8")

    @pytest.mark.asyncio
    async def test_submit_audio_turn_stt_then_turncontroller_then_tts(
        self, db: DBSession, client, mock_audio_base64
    ) -> None:
        """Audio turn goes through STT -> TurnController -> TTS."""
        session = _create_v2_session(db)

        import os

        os.environ["AIC_V2_STT_PROVIDER"] = "local"
        os.environ["AIC_V2_TTS_PROVIDER"] = "local"
        os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
        os.environ["AIC_V2_TURN_ANALYZER_ENABLED"] = "true"
        os.environ["AIC_V2_PLANNER_ENABLED"] = "true"
        os.environ["AIC_V2_DIFFICULTY_ENABLED"] = "true"
        os.environ["AIC_V2_TERMINATION_ENABLED"] = "true"
        os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
        from app.config import get_settings

        get_settings.cache_clear()

        # Router for MockProvider to handle structured LLM outputs
        def voice_test_router(messages: list) -> str:
            import json
            text = messages[-1].content
            if "turn_analyzer_analysis" in text or "coverage_classifications" in text:
                return json.dumps({
                    "coverage_classifications": [
                        {
                            "dimension_id": "product_sense",
                            "assessed_quality": "adequate",
                            "evidence_snippet": "This is my answer to the question",
                            "confidence": 0.9,
                            "reasoning": "Answer addresses the question directly"
                        }
                    ],
                    "overall_turn_quality": "adequate",
                    "strength_signals": [],
                    "weakness_signals": [],
                    "uncertainty_signals": [],
                    "contradiction_flags": [],
                    "emergent_targets": [],
                    "mode_specific_signals": {},
                    "difficulty_snapshot": {}
                })
            if "planner_decision" in text or "planner_advisor" in text or "decision_rule" in text:
                return json.dumps({
                    "target_dimension": "product_sense",
                    "objective": "Assess product intuition",
                    "rationale": "Need to evaluate product sense",
                    "desired_depth": "standard",
                    "probing_policy": {"depth": "standard", "max_follow_ups": 1, "pressure_level": "medium"},
                    "estimated_turns_needed": 1,
                    "budget_impact": "low"
                })
            if "Primary Directive & Persona" in text or "Planner-Directed Investigation" in text or "Fresher Calibration" in text:
                return json.dumps({
                    "question_text": "What would you improve about this product?",
                    "move": "follow_up",
                    "targets_dimension": "product_sense",
                    "rationale": "Follow up on product sense"
                })
            if "Validation Checklist" in text or "proposed_question_block" in text or "leaks_hidden_scenario_info" in text:
                return json.dumps({
                    "on_topic": True,
                    "repeats_prior_question": False,
                    "leaks_hidden_scenario_info": False,
                    "appropriate_difficulty": True,
                    "demeaning_or_unfair": False,
                    "planner_alignment": True,
                    "probing_policy_alignment": True,
                    "objection": "",
                    "verdict": "pass"
                })
            # Default fallback
            return "What metric would tell you that worked?"

        from app.ai.mock import MockProvider
        from app.deps import get_provider
        from app.main import app
        app.dependency_overrides[get_provider] = lambda: MockProvider(router=voice_test_router)

        try:
            # Mock the speech providers
            with patch("app.routers.v2.sessions.create_stt_provider") as mock_stt_factory, \
                 patch("app.routers.v2.sessions.create_tts_provider") as mock_tts_factory:

                mock_stt = MagicMock()
                mock_stt.transcribe = AsyncMock(return_value=STTResult(
                    transcript="This is my answer to the question",
                    confidence=0.9,
                    provider=SpeechProvider.LOCAL,
                    model="mock-stt",
                    latency_ms=100,
                ))
                mock_stt_factory.return_value = mock_stt

                mock_tts = MagicMock()
                mock_tts.synthesize = AsyncMock(return_value=TTSResult(
                    audio_data=b"mock tts audio",
                    format="mp3",
                    provider=SpeechProvider.LOCAL,
                    model="mock-tts",
                    voice="mock-voice",
                    first_audio_latency_ms=50,
                    total_latency_ms=100,
                ))
                mock_tts_factory.return_value = mock_tts

                response = client.post(
                    f"/api/v2/sessions/{session.id}/audio",
                    json={
                        "session_id": session.id,
                        "audio_data": mock_audio_base64,
                        "mime_type": "audio/webm",
                        "language": "en",
                    },
                )

                assert response.status_code == 200
                data = response.json()

                # Verify transcript is in response
                assert data["transcript_text"] == "This is my answer to the question"
                assert data["turn_accepted"] is True
                assert data["turn_index"] >= 0
                assert data["next_question"] is not None

                # Verify STT was called
                mock_stt.transcribe.assert_called_once()
                stt_input = mock_stt.transcribe.call_args[0][0]
                assert stt_input.session_id == session.id
                assert stt_input.user_id == TEST_USER_ID

                # Verify TTS was called with the validated next question
                mock_tts.synthesize.assert_called_once()
                tts_input = mock_tts.synthesize.call_args[0][0]
                assert tts_input.text == data["next_question"]
                assert tts_input.session_id == session.id

        finally:
            get_settings.cache_clear()
            for key in [
                "AIC_V2_STT_PROVIDER",
                "AIC_V2_TTS_PROVIDER",
                "AIC_V2_ENGINE_ENABLED",
                "AIC_V2_TURN_ANALYZER_ENABLED",
                "AIC_V2_PLANNER_ENABLED",
                "AIC_V2_DIFFICULTY_ENABLED",
                "AIC_V2_TERMINATION_ENABLED",
                "AIC_V2_STREAMING_ENABLED",
            ]:
                os.environ.pop(key, None)
            get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_submit_audio_turn_empty_transcript_rejected(
        self, db: DBSession, client, mock_audio_base64
    ) -> None:
        """Empty STT transcript returns 400."""
        session = _create_v2_session(db)

        import os

        os.environ["AIC_V2_STT_PROVIDER"] = "local"
        os.environ["AIC_V2_TTS_PROVIDER"] = "local"
        os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
        os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
        from app.config import get_settings

        get_settings.cache_clear()

        try:
            with patch("app.routers.v2.sessions.create_stt_provider") as mock_stt_factory:
                mock_stt = MagicMock()
                mock_stt.transcribe = AsyncMock(return_value=STTResult(
                    transcript="",  # Empty transcript
                    confidence=0.9,
                    provider=SpeechProvider.LOCAL,
                    model="mock-stt",
                    latency_ms=100,
                ))
                mock_stt_factory.return_value = mock_stt

                response = client.post(
                    f"/api/v2/sessions/{session.id}/audio",
                    json={
                        "session_id": session.id,
                        "audio_data": mock_audio_base64,
                        "mime_type": "audio/webm",
                        "language": "en",
                    },
                )

                assert response.status_code == 400
                data = response.json()
                assert data["code"] == "stt_empty"

        finally:
            get_settings.cache_clear()
            for key in [
                "AIC_V2_STT_PROVIDER",
                "AIC_V2_TTS_PROVIDER",
                "AIC_V2_ENGINE_ENABLED",
                "AIC_V2_STREAMING_ENABLED",
            ]:
                os.environ.pop(key, None)
            get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_submit_audio_turn_low_confidence_logged_but_processed(
        self, db: DBSession, client, mock_audio_base64
    ) -> None:
        """Low confidence STT is processed but logged."""
        session = _create_v2_session(db)

        import os

        os.environ["AIC_V2_STT_PROVIDER"] = "local"
        os.environ["AIC_V2_TTS_PROVIDER"] = "local"
        os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
        os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
        from app.config import get_settings

        get_settings.cache_clear()

        try:
            with patch("app.routers.v2.sessions.create_stt_provider") as mock_stt_factory, \
                 patch("app.routers.v2.sessions.create_tts_provider") as mock_tts_factory, \
                 patch("app.routers.v2.sessions.logger") as mock_logger:

                mock_stt = MagicMock()
                mock_stt.transcribe = AsyncMock(return_value=STTResult(
                    transcript="Low confidence answer",
                    confidence=0.3,  # Below 0.5 threshold
                    provider=SpeechProvider.LOCAL,
                    model="mock-stt",
                    latency_ms=100,
                ))
                mock_stt_factory.return_value = mock_stt

                mock_tts = MagicMock()
                mock_tts.synthesize = AsyncMock(return_value=TTSResult(
                    audio_data=b"mock tts audio",
                    format="mp3",
                    provider=SpeechProvider.LOCAL,
                    model="mock-tts",
                    voice="mock-voice",
                    first_audio_latency_ms=50,
                    total_latency_ms=100,
                ))
                mock_tts_factory.return_value = mock_tts

                response = client.post(
                    f"/api/v2/sessions/{session.id}/audio",
                    json={
                        "session_id": session.id,
                        "audio_data": mock_audio_base64,
                        "mime_type": "audio/webm",
                        "language": "en",
                    },
                )

                assert response.status_code == 200
                data = response.json()
                assert data["transcript_text"] == "Low confidence answer"

                # Verify warning was logged
                mock_logger.warning.assert_called()
                warning_call = mock_logger.warning.call_args
                assert "Low STT confidence" in warning_call[0][0]

        finally:
            get_settings.cache_clear()
            for key in [
                "AIC_V2_STT_PROVIDER",
                "AIC_V2_TTS_PROVIDER",
                "AIC_V2_ENGINE_ENABLED",
                "AIC_V2_STREAMING_ENABLED",
            ]:
                os.environ.pop(key, None)
            get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_submit_audio_turn_persists_audio_turn_metadata(
        self, db: DBSession, client, mock_audio_base64
    ) -> None:
        """AudioTurn metadata is persisted."""
        session = _create_v2_session(db)

        import os

        os.environ["AIC_V2_STT_PROVIDER"] = "local"
        os.environ["AIC_V2_TTS_PROVIDER"] = "local"
        os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
        os.environ["AIC_V2_TURN_ANALYZER_ENABLED"] = "true"
        os.environ["AIC_V2_PLANNER_ENABLED"] = "true"
        os.environ["AIC_V2_DIFFICULTY_ENABLED"] = "true"
        os.environ["AIC_V2_TERMINATION_ENABLED"] = "true"
        os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
        from app.config import get_settings

        get_settings.cache_clear()

# Router for MockProvider to handle structured LLM outputs
        def voice_test_router(messages: list) -> str:
            import json
            text = messages[-1].content
            if "turn_analyzer_analysis" in text or "coverage_classifications" in text:
                return json.dumps({
                    "coverage_classifications": [
                        {
                            "dimension_id": "product_sense",
                            "assessed_quality": "adequate",
                            "evidence_snippet": "Test answer",
                            "confidence": 0.9,
                            "reasoning": "Answer addresses the question directly"
                        }
                    ],
                    "overall_turn_quality": "adequate",
                    "strength_signals": [],
                    "weakness_signals": [],
                    "uncertainty_signals": [],
                    "contradiction_flags": [],
                    "emergent_targets": [],
                    "mode_specific_signals": {},
                    "difficulty_snapshot": {}
                })
            if "planner_decision" in text or "planner_advisor" in text or "decision_rule" in text:
                return json.dumps({
                    "target_dimension": "product_sense",
                    "objective": "Assess product intuition",
                    "rationale": "Need to evaluate product sense",
                    "desired_depth": "standard",
                    "probing_policy": {"depth": "standard", "max_follow_ups": 1, "pressure_level": "medium"},
                    "estimated_turns_needed": 1,
                    "budget_impact": "low"
                })
            if "Primary Directive & Persona" in text or "Planner-Directed Investigation" in text or "Fresher Calibration" in text:
                return json.dumps({
                    "question_text": "What would you improve about this product?",
                    "move": "follow_up",
                    "targets_dimension": "product_sense",
                    "rationale": "Follow up on product sense"
                })
            if "Validation Checklist" in text or "proposed_question_block" in text or "leaks_hidden_scenario_info" in text:
                return json.dumps({
                    "on_topic": True,
                    "repeats_prior_question": False,
                    "leaks_hidden_scenario_info": False,
                    "appropriate_difficulty": True,
                    "demeaning_or_unfair": False,
                    "planner_alignment": True,
                    "probing_policy_alignment": True,
                    "objection": "",
                    "verdict": "pass"
                })
            # Default fallback
            return "What metric would tell you that worked?"

        from app.ai.mock import MockProvider
        from app.deps import get_provider
        from app.main import app
        app.dependency_overrides[get_provider] = lambda: MockProvider(router=voice_test_router)

        try:
            # Mock the speech providers
            with patch("app.routers.v2.sessions.create_stt_provider") as mock_stt_factory, \
                 patch("app.routers.v2.sessions.create_tts_provider") as mock_tts_factory:

                mock_stt = MagicMock()
                mock_stt.transcribe = AsyncMock(return_value=STTResult(
                    transcript="Test answer",
                    confidence=0.9,
                    provider=SpeechProvider.LOCAL,
                    model="mock-stt",
                    latency_ms=100,
                ))
                mock_stt_factory.return_value = mock_stt

                mock_tts = MagicMock()
                mock_tts.synthesize = AsyncMock(return_value=TTSResult(
                    audio_data=b"mock tts audio",
                    format="mp3",
                    provider=SpeechProvider.LOCAL,
                    model="mock-tts",
                    voice="mock-voice",
                    first_audio_latency_ms=50,
                    total_latency_ms=100,
                ))
                mock_tts_factory.return_value = mock_tts

                response = client.post(
                    f"/api/v2/sessions/{session.id}/audio",
                    json={
                        "session_id": session.id,
                        "audio_data": mock_audio_base64,
                        "mime_type": "audio/webm",
                        "language": "en",
                    },
                )

                assert response.status_code == 200

                # Verify AudioTurn was persisted
                audio_turns = db.query(AudioTurn).filter_by(session_id=session.id).all()
                assert len(audio_turns) == 1
                at = audio_turns[0]
                assert at.modality == "voice"
                assert at.stt_provider == "local"
                assert at.stt_model == "mock-stt"
                assert at.stt_latency_ms == 100
                assert at.stt_confidence == 0.9
                assert at.tts_provider == "local"
                assert at.tts_model == "mock-tts"
                assert at.tts_voice == "mock-voice"
                assert at.tts_total_latency_ms == 100

        finally:
            get_settings.cache_clear()
            for key in [
                "AIC_V2_STT_PROVIDER",
                "AIC_V2_TTS_PROVIDER",
                "AIC_V2_ENGINE_ENABLED",
                "AIC_V2_STREAMING_ENABLED",
            ]:
                os.environ.pop(key, None)
            get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_submit_audio_turn_duplicate_submission_no_integrity_error(
        self, db: DBSession, client, mock_audio_base64
    ) -> None:
        """runtime-audit BUG-J3: a repeated /audio submission must not 500 on the
        unique AudioTurn.turn_id constraint; metadata is upserted per turn."""
        session = _create_v2_session(db)

        import os

        os.environ["AIC_V2_STT_PROVIDER"] = "local"
        os.environ["AIC_V2_TTS_PROVIDER"] = "local"
        os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
        os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
        from app.config import get_settings

        get_settings.cache_clear()

        try:
            with patch("app.routers.v2.sessions.create_stt_provider") as mock_stt_factory, \
                 patch("app.routers.v2.sessions.create_tts_provider") as mock_tts_factory:
                mock_stt = MagicMock()
                mock_stt.transcribe = AsyncMock(return_value=STTResult(
                    transcript="ok",
                    confidence=0.9,
                    provider=SpeechProvider.LOCAL,
                    model="mock-stt",
                    latency_ms=10,
                ))
                mock_stt_factory.return_value = mock_stt
                mock_tts = MagicMock()
                mock_tts.synthesize = AsyncMock(return_value=TTSResult(
                    audio_data=b"a",
                    format="mp3",
                    provider=SpeechProvider.LOCAL,
                    model="mock-tts",
                    voice="mock-voice",
                    first_audio_latency_ms=1,
                    total_latency_ms=2,
                ))
                mock_tts_factory.return_value = mock_tts

                body = {
                    "session_id": session.id,
                    "audio_data": mock_audio_base64,
                    "mime_type": "audio/webm",
                    "language": "en",
                }
                r1 = client.post(f"/api/v2/sessions/{session.id}/audio", json=body)
                r2 = client.post(f"/api/v2/sessions/{session.id}/audio", json=body)

                assert r1.status_code == 200
                # Second call must not raise a 500 IntegrityError.
                assert r2.status_code in (200, 400, 409)

                audio_turns = db.query(AudioTurn).filter_by(session_id=session.id).all()
                # At most one AudioTurn per distinct answered turn — never a
                # duplicate row for the same turn_id.
                turn_ids = [at.turn_id for at in audio_turns]
                assert len(turn_ids) == len(set(turn_ids))
        finally:
            get_settings.cache_clear()
            for key in [
                "AIC_V2_STT_PROVIDER",
                "AIC_V2_TTS_PROVIDER",
                "AIC_V2_ENGINE_ENABLED",
                "AIC_V2_STREAMING_ENABLED",
            ]:
                os.environ.pop(key, None)
            get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_submit_audio_turn_invalid_base64_rejected(
        self, db: DBSession, client
    ) -> None:
        """Invalid base64 audio data returns 400."""
        session = _create_v2_session(db)

        import os

        os.environ["AIC_V2_STT_PROVIDER"] = "local"
        os.environ["AIC_V2_TTS_PROVIDER"] = "local"
        os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
        os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
        from app.config import get_settings

        get_settings.cache_clear()

        try:
            response = client.post(
                f"/api/v2/sessions/{session.id}/audio",
                json={
                    "session_id": session.id,
                    "audio_data": "not-valid-base64!!!",
                    "mime_type": "audio/webm",
                },
            )

            assert response.status_code == 400
            data = response.json()
            assert data["code"] == "invalid_audio"

        finally:
            get_settings.cache_clear()
            for key in [
                "AIC_V2_STT_PROVIDER",
                "AIC_V2_TTS_PROVIDER",
                "AIC_V2_ENGINE_ENABLED",
                "AIC_V2_STREAMING_ENABLED",
            ]:
                os.environ.pop(key, None)
            get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_submit_audio_turn_no_audio_data_rejected(
        self, db: DBSession, client
    ) -> None:
        """Missing audio data returns 400."""
        session = _create_v2_session(db)

        import os

        os.environ["AIC_V2_STT_PROVIDER"] = "local"
        os.environ["AIC_V2_TTS_PROVIDER"] = "local"
        os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
        os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
        from app.config import get_settings

        get_settings.cache_clear()

        try:
            response = client.post(
                f"/api/v2/sessions/{session.id}/audio",
                json={
                    "session_id": session.id,
                    "mime_type": "audio/webm",
                },
            )

            assert response.status_code == 400
            data = response.json()
            assert data["code"] == "no_audio"

        finally:
            get_settings.cache_clear()
            for key in [
                "AIC_V2_STT_PROVIDER",
                "AIC_V2_TTS_PROVIDER",
                "AIC_V2_ENGINE_ENABLED",
                "AIC_V2_STREAMING_ENABLED",
            ]:
                os.environ.pop(key, None)
            get_settings.cache_clear()

    @pytest.mark.asyncio
    async def test_submit_audio_turn_text_modality_works(
        self, db: DBSession, client, mock_audio_base64
    ) -> None:
        """Voice turn works even when session modality is text (switching)."""
        session = _create_v2_session(db, modality="text")

        import os

        os.environ["AIC_V2_STT_PROVIDER"] = "local"
        os.environ["AIC_V2_TTS_PROVIDER"] = "local"
        os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
        os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
        from app.config import get_settings

        get_settings.cache_clear()

        try:
            with patch("app.routers.v2.sessions.create_stt_provider") as mock_stt_factory, \
                 patch("app.routers.v2.sessions.create_tts_provider") as mock_tts_factory:

                mock_stt = MagicMock()
                mock_stt.transcribe = AsyncMock(return_value=STTResult(
                    transcript="Voice answer in text session",
                    confidence=0.9,
                    provider=SpeechProvider.LOCAL,
                    model="mock-stt",
                    latency_ms=100,
                ))
                mock_stt_factory.return_value = mock_stt

                mock_tts = MagicMock()
                mock_tts.synthesize = AsyncMock(return_value=TTSResult(
                    audio_data=b"mock tts audio",
                    format="mp3",
                    provider=SpeechProvider.LOCAL,
                    model="mock-tts",
                    voice="mock-voice",
                    first_audio_latency_ms=50,
                    total_latency_ms=100,
                ))
                mock_tts_factory.return_value = mock_tts

                response = client.post(
                    f"/api/v2/sessions/{session.id}/audio",
                    json={
                        "session_id": session.id,
                        "audio_data": mock_audio_base64,
                        "mime_type": "audio/webm",
                        "language": "en",
                    },
                )

                assert response.status_code == 200
                data = response.json()
                assert data["transcript_text"] == "Voice answer in text session"

        finally:
            get_settings.cache_clear()
            for key in [
                "AIC_V2_STT_PROVIDER",
                "AIC_V2_TTS_PROVIDER",
                "AIC_V2_ENGINE_ENABLED",
                "AIC_V2_STREAMING_ENABLED",
            ]:
                os.environ.pop(key, None)
            get_settings.cache_clear()