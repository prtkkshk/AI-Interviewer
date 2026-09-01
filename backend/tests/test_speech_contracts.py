"""Tests for STT/TTS provider contracts and mocks."""

from __future__ import annotations

import pytest

from app.ai.speech import MockSTT, MockTTS, create_mock_stt, create_mock_tts
from app.schemas.speech import (
    AudioFormat,
    SpeechProvider,
    STTConfig,
    STTInput,
    STTResult,
    TTSConfig,
    TTSEvent,
    TTSInput,
    TTSResult,
)


class TestSTTContracts:
    """STT contract validation."""

    def test_stt_input_validation(self) -> None:
        """STTInput accepts valid fields and ignores extra."""
        inp = STTInput(
            session_id="s1",
            user_id="u1",
            audio_data=b"test",
            mime_type="audio/webm",
            language="en",
        )
        assert inp.session_id == "s1"
        assert inp.user_id == "u1"
        assert inp.mime_type == "audio/webm"
        assert inp.language == "en"
        assert inp.audio_data == b"test"

    def test_stt_input_defaults(self) -> None:
        """STTInput has correct defaults."""
        inp = STTInput(session_id="s1", user_id="u1")
        assert inp.mime_type == "audio/webm"
        assert inp.language == "en"
        assert inp.prompt is None

    def test_stt_result_fields(self) -> None:
        """STTResult has all required fields."""
        res = STTResult(
            transcript="Hello world",
            confidence=0.95,
            provider=SpeechProvider.LOCAL,
            model="mock-stt",
            latency_ms=100,
        )
        assert res.transcript == "Hello world"
        assert res.confidence == 0.95
        assert res.provider == SpeechProvider.LOCAL
        assert res.model == "mock-stt"
        assert res.latency_ms == 100
        assert res.language_detected is None
        assert res.warnings == []
        assert res.errors == []

    def test_stt_config_defaults(self) -> None:
        """STTConfig has correct defaults."""
        cfg = STTConfig()
        assert cfg.provider == SpeechProvider.NONE
        assert cfg.model is None
        assert cfg.language == "en"
        assert cfg.enable_punctuation is True
        assert cfg.enable_profanity_filter is True


class TestTTSContracts:
    """TTS contract validation."""

    def test_tts_input_validation(self) -> None:
        """TTSInput accepts valid fields and ignores extra."""
        inp = TTSInput(
            text="Hello world",
            session_id="s1",
            user_id="u1",
            voice="nova",
            language="en",
            streaming=True,
            format=AudioFormat.MP3,
        )
        assert inp.text == "Hello world"
        assert inp.session_id == "s1"
        assert inp.user_id == "u1"
        assert inp.voice == "nova"
        assert inp.streaming is True
        assert inp.format == AudioFormat.MP3

    def test_tts_input_defaults(self) -> None:
        """TTSInput has correct defaults."""
        inp = TTSInput(text="Hello", session_id="s1", user_id="u1")
        assert inp.voice is None
        assert inp.language == "en"
        assert inp.streaming is True
        assert inp.chunk_size_ms == 200
        assert inp.format == AudioFormat.MP3

    def test_tts_result_fields(self) -> None:
        """TTSResult has all required fields."""
        res = TTSResult(
            audio_data=b"audio",
            format=AudioFormat.MP3,
            provider=SpeechProvider.LOCAL,
            model="mock-tts",
            voice="nova",
            first_audio_latency_ms=50,
            total_latency_ms=100,
        )
        assert res.audio_data == b"audio"
        assert res.format == AudioFormat.MP3
        assert res.provider == SpeechProvider.LOCAL
        assert res.model == "mock-tts"
        assert res.voice == "nova"
        assert res.first_audio_latency_ms == 50
        assert res.total_latency_ms == 100
        assert res.warnings == []
        assert res.errors == []

    def test_tts_event_types(self) -> None:
        """TTSEvent supports all event types."""
        for event_type in ("start", "chunk", "complete", "error"):
            evt = TTSEvent(
                event_type=event_type,
                provider=SpeechProvider.LOCAL,
                model="mock-tts",
                voice="nova",
            )
            assert evt.event_type == event_type


class TestMockSTT:
    """Deterministic MockSTT behavior."""

    @pytest.mark.asyncio
    async def test_mock_stt_returns_configured_transcripts(self) -> None:
        """MockSTT returns transcripts in FIFO order."""
        stt = MockSTT(transcripts=["First transcript", "Second transcript"])
        inp1 = STTInput(session_id="s1", user_id="u1")
        inp2 = STTInput(session_id="s1", user_id="u1")

        res1 = await stt.transcribe(inp1)
        res2 = await stt.transcribe(inp2)

        assert res1.transcript == "First transcript"
        assert res2.transcript == "Second transcript"

    @pytest.mark.asyncio
    async def test_mock_stt_uses_router(self) -> None:
        """MockSTT uses router when provided."""
        stt = MockSTT(router=lambda inp: f"Routed: {inp.session_id}")
        inp = STTInput(session_id="s1", user_id="u1")

        res = await stt.transcribe(inp)

        assert res.transcript == "Routed: s1"

    @pytest.mark.asyncio
    async def test_mock_stt_fallback_when_exhausted(self) -> None:
        """MockSTT falls back to default when transcripts exhausted."""
        stt = MockSTT(transcripts=[])
        inp = STTInput(session_id="s1", user_id="u1")

        res = await stt.transcribe(inp)

        assert res.transcript == "This is a mock transcript from the candidate."

    @pytest.mark.asyncio
    async def test_mock_stt_records_calls(self) -> None:
        """MockSTT records every transcribe call."""
        stt = MockSTT()
        inp = STTInput(session_id="s1", user_id="u1", language="en")

        await stt.transcribe(inp)

        assert len(stt.calls) == 1
        assert stt.calls[0]["session_id"] == "s1"
        assert stt.calls[0]["user_id"] == "u1"
        assert stt.calls[0]["language"] == "en"

    @pytest.mark.asyncio
    async def test_mock_stt_result_metadata(self) -> None:
        """MockSTT result includes metadata."""
        stt = MockSTT(model="test-stt", latency_ms=75, confidence=0.9)
        inp = STTInput(session_id="s1", user_id="u1")

        res = await stt.transcribe(inp)

        assert res.provider == SpeechProvider.LOCAL
        assert res.model == "test-stt"
        assert res.latency_ms == 75
        assert res.confidence == 0.9
        assert res.language_detected == "en"
        assert res.warnings == []
        assert res.errors == []

    @pytest.mark.asyncio
    async def test_create_mock_stt_factory(self) -> None:
        """create_mock_stt factory works."""
        stt = create_mock_stt("Custom transcript")
        inp = STTInput(session_id="s1", user_id="u1")
        res = await stt.transcribe(inp)
        assert res.transcript == "Custom transcript"


class TestMockTTS:
    """Deterministic MockTTS behavior."""

    @pytest.mark.asyncio
    async def test_mock_tts_returns_configured_chunks(self) -> None:
        """MockTTS returns audio chunks in sequence."""
        tts = MockTTS(audio_chunks=[b"chunk1", b"chunk2"])
        inp = TTSInput(text="Hello", session_id="s1", user_id="u1")

        res = await tts.synthesize(inp)

        assert res.audio_data == b"chunk1chunk2"
        assert res.format == AudioFormat.MP3
        assert res.provider == SpeechProvider.LOCAL
        assert res.voice == "mock-voice"

    @pytest.mark.asyncio
    async def test_mock_tts_stream_emits_events(self) -> None:
        """MockTTS stream emits start, chunk, complete events."""
        tts = MockTTS(audio_chunks=[b"a", b"b"], chunk_size_ms=0)
        inp = TTSInput(text="Hello world", session_id="s1", user_id="u1")

        events = []
        async for evt in tts.stream(inp):
            events.append(evt)

        assert len(events) == 4  # start + 2 chunks + complete
        assert events[0].event_type == "start"
        assert events[1].event_type == "chunk"
        assert events[1].chunk.chunk_index == 0
        assert events[2].event_type == "chunk"
        assert events[2].chunk.chunk_index == 1
        assert events[2].chunk.is_final is True
        assert events[3].event_type == "complete"

    @pytest.mark.asyncio
    async def test_mock_tts_stream_delay(self) -> None:
        """MockTTS stream respects chunk delay."""
        import time

        tts = MockTTS(audio_chunks=[b"x", b"y"], chunk_size_ms=10)
        inp = TTSInput(text="test", session_id="s1", user_id="u1")

        start = time.perf_counter()
        events = []
        async for evt in tts.stream(inp):
            events.append(evt)
        elapsed = time.perf_counter() - start

        # Should have slept for ~20ms total (2 chunks * 10ms)
        assert elapsed >= 0.015  # Allow some margin

    @pytest.mark.asyncio
    async def test_mock_tts_records_calls(self) -> None:
        """MockTTS records synthesize and stream calls."""
        tts = MockTTS()
        inp = TTSInput(text="Hello", session_id="s1", user_id="u1", voice="nova")

        await tts.synthesize(inp)
        # Stream is an async generator, iterate it
        events = []
        async for _ in tts.stream(inp):
            events.append(_)

        assert len(tts.calls) == 1
        assert tts.calls[0]["text"] == "Hello"
        assert tts.calls[0]["voice"] == "nova"

        assert len(tts.stream_calls) == 1
        assert tts.stream_calls[0]["text"] == "Hello"
        assert len(events) > 0  # At least some events emitted

    @pytest.mark.asyncio
    async def test_mock_tts_result_metadata(self) -> None:
        """MockTTS result includes metadata."""
        tts = MockTTS(model="test-tts", voice="test-voice", latency_ms=40)
        inp = TTSInput(text="Hi", session_id="s1", user_id="u1")

        res = await tts.synthesize(inp)

        assert res.provider == SpeechProvider.LOCAL
        assert res.model == "test-tts"
        assert res.voice == "test-voice"
        assert res.first_audio_latency_ms == 40
        assert res.total_latency_ms == 40
        assert res.warnings == []
        assert res.errors == []

    @pytest.mark.asyncio
    async def test_create_mock_tts_factory(self) -> None:
        """create_mock_tts factory works."""
        tts = create_mock_tts(b"custom audio")
        inp = TTSInput(text="Hi", session_id="s1", user_id="u1")
        res = await tts.synthesize(inp)
        assert res.audio_data == b"custom audio"


class TestSpeechProviderConfig:
    """SpeechProviderConfig validation."""

    def test_speech_config_is_voice_enabled(self) -> None:
        """is_voice_enabled reflects provider settings."""
        from app.schemas.speech import SpeechProvider, SpeechSessionConfig, STTConfig

        cfg = SpeechSessionConfig(
            stt=STTConfig(provider=SpeechProvider.LOCAL),
            tts=TTSConfig(provider=SpeechProvider.LOCAL),
        )
        assert cfg.is_voice_enabled is True

    def test_speech_config_not_voice_enabled(self) -> None:
        """is_voice_enabled is False when any provider is NONE."""
        from app.schemas.speech import SpeechProvider, SpeechSessionConfig, STTConfig

        cfg = SpeechSessionConfig(
            stt=STTConfig(provider=SpeechProvider.NONE),
            tts=TTSConfig(provider=SpeechProvider.LOCAL),
        )
        assert cfg.is_voice_enabled is False

    def test_speech_config_ptt_settings(self) -> None:
        """PTT settings are present."""
        from app.schemas.speech import SpeechSessionConfig

        cfg = SpeechSessionConfig()
        assert cfg.ptt_enabled is False
        assert cfg.ptt_activation_threshold == 0.01
        assert cfg.ptt_silence_timeout_ms == 1500