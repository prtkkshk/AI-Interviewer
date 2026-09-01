"""Provider-agnostic STT/TTS contracts and implementations.

Business logic depends on these Protocols and never on specific speech providers.
Deterministic mock implementations enable zero-network tests for the voice path.
"""

from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

from app.schemas.speech import (
    AudioFormat,
    SpeechProvider,
    STTConfig,
    STTInput,
    STTResult,
    TTSChunk,
    TTSConfig,
    TTSEvent,
    TTSInput,
    TTSResult,
)

logger = logging.getLogger("aic.speech")


# =============================================================================
# Abstract Provider Interfaces
# =============================================================================

@dataclass(slots=True)
class STTProvider:
    """Provider-agnostic Speech-to-Text interface."""

    async def transcribe(self, input: STTInput) -> STTResult: ...

    async def health(self) -> dict[str, Any]: ...


@dataclass(slots=True)
class TTSProvider:
    """Provider-agnostic Text-to-Speech interface."""

    async def synthesize(self, input: TTSInput) -> TTSResult: ...

    async def stream(self, input: TTSInput) -> AsyncIterator[TTSEvent]: ...

    async def health(self) -> dict[str, Any]: ...


# =============================================================================
# Base Provider Classes (shared logic)
# =============================================================================

class BaseSTTProvider(ABC):
    """Base class for STT providers with common functionality."""

    def __init__(
        self,
        provider: SpeechProvider,
        model: str,
        language: str = "en",
    ) -> None:
        self._provider = provider
        self._model = model
        self._language = language

    @property
    def provider(self) -> SpeechProvider:
        return self._provider

    @property
    def model(self) -> str:
        return self._model

    @property
    def language(self) -> str:
        return self._language

    @abstractmethod
    async def _transcribe_impl(self, audio_data: bytes, mime_type: str, prompt: str | None) -> tuple[str, float | None]:
        """Implementation-specific transcription. Returns (transcript, confidence)."""
        ...

    async def transcribe(self, input: STTInput) -> STTResult:
        start = time.perf_counter()
        try:
            transcript, confidence = await self._transcribe_impl(
                input.audio_data or b"",
                input.mime_type,
                input.prompt,
            )
            latency_ms = int((time.perf_counter() - start) * 1000)

            return STTResult(
                transcript=transcript,
                confidence=confidence,
                provider=self._provider,
                model=self._model,
                latency_ms=latency_ms,
                language_detected=self._language,
                warnings=[],
                errors=[],
            )
        except Exception as e:
            logger.exception("STT transcription failed: %s", e)
            latency_ms = int((time.perf_counter() - start) * 1000)
            return STTResult(
                transcript="",
                confidence=None,
                provider=self._provider,
                model=self._model,
                latency_ms=latency_ms,
                language_detected=self._language,
                warnings=[],
                errors=[str(e)],
            )

    async def health(self) -> dict[str, Any]:
        return {"ok": True, "reachable": True, "model": self._model, "model_present": True}


class BaseTTSProvider(ABC):
    """Base class for TTS providers with common functionality."""

    def __init__(
        self,
        provider: SpeechProvider,
        model: str,
        voice: str,
        language: str = "en",
    ) -> None:
        self._provider = provider
        self._model = model
        self._voice = voice
        self._language = language

    @property
    def provider(self) -> SpeechProvider:
        return self._provider

    @property
    def model(self) -> str:
        return self._model

    @property
    def voice(self) -> str:
        return self._voice

    @abstractmethod
    async def _synthesize_impl(self, text: str, format: AudioFormat) -> tuple[bytes, int, int]:
        """Implementation-specific synthesis. Returns (audio_data, first_audio_latency_ms, total_latency_ms)."""
        ...

    async def synthesize(self, input: TTSInput) -> TTSResult:
        start = time.perf_counter()
        try:
            audio_data, first_audio_latency_ms, total_latency_ms = await self._synthesize_impl(
                input.text,
                input.format,
            )
            return TTSResult(
                audio_data=audio_data,
                format=input.format,
                provider=self._provider,
                model=self._model,
                voice=input.voice or self._voice,
                first_audio_latency_ms=first_audio_latency_ms,
                total_latency_ms=total_latency_ms,
                warnings=[],
                errors=[],
            )
        except Exception as e:
            logger.exception("TTS synthesis failed: %s", e)
            return TTSResult(
                audio_data=b"",
                format=input.format,
                provider=self._provider,
                model=self._model,
                voice=input.voice or self._voice,
                first_audio_latency_ms=0,
                total_latency_ms=int((time.perf_counter() - start) * 1000),
                warnings=[],
                errors=[str(e)],
            )

    async def stream(self, input: TTSInput) -> AsyncIterator[TTSEvent]:
        """Default streaming implementation: synthesize then chunk."""
        yield TTSEvent(
            event_type="start",
            provider=self._provider,
            model=self._model,
            voice=input.voice or self._voice,
            first_audio_latency_ms=0,
        )

        try:
            audio_data, first_audio_latency_ms, total_latency_ms = await self._synthesize_impl(
                input.text,
                input.format,
            )

            # Chunk the audio for streaming
            chunk_size = max(1024, len(audio_data) // 10)  # Roughly 10 chunks
            for i in range(0, len(audio_data), chunk_size):
                chunk = audio_data[i:i + chunk_size]
                is_final = (i + chunk_size) >= len(audio_data)
                if self._chunk_delay_ms > 0:
                    await asyncio.sleep(self._chunk_delay_ms / 1000.0)
                yield TTSEvent(
                    event_type="chunk",
                    chunk=TTSChunk(
                        chunk_index=i // chunk_size,
                        audio_data=chunk,
                        is_final=is_final,
                        format=input.format,
                    ),
                    provider=self._provider,
                    model=self._model,
                    voice=input.voice or self._voice,
                )

            yield TTSEvent(
                event_type="complete",
                provider=self._provider,
                model=self._model,
                voice=input.voice or self._voice,
                total_latency_ms=total_latency_ms,
            )
        except Exception as e:
            logger.exception("TTS streaming failed: %s", e)
            yield TTSEvent(
                event_type="error",
                provider=self._provider,
                model=self._model,
                voice=input.voice or self._voice,
                error=str(e),
            )

    async def health(self) -> dict[str, Any]:
        return {"ok": True, "reachable": True, "model": self._model, "model_present": True}

    # Configurable chunk delay for testing
    _chunk_delay_ms: int = 0


# =============================================================================
# OpenAI Provider Adapters
# =============================================================================

class OpenAISTTProvider(BaseSTTProvider):
    """OpenAI Whisper STT provider."""

    def __init__(
        self,
        api_key: str,
        model: str = "whisper-1",
        language: str = "en",
    ) -> None:
        super().__init__(SpeechProvider.OPENAI, model, language)
        self._api_key = api_key
        self._base_url = "https://api.openai.com/v1"

    async def _transcribe_impl(self, audio_data: bytes, mime_type: str, prompt: str | None) -> tuple[str, float | None]:
        import httpx

        if not audio_data:
            raise ValueError("No audio data provided")

        # Prepare form data
        files = {
            "file": ("audio.webm", audio_data, mime_type),
            "model": (None, self._model),
            "language": (None, self._language),
            "response_format": (None, "verbose_json"),
        }
        if prompt:
            files["prompt"] = (None, prompt)

        headers = {"Authorization": f"Bearer {self._api_key}"}
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(f"{self._base_url}/audio/transcriptions", files=files, headers=headers)
            response.raise_for_status()
            data = response.json()

        transcript = data.get("text", "").strip()
        # Whisper doesn't provide per-segment confidence in verbose_json by default
        # We can compute average segment confidence if available
        confidence = None
        if "segments" in data and data["segments"]:
            confidences = [seg.get("avg_logprob", 0) for seg in data["segments"]]
            # Convert logprob to probability-like score
            import math
            confidence = sum(math.exp(c) for c in confidences) / len(confidences) if confidences else None

        return transcript, confidence


class OpenAITTSProvider(BaseTTSProvider):
    """OpenAI TTS provider."""

    def __init__(
        self,
        api_key: str,
        model: str = "tts-1",
        voice: str = "alloy",
        language: str = "en",
    ) -> None:
        super().__init__(SpeechProvider.OPENAI, model, voice, language)
        self._api_key = api_key
        self._base_url = "https://api.openai.com/v1"

    async def _synthesize_impl(self, text: str, format: AudioFormat) -> tuple[bytes, int, int]:
        import httpx

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self._model,
            "input": text,
            "voice": self._voice,
            "response_format": format.value,
        }

        first_audio_start = time.perf_counter()
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(f"{self._base_url}/audio/speech", json=payload, headers=headers)
            response.raise_for_status()
            audio_data = response.content
        first_audio_latency_ms = int((time.perf_counter() - first_audio_start) * 1000)
        total_latency_ms = int((time.perf_counter() - first_audio_start) * 1000)

        return audio_data, first_audio_latency_ms, total_latency_ms


# =============================================================================
# Gemini Provider Adapters (placeholder for future implementation)
# =============================================================================

class GeminiSTTProvider(BaseSTTProvider):
    """Gemini STT provider (placeholder - requires Gemini 1.5+ audio support)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-1.5-flash",
        language: str = "en",
    ) -> None:
        super().__init__(SpeechProvider.GEMINI, model, language)
        self._api_key = api_key

    async def _transcribe_impl(self, audio_data: bytes, mime_type: str, prompt: str | None) -> tuple[str, float | None]:
        # Placeholder - would use Gemini API when audio input is supported
        raise NotImplementedError("Gemini STT not yet implemented. Use OpenAI or Local provider.")

    async def health(self) -> dict[str, Any]:
        return {"ok": False, "reachable": False, "model": self._model, "model_present": False, "reason": "not_implemented"}


class GeminiTTSProvider(BaseTTSProvider):
    """Gemini TTS provider (placeholder - requires Gemini TTS API)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-1.5-flash",
        voice: str = "default",
        language: str = "en",
    ) -> None:
        super().__init__(SpeechProvider.GEMINI, model, voice, language)
        self._api_key = api_key

    async def _synthesize_impl(self, text: str, format: AudioFormat) -> tuple[bytes, int, int]:
        raise NotImplementedError("Gemini TTS not yet implemented. Use OpenAI or Local provider.")

    async def health(self) -> dict[str, Any]:
        return {"ok": False, "reachable": False, "model": self._model, "model_present": False, "reason": "not_implemented"}


# =============================================================================
# Local Provider Adapters (placeholder for local inference)
# =============================================================================

class LocalSTTProvider(BaseSTTProvider):
    """Local STT provider (placeholder for Whisper.cpp, faster-whisper, etc.)."""

    def __init__(
        self,
        model: str = "whisper-base",
        language: str = "en",
    ) -> None:
        super().__init__(SpeechProvider.LOCAL, model, language)

    async def _transcribe_impl(self, audio_data: bytes, mime_type: str, prompt: str | None) -> tuple[str, float | None]:
        # Placeholder - would use local Whisper inference
        raise NotImplementedError("Local STT not yet implemented. Use OpenAI provider.")

    async def health(self) -> dict[str, Any]:
        return {"ok": False, "reachable": False, "model": self._model, "model_present": False, "reason": "not_implemented"}


class LocalTTSProvider(BaseTTSProvider):
    """Local TTS provider (placeholder for Piper, Coqui, etc.)."""

    def __init__(
        self,
        model: str = "piper",
        voice: str = "en_US-lessac-medium",
        language: str = "en",
    ) -> None:
        super().__init__(SpeechProvider.LOCAL, model, voice, language)

    async def _synthesize_impl(self, text: str, format: AudioFormat) -> tuple[bytes, int, int]:
        raise NotImplementedError("Local TTS not yet implemented. Use OpenAI provider.")

    async def health(self) -> dict[str, Any]:
        return {"ok": False, "reachable": False, "model": self._model, "model_present": False, "reason": "not_implemented"}


# =============================================================================
# Mock Implementations (for testing)
# =============================================================================

class MockSTT:
    """Deterministic STT mock for testing. Zero network, instant, records every call."""

    def __init__(
        self,
        transcripts: list[str] | None = None,
        router: Callable[..., Any] | None = None,
        model: str = "mock-stt",
        latency_ms: int = 50,
        confidence: float = 0.95,
    ) -> None:
        self._transcripts = list(transcripts or [])
        self._router = router
        self.model = model
        self.calls: list[dict[str, Any]] = []
        self._latency_ms = latency_ms
        self._confidence = confidence

    async def transcribe(self, input: STTInput) -> STTResult:
        self.calls.append(
            {
                "session_id": input.session_id,
                "user_id": input.user_id,
                "mime_type": input.mime_type,
                "language": input.language,
                "prompt": input.prompt,
            }
        )
        if self._router is not None:
            transcript = self._router(input)
        elif self._transcripts:
            transcript = self._transcripts.pop(0)
        else:
            transcript = "This is a mock transcript from the candidate."
        return STTResult(
            transcript=transcript,
            confidence=self._confidence,
            provider=SpeechProvider.LOCAL,
            model=self.model,
            latency_ms=self._latency_ms,
            language_detected=input.language,
            warnings=[],
            errors=[],
        )

    async def health(self) -> dict[str, Any]:
        return {"ok": True, "reachable": True, "model": self.model, "model_present": True}


class MockTTS:
    """Deterministic TTS mock for testing. Zero network, instant, records every call."""

    def __init__(
        self,
        audio_chunks: list[bytes] | None = None,
        model: str = "mock-tts",
        voice: str = "mock-voice",
        latency_ms: int = 30,
        chunk_size_ms: int = 200,
    ) -> None:
        self._audio_chunks = list(audio_chunks or [b"mock-audio-chunk"])
        self.model = model
        self.voice = voice
        self.calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []
        self._latency_ms = latency_ms
        self._chunk_size_ms = chunk_size_ms

    async def synthesize(self, input: TTSInput) -> TTSResult:
        self.calls.append(
            {
                "text": input.text,
                "voice": input.voice,
                "session_id": input.session_id,
                "user_id": input.user_id,
                "language": input.language,
                "format": input.format,
            }
        )
        # Concatenate all chunks into single audio
        audio_data = b"".join(self._audio_chunks)
        return TTSResult(
            audio_data=audio_data,
            format=input.format,
            provider=SpeechProvider.LOCAL,
            model=self.model,
            voice=input.voice or self.voice,
            first_audio_latency_ms=self._latency_ms,
            total_latency_ms=self._latency_ms,
            warnings=[],
            errors=[],
        )

    async def stream(self, input: TTSInput) -> AsyncIterator[TTSEvent]:
        """Stream TTS events for the given input."""
        self.stream_calls.append(
            {
                "text": input.text,
                "voice": input.voice,
                "session_id": input.session_id,
                "user_id": input.user_id,
                "language": input.language,
            }
        )

        # Emit start event
        yield TTSEvent(
            event_type="start",
            provider=SpeechProvider.LOCAL,
            model=self.model,
            voice=input.voice or self.voice,
            first_audio_latency_ms=self._latency_ms,
        )

        # Emit chunk events
        for i, chunk in enumerate(self._audio_chunks):
            if self._chunk_size_ms > 0:
                await asyncio.sleep(self._chunk_size_ms / 1000.0)
            yield TTSEvent(
                event_type="chunk",
                chunk=TTSChunk(
                    chunk_index=i,
                    audio_data=chunk,
                    is_final=(i == len(self._audio_chunks) - 1),
                    format=input.format,
                ),
                provider=SpeechProvider.LOCAL,
                model=self.model,
                voice=input.voice or self.voice,
            )

        # Emit complete event
        yield TTSEvent(
            event_type="complete",
            provider=SpeechProvider.LOCAL,
            model=self.model,
            voice=input.voice or self.voice,
            total_latency_ms=self._latency_ms,
        )

    async def health(self) -> dict[str, Any]:
        return {"ok": True, "reachable": True, "model": self.model, "model_present": True}


# =============================================================================
# Factory Functions
# =============================================================================

def create_mock_stt(transcript: str = "Mock transcript from candidate.") -> MockSTT:
    """Factory for MockSTT with a single deterministic transcript."""
    return MockSTT(transcripts=[transcript])


def create_mock_tts(audio_data: bytes = b"mock-audio") -> MockTTS:
    """Factory for MockTTS with a single deterministic audio chunk."""
    return MockTTS(audio_chunks=[audio_data])


def create_stt_provider(config: STTConfig, api_key: str | None = None) -> STTProvider:
    """Create STT provider from configuration."""
    if config.provider == SpeechProvider.OPENAI:
        if not api_key:
            raise ValueError("OpenAI API key required for OpenAI STT")
        return OpenAISTTProvider(
            api_key=api_key,
            model=config.model or "whisper-1",
            language=config.language,
        )
    elif config.provider == SpeechProvider.GEMINI:
        if not api_key:
            raise ValueError("Gemini API key required for Gemini STT")
        return GeminiSTTProvider(
            api_key=api_key,
            model=config.model or "gemini-1.5-flash",
            language=config.language,
        )
    elif config.provider == SpeechProvider.LOCAL:
        return LocalSTTProvider(
            model=config.model or "whisper-base",
            language=config.language,
        )
    else:
        # NONE or unknown - return mock for testing
        return MockSTT()


def create_tts_provider(config: TTSConfig, api_key: str | None = None) -> TTSProvider:
    """Create TTS provider from configuration."""
    if config.provider == SpeechProvider.OPENAI:
        if not api_key:
            raise ValueError("OpenAI API key required for OpenAI TTS")
        return OpenAITTSProvider(
            api_key=api_key,
            model=config.model or "tts-1",
            voice=config.voice or "alloy",
            language=config.language,
        )
    elif config.provider == SpeechProvider.GEMINI:
        if not api_key:
            raise ValueError("Gemini API key required for Gemini TTS")
        return GeminiTTSProvider(
            api_key=api_key,
            model=config.model or "gemini-1.5-flash",
            voice=config.voice or "default",
            language=config.language,
        )
    elif config.provider == SpeechProvider.LOCAL:
        return LocalTTSProvider(
            model=config.model or "piper",
            voice=config.voice or "en_US-lessac-medium",
            language=config.language,
        )
    else:
        # NONE or unknown - return mock for testing
        return MockTTS()