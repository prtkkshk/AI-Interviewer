"""V2 Speech contracts — STT, TTS, and shared types.

These are typed contracts only. No provider implementations.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# --- Shared types ---


class SpeechProvider(StrEnum):
    """Supported speech providers."""

    NONE = "none"
    OPENAI = "openai"
    GEMINI = "gemini"
    LOCAL = "local"


class AudioFormat(StrEnum):
    """Supported audio formats."""

    WEBM = "webm"
    MP3 = "mp3"
    WAV = "wav"
    OGG = "ogg"
    M4A = "m4a"


# --- STT (Speech-to-Text) ---


class STTInput(BaseModel):
    """Input for STT request."""

    model_config = ConfigDict(extra="ignore")

    audio_data: bytes | None = None  # Raw audio bytes
    audio_file_ref: str | None = None  # Reference to stored file
    mime_type: str = "audio/webm"
    session_id: str
    user_id: str
    language: str = "en"
    prompt: str | None = None  # Optional context/hint for the model


class STTResult(BaseModel):
    """Result from STT processing."""

    model_config = ConfigDict(extra="ignore")

    transcript: str
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    provider: SpeechProvider
    model: str
    latency_ms: int
    language_detected: str | None = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class STTConfig(BaseModel):
    """STT provider configuration."""

    model_config = ConfigDict(extra="ignore")

    provider: SpeechProvider = SpeechProvider.NONE
    model: str | None = None
    language: str = "en"
    enable_punctuation: bool = True
    enable_profanity_filter: bool = True


# --- TTS (Text-to-Speech) ---


class TTSInput(BaseModel):
    """Input for TTS request."""

    model_config = ConfigDict(extra="ignore")

    text: str = Field(min_length=1, max_length=5000)
    voice: str | None = None
    session_id: str
    user_id: str
    language: str = "en"
    streaming: bool = True
    chunk_size_ms: int = 200
    format: AudioFormat = AudioFormat.MP3


class TTSChunk(BaseModel):
    """A single TTS audio chunk (for streaming)."""

    model_config = ConfigDict(extra="ignore")

    chunk_index: int
    audio_data: bytes
    is_final: bool
    format: AudioFormat


class TTSResult(BaseModel):
    """Result from TTS processing (non-streaming)."""

    model_config = ConfigDict(extra="ignore")

    audio_data: bytes
    format: AudioFormat
    provider: SpeechProvider
    model: str
    voice: str
    first_audio_latency_ms: int
    total_latency_ms: int
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class TTSEvent(BaseModel):
    """Streaming TTS event."""

    model_config = ConfigDict(extra="ignore")

    event_type: Literal["start", "chunk", "complete", "error"]
    chunk: TTSChunk | None = None
    provider: SpeechProvider
    model: str
    voice: str
    first_audio_latency_ms: int | None = None
    total_latency_ms: int | None = None
    error: str | None = None


class TTSConfig(BaseModel):
    """TTS provider configuration."""

    model_config = ConfigDict(extra="ignore")

    provider: SpeechProvider = SpeechProvider.NONE
    model: str | None = None
    voice: str | None = None
    language: str = "en"
    streaming: bool = True


# --- Shared Speech Session Config ---


class SpeechSessionConfig(BaseModel):
    """Complete speech configuration for a session."""

    model_config = ConfigDict(extra="ignore")

    stt: STTConfig = Field(default_factory=STTConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)

    # PTT (Push-to-Talk) settings
    ptt_enabled: bool = False
    ptt_activation_threshold: float = 0.01
    ptt_silence_timeout_ms: int = 1500

    @property
    def is_voice_enabled(self) -> bool:
        return self.stt.provider != SpeechProvider.NONE and self.tts.provider != SpeechProvider.NONE
