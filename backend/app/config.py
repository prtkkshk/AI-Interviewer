"""Application settings and model profiles.

The model name lives here and nowhere else. If the machine is upgraded, changing
``AIC_MODEL_PROFILE`` is the entire migration (design.md s3, design-v2.md s2.2).
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _load_env_file() -> None:
    if "pytest" in sys.modules or "PYTEST_CURRENT_TEST" in os.environ:
        return
    for env_path in [
        Path(".env"),
        Path("../.env"),
        Path(__file__).resolve().parent.parent.parent / ".env",
    ]:
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip("'\"")
                if k not in os.environ:
                    os.environ[k] = v


_load_env_file()


def normalize_database_url(v: str) -> str:
    """Hosted Postgres gives postgres://... ; SQLAlchemy needs the psycopg driver name."""
    if v.startswith("postgres://"):
        v = "postgresql+psycopg://" + v[len("postgres://") :]
    elif v.startswith("postgresql://"):
        v = "postgresql+psycopg://" + v[len("postgresql://") :]
    return v


class ModelProfile(BaseModel):
    name: str
    provider_type: Literal["openai", "ollama", "mock", "gemini"]
    interviewer_model: str
    classifier_model: str
    evaluator_model: str
    embedding_model: str
    num_ctx: int = 4096
    supports_dynamic_interviewer: bool = False
    notes: str = ""

    def model_for(self, call_type: str = "interviewer") -> str:
        if call_type in ("classifier", "classify", "critic"):
            return self.classifier_model
        if call_type in ("evaluator", "evaluation"):
            return self.evaluator_model
        if call_type in ("embedding", "embed"):
            return self.embedding_model
        return self.interviewer_model


MODEL_PROFILES: dict[str, ModelProfile] = {
    "openai-fast": ModelProfile(
        name="openai-fast",
        provider_type="openai",
        interviewer_model="gpt-5-nano",
        classifier_model="gpt-5-nano",
        evaluator_model="gpt-5-nano",
        embedding_model="text-embedding-3-small",
        num_ctx=32768,
        supports_dynamic_interviewer=True,
        notes=(
            "Cheapest OpenAI tier across interviewer, classifier, and evaluator. "
            "Verify gpt-5-nano is still the current cheapest general-purpose OpenAI model "
            "at platform.openai.com/docs/models before relying on this long-term."
        ),
    ),
    "local": ModelProfile(
        name="local",
        provider_type="ollama",
        interviewer_model="qwen2.5:3b-instruct-q4_K_M",
        classifier_model="qwen2.5:3b-instruct-q4_K_M",
        evaluator_model="qwen2.5:3b-instruct-q4_K_M",
        embedding_model="local",
        num_ctx=4096,
        notes="Ollama 3B local model for offline dev and zero-cost prompt iteration.",
    ),
    "fast": ModelProfile(
        name="fast",
        provider_type="ollama",
        interviewer_model="qwen2.5:3b-instruct-q4_K_M",
        classifier_model="qwen2.5:3b-instruct-q4_K_M",
        evaluator_model="qwen2.5:3b-instruct-q4_K_M",
        embedding_model="local",
        num_ctx=4096,
        notes="v1 alias for local fast profile.",
    ),
    "quality": ModelProfile(
        name="quality",
        provider_type="ollama",
        interviewer_model="qwen2.5:7b-instruct-q4_K_M",
        classifier_model="qwen2.5:3b-instruct-q4_K_M",
        evaluator_model="qwen2.5:7b-instruct-q4_K_M",
        embedding_model="local",
        num_ctx=4096,
        notes="v1 alias for local quality profile.",
    ),
    "gemini-fast": ModelProfile(
        name="gemini-fast",
        provider_type="gemini",
        interviewer_model="gemini-1.5-flash",
        classifier_model="gemini-1.5-flash-lite",
        evaluator_model="gemini-1.5-flash",
        embedding_model="gemini-embedding-001",
        num_ctx=1000000,
        supports_dynamic_interviewer=True,
        notes="Gemini fast profile: Flash for generation/eval, Flash-Lite for classifiers.",
    ),
    "gemini-quality": ModelProfile(
        name="gemini-quality",
        provider_type="gemini",
        interviewer_model="gemini-1.5-pro",
        classifier_model="gemini-1.5-flash-lite",
        evaluator_model="gemini-1.5-pro",
        embedding_model="gemini-embedding-001",
        num_ctx=2000000,
        supports_dynamic_interviewer=True,
        notes="Gemini quality profile: Pro for generation/eval, Flash-Lite for classifiers.",
    ),
    "mock": ModelProfile(
        name="mock",
        provider_type="mock",
        interviewer_model="mock",
        classifier_model="mock",
        evaluator_model="mock",
        embedding_model="mock",
        num_ctx=4096,
        notes="No model. Used by the automated test suite.",
    ),
}

# Sampling is fixed by the role of the call, never left to chance (design.md s3).
TEMPERATURE_INTERVIEWER = 0.7
TEMPERATURE_CLASSIFIER = 0.0
TEMPERATURE_EVALUATOR = 0.1


class V2FeatureFlags(BaseModel):
    """V2 feature flags. All default to False to preserve V1 behavior."""

    engine_enabled: bool = Field(
        default=False,
        description="Enable V2 dynamic interviewer engine",
    )
    turn_analyzer_enabled: bool = Field(
        default=False,
        description="Enable V2 TurnAnalyzer for answer classification",
    )
    planner_enabled: bool = Field(
        default=False,
        description="Enable V2 InterviewPlanner for coverage tracking",
    )
    difficulty_enabled: bool = Field(
        default=False,
        description="Enable V2 difficulty model",
    )
    termination_enabled: bool = Field(
        default=False,
        description="Enable V2 termination logic",
    )
    streaming_enabled: bool = Field(
        default=False,
        description="Enable V2 SSE/streaming for interviewer responses",
    )
    voice_enabled: bool = Field(
        default=False,
        description="Enable V2 voice modality (STT/TTS)",
    )

    @model_validator(mode="after")
    def validate_voice_requires_streaming(self) -> V2FeatureFlags:
        if self.voice_enabled and not self.streaming_enabled:
            raise ValueError("voice_enabled requires streaming_enabled to be true")
        return self


class SpeechProviderConfig(BaseModel):
    """Speech provider configuration. Provider-agnostic."""

    stt_provider: Literal["none", "openai", "gemini", "local"] = Field(
        default="none",
        description="Speech-to-text provider",
    )
    tts_provider: Literal["none", "openai", "gemini", "local"] = Field(
        default="none",
        description="Text-to-speech provider",
    )
    stt_model: str | None = Field(
        default=None,
        description="STT model name (provider-specific)",
    )
    tts_voice: str | None = Field(
        default=None,
        description="TTS voice name (provider-specific)",
    )
    stt_language: str = Field(
        default="en",
        description="STT language code",
    )

    @field_validator("stt_model")
    @classmethod
    def validate_stt_model(cls, v: str | None, info: Any) -> str | None:
        if v is not None and info.data.get("stt_provider") == "none":
            raise ValueError("stt_model cannot be set when stt_provider is 'none'")
        return v

    @field_validator("tts_voice")
    @classmethod
    def validate_tts_voice(cls, v: str | None, info: Any) -> str | None:
        if v is not None and info.data.get("tts_provider") == "none":
            raise ValueError("tts_voice cannot be set when tts_provider is 'none'")
        return v


class InterviewDepthConfig(BaseModel):
    """Interview depth/duration configuration. Locked V2 values."""

    # Short: 20 min target / 25 min hard max
    short_target_minutes: int = Field(default=20, ge=1)
    short_hard_max_minutes: int = Field(default=25, ge=1)

    # Medium: 30-35 min target / 40 min hard max
    medium_target_minutes: int = Field(default=30, ge=1)
    medium_hard_max_minutes: int = Field(default=40, ge=1)

    # Complete/Expert: ~60 min target / 65 min hard max
    complete_target_minutes: int = Field(default=60, ge=1)
    complete_hard_max_minutes: int = Field(default=65, ge=1)

    # Internal safety turn budget (max turns before forced close)
    safety_max_turns: int = Field(default=12, ge=1, le=50)

    @model_validator(mode="after")
    def validate_durations(self) -> InterviewDepthConfig:
        if self.short_hard_max_minutes <= self.short_target_minutes:
            raise ValueError("short_hard_max_minutes must be > short_target_minutes")
        if self.medium_hard_max_minutes <= self.medium_target_minutes:
            raise ValueError("medium_hard_max_minutes must be > medium_target_minutes")
        if self.complete_hard_max_minutes <= self.complete_target_minutes:
            raise ValueError("complete_hard_max_minutes must be > complete_target_minutes")
        return self

    def get_depth_config(self, depth: str) -> tuple[int, int]:
        """Get (target_minutes, hard_max_minutes) for a depth name."""
        depth = depth.lower()
        if depth == "short":
            return (self.short_target_minutes, self.short_hard_max_minutes)
        if depth == "medium":
            return (self.medium_target_minutes, self.medium_hard_max_minutes)
        if depth in ("complete", "expert"):
            return (self.complete_target_minutes, self.complete_hard_max_minutes)
        raise ValueError(
            f"Invalid depth: {depth}. Expected 'short', 'medium', 'complete', or 'expert'."
        )


class ModelRoleConfig(BaseModel):
    """Logical role-based model configuration. Maps logical roles to profile call types."""

    blueprint: str = Field(
        default="interviewer",
        description="Model role for blueprint generation",
    )
    turn_analysis: str = Field(
        default="classifier",
        description="Model role for turn analysis/classification",
    )
    planner_advisor: str = Field(
        default="classifier",
        description="Model role for planner advisor",
    )
    question_generation: str = Field(
        default="interviewer",
        description="Model role for question generation",
    )
    critic: str = Field(
        default="classifier",
        description="Model role for critic/validation",
    )
    evaluation: str = Field(
        default="evaluator",
        description="Model role for evaluation scoring",
    )
    embedding: str = Field(
        default="embedding",
        description="Model role for embeddings",
    )

    VALID_ROLES: ClassVar[set[str]] = {"interviewer", "classifier", "evaluator", "embedding"}

    @field_validator(
        "blueprint",
        "turn_analysis",
        "planner_advisor",
        "question_generation",
        "critic",
        "evaluation",
        "embedding",
    )
    @classmethod
    def validate_role(cls, v: str) -> str:
        if v not in cls.VALID_ROLES:
            raise ValueError(f"Invalid model role: {v}. Expected one of {sorted(cls.VALID_ROLES)}")
        return v


class CostConfig(BaseModel):
    """Cost configuration. Preserves existing session cost cap."""

    session_cost_cap_usd: float = Field(
        default=0.50,
        ge=0.0,
        description="Hard cost cap per session in USD",
    )
    cost_cap_grace_turns: int = Field(
        default=2,
        ge=0,
        description="Number of turns after cap before forced close",
    )
    enable_cost_tracking: bool = Field(
        default=True,
        description="Enable cost tracking (instrumented_call records cost)",
    )


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AIC_",
        env_file=None,
        extra="ignore",
        protected_namespaces=(),
    )

    database_url: str = "sqlite:///./aic.db"

    @field_validator("database_url")
    @classmethod
    def _normalize_database_url(cls, v: str) -> str:
        return normalize_database_url(v)

    # Provider & Model selection
    openai_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434"
    model_profile: str = "openai-fast"
    model_name: str | None = None
    llm_timeout_s: float = 180.0

    cors_origins: str = "http://localhost:5183"
    dev_user_id: str = "dev-user-0000000000000000000000000"
    debug_prompts: bool = False
    session_cost_cap_usd: float = 0.50

    # Phase 8 — auth
    session_secret_key: str = "CHANGE-ME-generate-with-secrets-token_hex-32"
    session_cookie_name: str = "aic_session"
    setup_token: str | None = None  # protects the one-time /api/admin/setup endpoint
    cookie_secure: bool = False  # set AIC_COOKIE_SECURE=true in production (HTTPS)

    # Money safety
    invite_code: str | None = None  # if set, sign-up requires this code

    # V2 Feature Flags
    v2_engine_enabled: bool = True
    v2_turn_analyzer_enabled: bool = True
    v2_planner_enabled: bool = True
    v2_difficulty_enabled: bool = True
    v2_termination_enabled: bool = True
    v2_streaming_enabled: bool = False
    v2_voice_enabled: bool = False
    # LangGraph orchestration cutover flag (migration plan Phase 1). Not read by
    # any runtime code until Phase 3 wires the controller factory.
    v2_langgraph_enabled: bool = True

    # V2 Speech configuration
    v2_stt_provider: Literal["none", "openai", "gemini", "local"] = "none"
    v2_tts_provider: Literal["none", "openai", "gemini", "local"] = "none"
    v2_stt_model: str | None = None
    v2_tts_voice: str | None = None
    v2_stt_language: str = "en"

    # V2 Interview depth configuration
    v2_short_target_minutes: int = 20
    v2_short_hard_max_minutes: int = 25
    v2_medium_target_minutes: int = 30
    v2_medium_hard_max_minutes: int = 40
    v2_complete_target_minutes: int = 60
    v2_complete_hard_max_minutes: int = 65
    v2_safety_max_turns: int = 12

    # V2 Model role configuration
    v2_blueprint_role: str = "interviewer"
    v2_turn_analysis_role: str = "classifier"
    v2_planner_advisor_role: str = "classifier"
    v2_question_generation_role: str = "interviewer"
    v2_critic_role: str = "classifier"
    v2_evaluation_role: str = "evaluator"
    v2_embedding_role: str = "embedding"

    # V2 Cost configuration
    v2_session_cost_cap_usd: float = 0.50
    v2_cost_cap_grace_turns: int = 2
    v2_enable_cost_tracking: bool = True

    @property
    def resolved_database_url(self) -> str:
        """AIC_DATABASE_URL wins; else the URL Vercel/Neon injects (DATABASE_URL/POSTGRES_URL)."""
        if "AIC_DATABASE_URL" in os.environ:
            return self.database_url
        for key in ("DATABASE_URL", "POSTGRES_URL"):
            if os.environ.get(key):
                return normalize_database_url(os.environ[key])
        return self.database_url

    @property
    def profile(self) -> ModelProfile:
        try:
            return MODEL_PROFILES[self.model_profile]
        except KeyError as exc:  # pragma: no cover - configuration error
            raise ValueError(
                f"Unknown AIC_MODEL_PROFILE={self.model_profile!r}. "
                f"Expected one of {sorted(MODEL_PROFILES)}."
            ) from exc

    @property
    def resolved_openai_api_key(self) -> str | None:
        return self.openai_api_key or os.getenv("OPENAI_API_KEY")

    @property
    def resolved_model_name(self) -> str:
        return self.model_name or self.profile.interviewer_model

    def resolved_model_for(self, call_type: str = "interviewer") -> str:
        return self.model_name or self.profile.model_for(call_type)

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    # V2 Feature Flags property
    @property
    def v2_flags(self) -> V2FeatureFlags:
        return V2FeatureFlags(
            engine_enabled=self.v2_engine_enabled,
            turn_analyzer_enabled=self.v2_turn_analyzer_enabled,
            planner_enabled=self.v2_planner_enabled,
            difficulty_enabled=self.v2_difficulty_enabled,
            termination_enabled=self.v2_termination_enabled,
            streaming_enabled=self.v2_streaming_enabled,
            voice_enabled=self.v2_voice_enabled,
        )

    @property
    def v2_speech(self) -> SpeechProviderConfig:
        return SpeechProviderConfig(
            stt_provider=self.v2_stt_provider,
            tts_provider=self.v2_tts_provider,
            stt_model=self.v2_stt_model,
            tts_voice=self.v2_tts_voice,
            stt_language=self.v2_stt_language,
        )

    @property
    def v2_depth(self) -> InterviewDepthConfig:
        return InterviewDepthConfig(
            short_target_minutes=self.v2_short_target_minutes,
            short_hard_max_minutes=self.v2_short_hard_max_minutes,
            medium_target_minutes=self.v2_medium_target_minutes,
            medium_hard_max_minutes=self.v2_medium_hard_max_minutes,
            complete_target_minutes=self.v2_complete_target_minutes,
            complete_hard_max_minutes=self.v2_complete_hard_max_minutes,
            safety_max_turns=self.v2_safety_max_turns,
        )

    @property
    def v2_model_roles(self) -> ModelRoleConfig:
        return ModelRoleConfig(
            blueprint=self.v2_blueprint_role,
            turn_analysis=self.v2_turn_analysis_role,
            planner_advisor=self.v2_planner_advisor_role,
            question_generation=self.v2_question_generation_role,
            critic=self.v2_critic_role,
            evaluation=self.v2_evaluation_role,
            embedding=self.v2_embedding_role,
        )

    @property
    def v2_cost(self) -> CostConfig:
        return CostConfig(
            session_cost_cap_usd=self.v2_session_cost_cap_usd,
            cost_cap_grace_turns=self.v2_cost_cap_grace_turns,
            enable_cost_tracking=self.v2_enable_cost_tracking,
        )

    @model_validator(mode="after")
    def validate_v2_config(self) -> Settings:
        # Validate V2 flags: voice requires streaming
        if self.v2_voice_enabled and not self.v2_streaming_enabled:
            raise ValueError("AIC_V2_VOICE_ENABLED requires AIC_V2_STREAMING_ENABLED=true")

        # Validate depth values
        if self.v2_short_hard_max_minutes <= self.v2_short_target_minutes:
            raise ValueError("AIC_V2_SHORT_HARD_MAX_MINUTES must be > AIC_V2_SHORT_TARGET_MINUTES")
        if self.v2_medium_hard_max_minutes <= self.v2_medium_target_minutes:
            raise ValueError(
                "AIC_V2_MEDIUM_HARD_MAX_MINUTES must be > AIC_V2_MEDIUM_TARGET_MINUTES"
            )
        if self.v2_complete_hard_max_minutes <= self.v2_complete_target_minutes:
            raise ValueError(
                "AIC_V2_COMPLETE_HARD_MAX_MINUTES must be > AIC_V2_COMPLETE_TARGET_MINUTES"
            )
        if self.v2_safety_max_turns < 1 or self.v2_safety_max_turns > 50:
            raise ValueError("AIC_V2_SAFETY_MAX_TURNS must be between 1 and 50")

        # Validate model roles
        valid_roles = {"interviewer", "classifier", "evaluator", "embedding"}
        for attr_name in [
            "v2_blueprint_role",
            "v2_turn_analysis_role",
            "v2_planner_advisor_role",
            "v2_question_generation_role",
            "v2_critic_role",
            "v2_evaluation_role",
            "v2_embedding_role",
        ]:
            value = getattr(self, attr_name)
            if value not in valid_roles:
                raise ValueError(
                    f"{attr_name}={value!r} is invalid. Expected one of {sorted(valid_roles)}"
                )

        # Validate speech config
        if self.v2_stt_model and self.v2_stt_provider == "none":
            raise ValueError("AIC_V2_STT_MODEL cannot be set when AIC_V2_STT_PROVIDER=none")
        if self.v2_tts_voice and self.v2_tts_provider == "none":
            raise ValueError("AIC_V2_TTS_VOICE cannot be set when AIC_V2_TTS_PROVIDER=none")

        # Validate cost config
        if self.v2_session_cost_cap_usd < 0:
            raise ValueError("AIC_V2_SESSION_COST_CAP_USD must be >= 0")
        if self.v2_cost_cap_grace_turns < 0:
            raise ValueError("AIC_V2_COST_CAP_GRACE_TURNS must be >= 0")

        return self

    def resolved_model_for_role(self, role: str) -> str:
        """Resolve a logical role to a concrete model name via the active profile."""
        role_map = {
            "interviewer": self.profile.interviewer_model,
            "classifier": self.profile.classifier_model,
            "evaluator": self.profile.evaluator_model,
            "embedding": self.profile.embedding_model,
        }
        if role not in role_map:
            raise ValueError(f"Unknown model role: {role}. Expected one of {sorted(role_map)}")
        return self.model_name or role_map[role]


@lru_cache
def get_settings() -> Settings:
    return Settings()
