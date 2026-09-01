"""Tests for V2 feature flags and configuration."""

from __future__ import annotations

import os

import pytest

from app.config import (
    MODEL_PROFILES,
    CostConfig,
    InterviewDepthConfig,
    ModelRoleConfig,
    Settings,
    SpeechProviderConfig,
    V2FeatureFlags,
)


def test_v2_flags_default_to_v1_safe_state():
    """V2 flags default to False, preserving V1 behavior."""
    # Clear any env vars that might affect settings
    for key in list(os.environ.keys()):
        if key.startswith("AIC_V2_"):
            del os.environ[key]

    # Create fresh settings
    settings = Settings()

    assert settings.v2_flags.engine_enabled is False
    assert settings.v2_flags.turn_analyzer_enabled is False
    assert settings.v2_flags.planner_enabled is False
    assert settings.v2_flags.difficulty_enabled is False
    assert settings.v2_flags.termination_enabled is False
    assert settings.v2_flags.streaming_enabled is False
    assert settings.v2_flags.voice_enabled is False


def test_v2_flags_can_be_enabled_independently():
    """Each V2 flag can be enabled independently via environment variables."""
    os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
    os.environ["AIC_V2_TURN_ANALYZER_ENABLED"] = "true"
    os.environ["AIC_V2_PLANNER_ENABLED"] = "true"
    os.environ["AIC_V2_DIFFICULTY_ENABLED"] = "true"
    os.environ["AIC_V2_TERMINATION_ENABLED"] = "true"
    os.environ["AIC_V2_STREAMING_ENABLED"] = "true"
    os.environ["AIC_V2_VOICE_ENABLED"] = "true"

    try:
        settings = Settings()

        assert settings.v2_flags.engine_enabled is True
        assert settings.v2_flags.turn_analyzer_enabled is True
        assert settings.v2_flags.planner_enabled is True
        assert settings.v2_flags.difficulty_enabled is True
        assert settings.v2_flags.termination_enabled is True
        assert settings.v2_flags.streaming_enabled is True
        assert settings.v2_flags.voice_enabled is True
    finally:
        for key in list(os.environ.keys()):
            if key.startswith("AIC_V2_"):
                del os.environ[key]


def test_v2_flags_can_be_disabled_again():
    """V2 flags can be disabled after being enabled."""
    os.environ["AIC_V2_ENGINE_ENABLED"] = "true"
    os.environ["AIC_V2_TURN_ANALYZER_ENABLED"] = "true"

    try:
        settings = Settings()
        assert settings.v2_flags.engine_enabled is True
        assert settings.v2_flags.turn_analyzer_enabled is True

        # Now disable
        os.environ["AIC_V2_ENGINE_ENABLED"] = "false"
        os.environ["AIC_V2_TURN_ANALYZER_ENABLED"] = "false"

        settings2 = Settings()
        assert settings2.v2_flags.engine_enabled is False
        assert settings2.v2_flags.turn_analyzer_enabled is False
    finally:
        for key in list(os.environ.keys()):
            if key.startswith("AIC_V2_"):
                del os.environ[key]


def test_invalid_depth_names_fail():
    """Invalid depth names raise clear errors."""
    depth = InterviewDepthConfig()
    with pytest.raises(ValueError, match="Invalid depth"):
        depth.get_depth_config("invalid")


def test_invalid_model_roles_fail():
    """Invalid model role values raise clear errors."""
    with pytest.raises(ValueError, match="Invalid model role"):
        ModelRoleConfig(blueprint="invalid_role")


def test_invalid_provider_names_fail():
    """Invalid provider names raise clear errors."""
    with pytest.raises(ValueError, match="stt_provider.*none"):
        SpeechProviderConfig(stt_provider="none", stt_model="some-model")

    with pytest.raises(ValueError, match="tts_provider.*none"):
        SpeechProviderConfig(tts_provider="none", tts_voice="some-voice")


def test_locked_depth_durations_represented_correctly():
    """Locked V2 depth durations are represented correctly."""
    depth = InterviewDepthConfig()

    # Short: 20 target / 25 hard max
    short_target, short_max = depth.get_depth_config("short")
    assert short_target == 20
    assert short_max == 25

    # Medium: 30 target / 40 hard max
    medium_target, medium_max = depth.get_depth_config("medium")
    assert medium_target == 30
    assert medium_max == 40

    # Complete: 60 target / 65 hard max
    complete_target, complete_max = depth.get_depth_config("complete")
    assert complete_target == 60
    assert complete_max == 65

    # Expert is alias for complete
    expert_target, expert_max = depth.get_depth_config("expert")
    assert expert_target == 60
    assert expert_max == 65


def test_model_roles_resolve_through_configuration():
    """Logical model roles resolve through configuration, not hard-coded."""
    settings = Settings()

    # Test that roles map to valid call types
    roles = settings.v2_model_roles
    assert roles.blueprint in {"interviewer", "classifier", "evaluator", "embedding"}
    assert roles.turn_analysis in {"interviewer", "classifier", "evaluator", "embedding"}
    assert roles.planner_advisor in {"interviewer", "classifier", "evaluator", "embedding"}
    assert roles.question_generation in {"interviewer", "classifier", "evaluator", "embedding"}
    assert roles.critic in {"interviewer", "classifier", "evaluator", "embedding"}
    assert roles.evaluation in {"interviewer", "classifier", "evaluator", "embedding"}
    assert roles.embedding in {"interviewer", "classifier", "evaluator", "embedding"}

    # Test resolved_model_for_role works
    model = settings.resolved_model_for_role("interviewer")
    assert isinstance(model, str)
    assert len(model) > 0

    model = settings.resolved_model_for_role("classifier")
    assert isinstance(model, str)

    model = settings.resolved_model_for_role("evaluator")
    assert isinstance(model, str)

    model = settings.resolved_model_for_role("embedding")
    assert isinstance(model, str)


def test_mock_provider_still_usable():
    """MockProvider remains usable with new configuration."""
    from app.ai.mock import MockProvider

    provider = MockProvider(responses=["test response"])
    assert provider.model == "mock"


def test_ollama_local_configuration_remains_valid():
    """Ollama/local configuration remains valid."""
    # Test that 'local' profile exists and works
    from app.config import MODEL_PROFILES

    assert "local" in MODEL_PROFILES
    assert MODEL_PROFILES["local"].provider_type == "ollama"
    assert "fast" in MODEL_PROFILES
    assert "quality" in MODEL_PROFILES


def test_existing_v1_configuration_remains_valid():
    """Existing V1 configuration remains valid."""
    settings = Settings()

    # Original settings should still work
    assert hasattr(settings, "openai_api_key")
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.model_profile in MODEL_PROFILES
    assert settings.llm_timeout_s > 0
    assert settings.cors_origin_list == ["http://localhost:5183"]
    assert settings.dev_user_id == "dev-user-0000000000000000000000000"


def test_cost_cap_configuration_compatible():
    """Cost-cap configuration remains compatible with existing behavior."""
    settings = Settings()

    # Original session_cost_cap_usd should still be accessible
    assert hasattr(settings, "session_cost_cap_usd")
    assert settings.session_cost_cap_usd == 0.50

    # V2 cost config should also work
    assert settings.v2_cost.session_cost_cap_usd == 0.50
    assert settings.v2_cost.cost_cap_grace_turns == 2
    assert settings.v2_cost.enable_cost_tracking is True


def test_v2_speech_config_defaults():
    """V2 speech config defaults to 'none' providers."""
    settings = Settings()

    speech = settings.v2_speech
    assert speech.stt_provider == "none"
    assert speech.tts_provider == "none"
    assert speech.stt_model is None
    assert speech.tts_voice is None
    assert speech.stt_language == "en"


def test_v2_depth_config_validation():
    """V2 depth config validates hard max > target."""
    # Valid config
    depth = InterviewDepthConfig(
        short_target_minutes=20,
        short_hard_max_minutes=25,
        medium_target_minutes=30,
        medium_hard_max_minutes=40,
        complete_target_minutes=60,
        complete_hard_max_minutes=65,
    )
    assert depth.short_target_minutes == 20

    # Invalid: hard max <= target
    with pytest.raises(ValueError, match="short_hard_max_minutes must be > short_target_minutes"):
        InterviewDepthConfig(
            short_target_minutes=25,
            short_hard_max_minutes=20,  # Invalid: less than target
        )


def test_v2_model_role_validation():
    """V2 model role config validates against valid roles."""
    # Valid
    roles = ModelRoleConfig(
        blueprint="interviewer",
        turn_analysis="classifier",
        planner_advisor="classifier",
        question_generation="interviewer",
        critic="classifier",
        evaluation="evaluator",
        embedding="embedding",
    )
    assert roles.blueprint == "interviewer"

    # Invalid role
    with pytest.raises(ValueError, match="Invalid model role"):
        ModelRoleConfig(blueprint="invalid")


def test_voice_requires_streaming_validation():
    """Voice enabled requires streaming enabled."""
    # This should fail
    with pytest.raises(ValueError, match="voice_enabled requires streaming_enabled"):
        V2FeatureFlags(voice_enabled=True, streaming_enabled=False)

    # This should pass
    flags = V2FeatureFlags(voice_enabled=True, streaming_enabled=True)
    assert flags.voice_enabled is True
    assert flags.streaming_enabled is True


def test_settings_validation_voice_requires_streaming():
    """Settings validator enforces voice requires streaming."""
    os.environ["AIC_V2_VOICE_ENABLED"] = "true"
    os.environ["AIC_V2_STREAMING_ENABLED"] = "false"

    try:
        with pytest.raises(
            ValueError, match="AIC_V2_VOICE_ENABLED requires AIC_V2_STREAMING_ENABLED"
        ):
            Settings()
    finally:
        for key in list(os.environ.keys()):
            if key.startswith("AIC_V2_"):
                del os.environ[key]


def test_v1_routing_unaffected_when_v2_disabled():
    """V1 routing remains unaffected when V2 is disabled."""
    # With all V2 flags disabled (default), the settings should work exactly as V1
    settings = Settings()

    # The profile resolution should work as before
    profile = settings.profile
    assert profile is not None

    # Model resolution should work as before
    model = settings.resolved_model_for("interviewer")
    assert model is not None

    model = settings.resolved_model_for("classifier")
    assert model is not None

    model = settings.resolved_model_for("evaluator")
    assert model is not None

    model = settings.resolved_model_for("embedding")
    assert model is not None


def test_v2_cost_config_defaults():
    """V2 cost config has sensible defaults."""
    cost = CostConfig()
    assert cost.session_cost_cap_usd == 0.50
    assert cost.cost_cap_grace_turns == 2
    assert cost.enable_cost_tracking is True


def test_v2_feature_flags_validation():
    """V2 feature flags can be instantiated with various combinations."""
    # All disabled
    flags = V2FeatureFlags()
    assert all(
        [
            flags.engine_enabled is False,
            flags.turn_analyzer_enabled is False,
            flags.planner_enabled is False,
            flags.difficulty_enabled is False,
            flags.termination_enabled is False,
            flags.streaming_enabled is False,
            flags.voice_enabled is False,
        ]
    )

    # Some enabled
    flags = V2FeatureFlags(
        engine_enabled=True,
        planner_enabled=True,
        streaming_enabled=True,
    )
    assert flags.engine_enabled is True
    assert flags.planner_enabled is True
    assert flags.streaming_enabled is True
    assert flags.voice_enabled is False  # Still false


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
