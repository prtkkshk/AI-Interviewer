"""Verification tests for the Gemini → OpenAI migration (Part 4).

All tests run against MockProvider or mocked AsyncOpenAI — zero real API calls.
"""

from __future__ import annotations

import json
import random
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai import APIStatusError
from pydantic import BaseModel

from app.ai.openai_provider import OpenAIProvider
from app.ai.pricing_table import calculate_cost_usd, get_model_pricing
from app.ai.provider import Message
from app.config import MODEL_PROFILES, Settings, get_settings
from app.errors import LLMUnavailable

# ---------------------------------------------------------------------------
# Item 2: Config resolution sanity
# ---------------------------------------------------------------------------


def test_settings_openai_fast_no_key():
    """Settings() with openai-fast must not raise, even with no API key."""
    s = Settings(model_profile="openai-fast", openai_api_key=None)
    assert s.profile.provider_type == "openai"
    assert s.profile.supports_dynamic_interviewer is True
    assert s.profile.interviewer_model == "gpt-5-nano"
    assert s.profile.embedding_model == "text-embedding-3-small"


def test_openai_provider_no_key_raises_on_client_access():
    """OpenAIProvider() with no key must not raise at construction time,
    only when .client is actually accessed."""
    with patch.dict(
        "os.environ",
        {
            "AIC_MODEL_PROFILE": "openai-fast",
            "OPENAI_API_KEY": "",
            "AIC_OPENAI_API_KEY": "",
        },
        clear=False,
    ):
        get_settings.cache_clear()
        try:
            provider = OpenAIProvider(api_key=None, model="gpt-5-nano")
            # Construction must succeed — key is falsy (empty string or None)
            assert not provider.api_key
            # Accessing .client must raise with actionable message
            with pytest.raises(LLMUnavailable, match="OPENAI_API_KEY"):
                _ = provider.client
        finally:
            get_settings.cache_clear()


def test_settings_fast_ollama_profile():
    """Regression: Settings() with fast (ollama) profile works."""
    s = Settings(model_profile="fast")
    assert s.profile.provider_type == "ollama"
    assert s.profile.supports_dynamic_interviewer is False


def test_settings_mock_profile():
    """Regression: Settings() with mock profile works."""
    s = Settings(model_profile="mock")
    assert s.profile.provider_type == "mock"
    assert s.profile.supports_dynamic_interviewer is False


def test_invalid_profile_name_raises_valueerror():
    """An invalid profile name must raise ValueError naming the bad value."""
    s = Settings(model_profile="completely-invalid-profile-name-xyz")
    with pytest.raises(ValueError, match="completely-invalid-profile-name-xyz"):
        _ = s.profile


# ---------------------------------------------------------------------------
# Item 3: Pricing table completeness
# ---------------------------------------------------------------------------


def test_all_profile_models_have_pricing():
    """Every model referenced in every ModelProfile must have a pricing entry."""
    for profile_name, profile in MODEL_PROFILES.items():
        for call_type in ("interviewer", "classifier", "evaluator", "embedding"):
            model_name = profile.model_for(call_type)
            pricing = get_model_pricing(model_name)
            assert pricing is not None, (
                f"Profile {profile_name!r} {call_type} model {model_name!r} has no pricing entry"
            )


def test_gpt5_nano_cost_arithmetic():
    """Basic arithmetic check for gpt-5-nano cost calculation."""
    # gpt-5-nano: $0.05/1M input, $0.40/1M output
    cost = calculate_cost_usd("gpt-5-nano", prompt_tokens=1000, completion_tokens=500)
    expected = (1000 * 0.05 / 1_000_000) + (500 * 0.40 / 1_000_000)
    assert cost == pytest.approx(expected)
    assert cost > 0  # Must be non-zero


def test_embedding_cost_arithmetic():
    """Basic arithmetic check for text-embedding-3-small cost calculation."""
    cost = calculate_cost_usd("text-embedding-3-small", prompt_tokens=2000, completion_tokens=0)
    expected = 2000 * 0.02 / 1_000_000
    assert cost == pytest.approx(expected)
    assert cost > 0  # Must be non-zero


# ---------------------------------------------------------------------------
# Item 4: OpenAIProvider contract coverage — missing cases
# ---------------------------------------------------------------------------


def _make_mock_response(text="Hello", prompt_tokens=10, completion_tokens=5):
    res = MagicMock()
    res.choices = [MagicMock()]
    res.choices[0].message.content = text
    res.usage = MagicMock()
    res.usage.prompt_tokens = prompt_tokens
    res.usage.completion_tokens = completion_tokens
    return res


def _make_rate_limit_error():
    resp = MagicMock()
    resp.status_code = 429
    resp.headers = {"retry-after": "1"}
    return APIStatusError(
        message="Rate limit exceeded",
        response=resp,
        body={"error": {"message": "Rate limit exceeded"}},
    )


def _make_api_error(status_code, message):
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = {}
    return APIStatusError(
        message=message,
        response=resp,
        body={"error": {"message": message}},
    )


@pytest.fixture
def mock_client():
    client = MagicMock()
    client.chat = MagicMock()
    client.chat.completions = MagicMock()
    client.embeddings = MagicMock()
    client.models = MagicMock()
    return client


async def test_rate_limit_exhausted_raises(mock_client):
    """Rate limit hitting all 5 retries must raise LLMUnavailable."""
    mock_client.chat.completions.create = AsyncMock(side_effect=_make_rate_limit_error())
    provider = OpenAIProvider(api_key="test", model="gpt-5-nano", client=mock_client)

    with pytest.raises(LLMUnavailable):
        await provider.chat([Message(role="user", content="Hi")], temperature=0.7)
    assert mock_client.chat.completions.create.call_count == 5


async def test_timeout_raises_with_timeout_value(mock_client):
    """Timeout must raise LLMUnavailable mentioning the timeout seconds."""
    mock_client.chat.completions.create = AsyncMock(side_effect=TimeoutError("timed out"))
    provider = OpenAIProvider(api_key="test", model="gpt-5-nano", client=mock_client)

    with pytest.raises(LLMUnavailable, match="timed out after"):
        await provider.chat([Message(role="user", content="Hi")], temperature=0.7, timeout_s=10.0)


async def test_stream_failure_raises_llm_unavailable(mock_client):
    """Stream error must raise LLMUnavailable."""
    mock_client.chat.completions.create = AsyncMock(side_effect=RuntimeError("connection lost"))
    provider = OpenAIProvider(api_key="test", model="gpt-5-nano", client=mock_client)

    with pytest.raises(LLMUnavailable, match="stream failed"):
        async for _ in provider.stream([Message(role="user", content="Hi")], temperature=0.7):
            pass


async def test_health_api_unreachable(mock_client):
    """health() when API raises must return ok=False, never raise."""
    mock_client.models.list = AsyncMock(side_effect=RuntimeError("connection refused"))
    provider = OpenAIProvider(api_key="test", model="gpt-5-nano", client=mock_client)

    status = await provider.health()
    assert status["ok"] is False
    assert status["reachable"] is False
    assert "error" in status


async def test_response_model_always_resolved_name(mock_client):
    """LLMResponse.model must always be the requested model name, never an echo."""
    mock_client.chat.completions.create = AsyncMock(return_value=_make_mock_response("ok"))
    provider = OpenAIProvider(api_key="test", model="gpt-5-nano", client=mock_client)

    # Plain chat
    resp = await provider.chat([Message(role="user", content="test")], temperature=0.7)
    assert resp.model == "gpt-5-nano"

    # JSON schema path
    class SimpleOutput(BaseModel):
        value: str

    mock_client.chat.completions.create = AsyncMock(
        return_value=_make_mock_response('{"value": "x"}')
    )
    resp = await provider.chat(
        [Message(role="user", content="test")],
        temperature=0.0,
        json_schema=SimpleOutput,
    )
    assert resp.model == "gpt-5-nano"


# ---------------------------------------------------------------------------
# Item 5: Dynamic-interviewer gate
# ---------------------------------------------------------------------------


def _make_mock_embeddings(texts, **kwargs):
    return [[random.random() for _ in range(32)] for _ in texts]


def _dynamic_interviewer_router(messages):
    """Router that handles the dynamic interviewer path."""
    content = messages[0].content
    content_lower = content.lower()
    if "critic and quality validator" in content_lower:
        return json.dumps(
            {
                "on_topic": True,
                "repeats_prior_question": False,
                "leaks_hidden_scenario_info": False,
                "appropriate_difficulty": True,
                "demeaning_or_unfair": False,
                "objection": "",
                "verdict": "pass",
            }
        )
    if "you are an expert ai interview coach" in content_lower:
        return json.dumps(
            {
                "question_text": "What metrics would you track?",
                "move": "probe_assumption",
                "targets_dimension": "Technical Depth",
                "rationale": "Probes technical depth.",
            }
        )
    if "classify the candidate's last answer" in content_lower:
        return json.dumps(
            {
                "targeted_dimensions": [
                    {
                        "dimension_id": "Technical Depth",
                        "assessed_quality": "strong",
                        "evidence_snippet": "system design approach",
                        "confidence": 1.0,
                        "reasoning": "Strong technical depth.",
                    }
                ],
                "turn_quality": "strong",
                "summary_of_answer": "Discussed technical approach.",
            }
        )
    if "dense 2-4 sentence" in content_lower or "classifier_summarize" in content_lower:
        return json.dumps({"summary": "Candidate discussed metrics and technical approach."})
    return "Please elaborate."


@pytest.fixture(autouse=True)
def _clear_settings():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


async def _build_test_db_for_gate():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.db import Base
    from app.models.user import User
    from app.services.corpus_service import sync_corpus_to_db
    from app.services.question_service import load_seed_bank
    from app.services.scenario_service import load_scenarios

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    db.add(User(id="verify-user", email="verify@test.com", display_name="Verify"))
    load_seed_bank(db)
    load_scenarios(db)
    try:
        sync_corpus_to_db(db)
    except Exception:
        pass
    db.commit()
    return db


@patch("app.ai.dynamic_interviewer.generate_next_turn_with_critic", new_callable=AsyncMock)
@patch("app.services.retrieval_service.RetrievalService.query", new_callable=AsyncMock)
async def test_dynamic_interviewer_gate_openai_fast(mock_retrieval, mock_dynamic, monkeypatch):
    """STANDARD mode + openai-fast must take the dynamic/retrieval-grounded path."""
    mock_retrieval.return_value = ["chunk1"]
    mock_dynamic.return_value = MagicMock(question_text="Dynamic question?", turn_type="main")

    from app.ai.mock import MockProvider
    from app.models.enums import Mode, Role
    from app.services.session_service import create_session, submit_answer

    monkeypatch.setenv("AIC_MODEL_PROFILE", "openai-fast")
    get_settings.cache_clear()

    db = await _build_test_db_for_gate()
    provider = MockProvider(router=_dynamic_interviewer_router)
    provider.embed = AsyncMock(side_effect=_make_mock_embeddings)

    session = await create_session(
        db=db,
        provider=provider,
        user_id="verify-user",
        role=Role.PM,
        mode=Mode.STANDARD,
        target_turns=6,
    )

    # Substantial answer (>45 words) to avoid thin-answer follow-up
    answer = (
        "I would define primary success metrics around daily active user engagement "
        "and 30-day retention rates, then measure conversion at each onboarding "
        "funnel stage from signup through first value realization, while also "
        "tracking precision and recall for the recommendation engine and customer "
        "satisfaction scores to ensure long-term product-market fit."
    )
    assert len(answer.split()) > 45  # must exceed is_thin threshold
    _ = await submit_answer(
        db=db,
        provider=provider,
        session_id=session.id,
        user_id="verify-user",
        answer_text=answer,
    )

    # The dynamic path MUST have been taken
    mock_retrieval.assert_called()
    mock_dynamic.assert_called()


@patch("app.ai.dynamic_interviewer.generate_next_turn_with_critic", new_callable=AsyncMock)
async def test_dynamic_interviewer_gate_mock_profile(mock_dynamic, monkeypatch):
    """STANDARD mode + mock profile must NOT take the dynamic path."""
    from app.ai.mock import MockProvider
    from app.models.enums import Mode, Role
    from app.services.session_service import create_session, submit_answer

    monkeypatch.setenv("AIC_MODEL_PROFILE", "mock")
    get_settings.cache_clear()

    db = await _build_test_db_for_gate()
    provider = MockProvider(router=_dynamic_interviewer_router)
    provider.embed = AsyncMock(side_effect=_make_mock_embeddings)

    session = await create_session(
        db=db,
        provider=provider,
        user_id="verify-user",
        role=Role.PM,
        mode=Mode.STANDARD,
        target_turns=6,
    )

    answer = (
        "I would define primary success metrics around daily active user engagement "
        "and 30-day retention rates, then measure conversion at each onboarding "
        "funnel stage from signup through first value realization, while also "
        "tracking precision and recall for the recommendation engine and customer "
        "satisfaction scores to ensure long-term product-market fit."
    )
    assert len(answer.split()) > 45  # must exceed is_thin threshold
    _ = await submit_answer(
        db=db,
        provider=provider,
        session_id=session.id,
        user_id="verify-user",
        answer_text=answer,
    )

    # The dynamic path must NOT have been taken
    mock_dynamic.assert_not_called()


# ---------------------------------------------------------------------------
# Item 6: Cost-cap regression (re-confirm Phase 19 tests)
# ---------------------------------------------------------------------------


async def test_phase19_cost_cap_still_works(monkeypatch):
    """Re-confirm cost-cap graceful early-close under openai-fast profile."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.ai.mock import MockProvider
    from app.db import Base
    from app.models.enums import Mode, Role
    from app.models.evaluation import GuardrailFlag
    from app.models.user import User
    from app.services.question_service import load_seed_bank
    from app.services.scenario_service import load_scenarios
    from app.services.session_service import create_session, submit_answer

    monkeypatch.setenv("AIC_MODEL_PROFILE", "openai-fast")
    get_settings.cache_clear()

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    db.add(User(id="cost-user", email="cost@test.com", display_name="Cost"))
    load_seed_bank(db)
    load_scenarios(db)
    db.commit()

    def router(messages):
        content = messages[0].content
        if "classifier_coverage" in content or "competency dimensions" in content:
            return json.dumps(
                {
                    "targeted_dimensions": [
                        {
                            "dimension_id": "Tradeoff Awareness",
                            "assessed_quality": "strong",
                            "evidence_snippet": "balancing latency",
                            "confidence": 1.0,
                            "reasoning": "Tradeoffs.",
                        }
                    ],
                    "turn_quality": "strong",
                    "summary_of_answer": "Discussed tradeoffs.",
                }
            )
        if "interviewer_critic" in content or "critic" in content:
            return json.dumps(
                {
                    "on_topic": True,
                    "not_repetitive": True,
                    "fresher_calibrated": True,
                    "fair": True,
                    "leaks_hidden_scenario_info": False,
                    "suggested_fix": None,
                }
            )
        if "interviewer_dynamic" in content:
            return json.dumps(
                {
                    "question_text": "How would you monitor this?",
                    "move": "probe_assumption",
                    "targets_dimension": "Technical Depth",
                }
            )
        return "Tell me about your approach."

    provider = MockProvider(router=router)
    provider.embed = AsyncMock(side_effect=_make_mock_embeddings)
    settings = get_settings()
    original_cap = settings.session_cost_cap_usd
    settings.session_cost_cap_usd = 0.05

    try:
        session = await create_session(
            db=db,
            provider=provider,
            user_id="cost-user",
            role=Role.PM,
            mode=Mode.STANDARD,
            target_turns=8,
        )
        session.total_cost_usd = 0.06
        db.commit()

        res = await submit_answer(
            db=db,
            provider=provider,
            session_id=session.id,
            user_id="cost-user",
            answer_text="I would balance latency vs accuracy.",
        )
        assert res.finished is True
        flags = (
            db.query(GuardrailFlag).filter_by(session_id=session.id, type="cost_cap_reached").all()
        )
        assert len(flags) == 1
        assert flags[0].shown_to_user is True
    finally:
        settings.session_cost_cap_usd = original_cap
