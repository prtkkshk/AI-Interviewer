from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

from app.ai.mock import MockProvider
from app.ai.provider import Message, instrumented_call
from app.logging_config import RedactPIIFilter, configure_logging


def test_canary_string_in_resume_and_answers_never_reaches_logs(client: TestClient, caplog):
    """Canary test (design.md s11, .agents/rules/security-privacy.md s2).

    Asserts that seeded secret marker strings planted in resume text, JD text,
    and candidate answers never appear in captured application logs across REST endpoints.
    """
    configure_logging()

    canary_resume = "CANARY_SECRET_RESUME_987654321_PII"
    canary_jd = "CANARY_SECRET_JD_123456789_PII"
    canary_answer = "CANARY_SECRET_ANSWER_555555555_PII"

    with caplog.at_level(logging.DEBUG):
        # 1. Create profile with canary resume and JD
        resp = client.post(
            "/api/profiles",
            json={
                "resume_text": f"Experience with {canary_resume}",
                "jd_text": f"Requirements: {canary_jd}",
            },
        )
        assert resp.status_code == 200
        profile_id = resp.json()["id"]

        # Approve profile
        resp = client.post(f"/api/profiles/{profile_id}/approve")
        assert resp.status_code == 200

        # 2. Create session
        resp = client.post(
            "/api/sessions",
            json={"role": "pm", "mode": "standard", "target_turns": 5, "profile_id": profile_id},
        )
        assert resp.status_code == 201
        session_id = resp.json()["id"]

        # 3. Submit answer with canary answer text
        resp = client.post(
            f"/api/sessions/{session_id}/turns",
            json={"answer_text": f"My structured response containing {canary_answer}."},
        )
        assert resp.status_code == 200

    # Assert none of the canaries appeared in captured log text or record attributes
    log_text = caplog.text
    assert canary_resume not in log_text, "Resume canary leaked into log text!"
    assert canary_jd not in log_text, "JD canary leaked into log text!"
    assert canary_answer not in log_text, "Answer canary leaked into log text!"

    for record in caplog.records:
        for val in record.__dict__.values():
            if isinstance(val, str):
                assert canary_resume not in val
                assert canary_jd not in val
                assert canary_answer not in val


@pytest.mark.asyncio
async def test_canary_in_llm_call_never_logged_at_default_settings(caplog):
    """Canary test on direct LLM call path (app/ai/provider.py).

    Asserts that prompt and response bodies containing canaries are never logged
    at default settings (AIC_DEBUG_PROMPTS=0).
    """
    configure_logging()
    canary = "CANARY_SECRET_LLM_PROMPT_77777777_PII"
    provider = MockProvider(responses=["mock reply with no canary"])
    messages = [Message(role="user", content=f"Analyze candidate: {canary}")]

    with caplog.at_level(logging.DEBUG):
        await instrumented_call(provider, "test_prompt", 1, messages, temperature=0.0)

    log_text = caplog.text
    assert canary not in log_text, "LLM call canary leaked into log text!"

    for record in caplog.records:
        for val in record.__dict__.values():
            if isinstance(val, str):
                assert canary not in val


def test_canary_in_exception_path_is_redacted(caplog):
    """Canary test on exception logging path.

    Asserts that exceptions carrying raw input or untrusted data blocks are
    redacted before appearing in logs.
    """
    configure_logging()
    test_logger = logging.getLogger("aic.test_exception")
    test_logger.addFilter(RedactPIIFilter())

    canary = "CANARY_SECRET_EXCEPTION_88888888_PII"
    untrusted_canary = f'<untrusted_data source="answer">{canary}</untrusted_data>'

    with caplog.at_level(logging.DEBUG):
        try:
            raise ValueError(f"Failed to parse payload: {untrusted_canary}")
        except ValueError as exc:
            test_logger.exception("unhandled_exception: %s", exc)

    log_text = caplog.text
    assert canary not in log_text, "Exception canary leaked into log text!"


def test_canary_in_formatted_string_log_is_redacted(caplog):
    """Canary test on raw formatted string logs (second layer of defense).

    Asserts that if an ad-hoc log call formats raw resume/JD/answer text into
    a string, the regex pass redacts the sensitive text.
    """
    configure_logging()
    test_logger = logging.getLogger("aic.test_formatted")
    test_logger.addFilter(RedactPIIFilter())

    canary = "CANARY_SECRET_FSTRING_99999999_PII"

    with caplog.at_level(logging.DEBUG):
        test_logger.info("Processing user with raw_resume_text='%s'", canary)
        test_logger.info(
            'Embedded untrusted block: <untrusted_data source="resume">%s</untrusted_data>',
            canary,
        )

    log_text = caplog.text
    assert canary not in log_text, "Formatted string canary leaked into log text!"
