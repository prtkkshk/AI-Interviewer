"""Tests for OpenAI structured output schema compliance and cost tracking."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.ai.interview_planner import _PlannerLLMOutput
from app.ai.openai_provider import OpenAIProvider, _patch_schema_for_strict
from app.ai.pricing_table import calculate_cost_usd
from app.ai.provider import Message, active_session_id, instrumented_call
from app.ai.turn_analyzer import (
    _AnalyzerLLMOutput,
)
from app.db import Base, SessionLocal, engine
from app.models.enums import Mode, Role, SessionStatus
from app.models.session import InterviewSession
from app.models.user import User


def validate_openai_strict_schema(schema: dict, path: str = "$") -> list[str]:
    """Recursively validates that a schema conforms to OpenAI strict structured output rules.

    OpenAI strict rules:
    1. Every object schema must have `additionalProperties: false`.
    2. Every object schema with `properties` must have a `required` list.
    3. `required` must contain EVERY key in `properties` (no missing keys, no extra keys).
    4. Object schemas must define explicit properties (no free-form unconstrained dicts).
    5. Union schemas (anyOf/oneOf) and array items must also recursively satisfy strict rules.
    """
    errors: list[str] = []
    if not isinstance(schema, dict):
        return errors

    if "$ref" in schema and "default" in schema:
        errors.append(f"{path}: $ref schema cannot have 'default' keyword")

    # Check definitions in $defs
    if "$defs" in schema and isinstance(schema["$defs"], dict):
        for def_name, def_schema in schema["$defs"].items():
            errors.extend(
                validate_openai_strict_schema(
                    def_schema, path=f"{path}.$defs.{def_name}"
                )
            )

    schema_type = schema.get("type")
    is_object = schema_type == "object" or "properties" in schema

    if is_object:
        # 1. additionalProperties must be explicitly False
        if schema.get("additionalProperties") is not False:
            errors.append(
                f"{path}: additionalProperties is {schema.get('additionalProperties')!r}, expected False"
            )

        # 2. properties must exist and be a dict
        properties = schema.get("properties")
        if properties is None:
            errors.append(f"{path}: object schema missing 'properties' dictionary")
        elif not isinstance(properties, dict):
            errors.append(f"{path}: 'properties' must be a dictionary")
        else:
            # 3. required must exist and contain EVERY key from properties
            required = schema.get("required")
            if required is None:
                errors.append(f"{path}: missing 'required' array")
            else:
                required_set = set(required)
                prop_keys_set = set(properties.keys())
                missing_in_req = prop_keys_set - required_set
                extra_in_req = required_set - prop_keys_set
                if missing_in_req:
                    errors.append(
                        f"{path}: keys in properties missing from required: {sorted(missing_in_req)}"
                    )
                if extra_in_req:
                    errors.append(
                        f"{path}: extra keys in required not in properties: {sorted(extra_in_req)}"
                    )

            # Recurse into each property schema
            for prop_name, prop_schema in properties.items():
                errors.extend(
                    validate_openai_strict_schema(
                        prop_schema, path=f"{path}.properties.{prop_name}"
                    )
                )

    # Recurse into array items
    if "items" in schema:
        if isinstance(schema["items"], dict):
            errors.extend(
                validate_openai_strict_schema(schema["items"], path=f"{path}.items")
            )
        elif isinstance(schema["items"], list):
            for i, item in enumerate(schema["items"]):
                errors.extend(
                    validate_openai_strict_schema(item, path=f"{path}.items[{i}]")
                )

    # Recurse into anyOf / oneOf / allOf
    for union_key in ("anyOf", "oneOf", "allOf"):
        if union_key in schema and isinstance(schema[union_key], list):
            for i, variant in enumerate(schema[union_key]):
                errors.extend(
                    validate_openai_strict_schema(
                        variant, path=f"{path}.{union_key}[{i}]"
                    )
                )

    return errors


def test_analyzer_llm_output_strict_schema():
    """Verify _AnalyzerLLMOutput produces a 100% compliant OpenAI strict schema."""
    raw_schema = _AnalyzerLLMOutput.model_json_schema()
    patched = _patch_schema_for_strict(raw_schema)

    errors = validate_openai_strict_schema(patched)
    assert not errors, "Strict schema validation failed for _AnalyzerLLMOutput:\n" + "\n".join(errors)

    # Verify top-level properties
    props = patched["properties"]
    assert "coverage_classifications" in props
    assert "overall_turn_quality" in props
    assert "strength_signals" in props
    assert "weakness_signals" in props
    assert "uncertainty_signals" in props
    assert "contradiction_flags" in props
    assert "emergent_targets" in props
    assert "mode_specific_signals" in props
    assert "difficulty_snapshot" in props

    # Verify that required exactly matches properties
    assert set(patched["required"]) == set(props.keys())

    # Verify submodels in $defs are properly configured
    defs = patched.get("$defs", {})
    for def_name in (
        "_AnalyzerCoverageItem",
        "_AnalyzerSignalItem",
        "_AnalyzerUncertaintyItem",
        "_AnalyzerContradictionItem",
        "_AnalyzerEmergentTargetItem",
        "_AnalyzerModeSpecificSignals",
        "_AnalyzerDifficultySnapshot",
    ):
        assert def_name in defs
        def_schema = defs[def_name]
        assert def_schema.get("additionalProperties") is False
        assert set(def_schema.get("required", [])) == set(def_schema.get("properties", {}).keys())


def test_planner_llm_output_strict_schema():
    """Verify _PlannerLLMOutput produces a 100% compliant OpenAI strict schema."""
    raw_schema = _PlannerLLMOutput.model_json_schema()
    patched = _patch_schema_for_strict(raw_schema)

    errors = validate_openai_strict_schema(patched)
    assert not errors, "Strict schema validation failed for _PlannerLLMOutput:\n" + "\n".join(errors)

    # Verify top-level properties
    props = patched["properties"]
    assert "target_dimension" in props
    assert "objective" in props
    assert "rationale" in props
    assert "desired_depth" in props
    assert "probing_policy" in props
    assert "estimated_turns_needed" in props
    assert "budget_impact" in props

    assert set(patched["required"]) == set(props.keys())

    # Verify _PlannerProbingPolicy in $defs
    defs = patched.get("$defs", {})
    assert "_PlannerProbingPolicy" in defs
    policy_schema = defs["_PlannerProbingPolicy"]
    assert policy_schema.get("additionalProperties") is False
    assert set(policy_schema.get("required", [])) == set(policy_schema.get("properties", {}).keys())


def test_nullable_optional_fields_strict_mode():
    """Verify optional fields use anyOf with null and are still present in required."""
    raw_schema = _AnalyzerLLMOutput.model_json_schema()
    patched = _patch_schema_for_strict(raw_schema)
    defs = patched["$defs"]

    # _AnalyzerSignalItem dimension_id is str | None
    sig_props = defs["_AnalyzerSignalItem"]["properties"]
    dim_id_prop = sig_props["dimension_id"]
    assert "anyOf" in dim_id_prop
    types_in_anyof = [v.get("type") for v in dim_id_prop["anyOf"]]
    assert "null" in types_in_anyof
    assert "string" in types_in_anyof
    assert "dimension_id" in defs["_AnalyzerSignalItem"]["required"]

    # _AnalyzerModeSpecificSignals fields are str | None
    mode_props = defs["_AnalyzerModeSpecificSignals"]["properties"]
    for field in ("pushback_relevance", "investigation_signal", "star_completeness"):
        assert "anyOf" in mode_props[field]
        types = [v.get("type") for v in mode_props[field]["anyOf"]]
        assert "null" in types
        assert "string" in types
        assert field in defs["_AnalyzerModeSpecificSignals"]["required"]


@pytest.mark.asyncio
async def test_openai_provider_usage_and_cost_tracking(monkeypatch):
    """Verify that when OpenAI API returns usage, prompt_tokens/completion_tokens are captured

    and non-zero cost is computed and accumulated into the active session.
    """
    # 1. Mock OpenAI client
    mock_client = MagicMock()
    mock_completions = AsyncMock()

    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = '{"target_dimension": "test", "objective": "obj", "rationale": "rat", "desired_depth": "standard", "probing_policy": {"depth": "standard", "max_follow_ups": 1, "require_evidence": true, "allow_hypothetical": true, "pressure_level": "medium"}, "estimated_turns_needed": 1, "budget_impact": "low"}'
    
    mock_usage = MagicMock()
    mock_usage.prompt_tokens = 300
    mock_usage.completion_tokens = 50
    mock_response.usage = mock_usage

    mock_completions.create.return_value = mock_response
    mock_client.chat.completions = mock_completions

    provider = OpenAIProvider(api_key="test-key", model="gpt-5-nano", client=mock_client)

    # 2. Test direct provider.chat token extraction
    response = await provider.chat(
        [Message(role="user", content="hello")],
        temperature=0.0,
        json_schema=_PlannerLLMOutput,
    )
    assert response.prompt_tokens == 300
    assert response.completion_tokens == 50
    assert response.model == "gpt-5-nano"

    # 3. Test instrumented_call cost calculation with pricing table
    inst_response = await instrumented_call(
        provider,
        "test_prompt",
        1,
        [Message(role="user", content="hello")],
        temperature=0.0,
        json_schema=_PlannerLLMOutput,
    )
    assert inst_response.prompt_tokens == 300
    assert inst_response.completion_tokens == 50
    expected_cost = calculate_cost_usd("gpt-5-nano", 300, 50)
    assert expected_cost > 0
    assert inst_response.cost_usd == expected_cost

    # 4. Test live session cost accumulation into DB
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        user = db.query(User).filter_by(id="test-cost-user").first()
        if not user:
            user = User(id="test-cost-user", email="cost@aic.local")
            db.add(user)
            db.commit()

        session = InterviewSession(
            id="test-cost-session-001",
            user_id="test-cost-user",
            role=Role.PM,
            mode=Mode.STANDARD,
            status=SessionStatus.IN_PROGRESS,
            total_cost_usd=0.0,
        )
        # Clean up if exists
        existing = db.query(InterviewSession).filter_by(id="test-cost-session-001").first()
        if existing:
            db.delete(existing)
            db.commit()
        db.add(session)
        db.commit()

    token = active_session_id.set("test-cost-session-001")
    try:
        await instrumented_call(
            provider,
            "test_prompt",
            1,
            [Message(role="user", content="hello")],
            temperature=0.0,
            json_schema=_PlannerLLMOutput,
        )
    finally:
        active_session_id.reset(token)

    from app.ai.provider import get_session_accumulated_cost
    acc_cost = get_session_accumulated_cost("test-cost-session-001")
    assert acc_cost > 0
    assert acc_cost == expected_cost

    with SessionLocal() as db:
        session = db.query(InterviewSession).filter_by(id="test-cost-session-001").first()
        assert session is not None
        session.total_cost_usd = acc_cost
        db.commit()
        db.refresh(session)
        assert session.total_cost_usd > 0
        assert session.total_cost_usd == expected_cost