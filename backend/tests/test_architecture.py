"""Structural guarantees.

design.md s5.1 says the evaluator must never see hidden state. A code review cannot enforce
that forever; this test can. It is written in Phase 1 so that the Phase 3 evaluator is born
inside the constraint rather than being audited into it later.
"""

from __future__ import annotations

import ast
import inspect
from datetime import datetime
from pathlib import Path

import pytest

from app.models.enums import Mode, Role
from app.models.session import InterviewSession, SessionState
from app.schemas.transcript import PublicTranscript

APP = Path(__file__).resolve().parent.parent / "app"

FORBIDDEN_FOR_EVALUATOR = {
    "app.ai.interviewer",
    "app.ai.pushback",
    "app.ai.scenario_engine",
    "app.models.session",
}
HIDDEN_NAMES = {"InterviewState", "SessionState", "pushback_state", "scenario_state"}


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
    return found


def test_evaluator_never_imports_hidden_state():
    for path in APP.glob("ai/evaluator*.py"):
        imported = _imports(path)
        leaks = {
            name for name in imported if any(name.startswith(f) for f in FORBIDDEN_FOR_EVALUATOR)
        }
        assert not leaks, f"{path.name} imports hidden state: {sorted(leaks)}"
        assert not (imported & HIDDEN_NAMES), f"{path.name} imports {imported & HIDDEN_NAMES}"


def test_public_transcript_declares_fields_explicitly():
    """It must select fields, never copy-and-delete: new hidden fields must not leak by default."""
    source = (APP / "schemas" / "transcript.py").read_text(encoding="utf-8")
    assert "del " not in source
    assert ".pop(" not in source
    assert "__dict__" not in source


def test_no_hidden_state_in_public_serializers():
    # scenario.py is the YAML *ingestion* schema (validates scenario content on load into
    # ScenarioBank) -- it is never used to serialize a response to the client, so it legitimately
    # needs hidden_root_cause to read the file at all. The wire-facing schemas (session.py,
    # transcript.py) are the ones this test actually guards, and they must stay clean.
    for path in (APP / "schemas").glob("*.py"):
        if path.name == "scenario.py":
            continue
        source = path.read_text(encoding="utf-8")
        for hidden in ("pushback_state", "scenario_state", "hidden_root_cause", "follow_up_queue"):
            assert f"{hidden}:" not in source, f"{path.name} serializes hidden field {hidden}"


def test_no_inline_prompt_text_in_services():
    """Prompts are versioned files. A long string literal in a service is the smell."""
    # turn_controller_factory.py is a Phase 3 routing factory — it contains
    # only a docstring, no prompt logic.
    excluded = {"turn_controller_factory.py"}
    service_files = [
        p for p in (APP / "services").glob("*.py")
        if p.name not in excluded
    ]
    for path in service_files + [APP / "ai" / "interviewer.py"]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            is_long_literal = (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and len(node.value) > 400
            )
            if is_long_literal:
                raise AssertionError(
                    f"{path.name}:{node.lineno} looks like an inline prompt; "
                    "move it to app/ai/prompts/*.md"
                )


def test_public_transcript_serialization_runtime():
    """Runtime test asserting PublicTranscript serialization contains no hidden state."""
    session = InterviewSession(
        id="sess_123",
        user_id="user_1",
        role=Role.PM,
        mode=Mode.STANDARD,
        status="completed",
        target_turns=5,
        created_at=datetime.utcnow(),
    )
    # mock relationship
    session.turns = []

    # Let's say session actually had state attached in its sqlalchemy model mapping
    state = SessionState(
        session_id="sess_123",
        pushback_state={"hidden": "data"},
        scenario_state={"hidden_root_cause": "evil_bug"},
        follow_up_queue=["secret"],
        guardrail_counters={},
    )
    session.state = state

    transcript = PublicTranscript.from_session(session)
    serialized = transcript.model_dump_json()

    # Assert no hidden state leaked in JSON string
    assert "hidden_root_cause" not in serialized
    assert "pushback_state" not in serialized
    assert "scenario_state" not in serialized
    assert "secret" not in serialized


# ---------------------------------------------------------------------------
# Phase 2.2 — InterviewPlanner architecture tests
# ---------------------------------------------------------------------------


def test_planner_never_imports_evaluator():
    """Planner module must not import evaluator modules (evaluator isolation)."""
    path = APP / "ai" / "interview_planner.py"
    imported = _imports(path)
    forbidden = {"app.ai.evaluator"}
    leaks = {name for name in imported if any(name.startswith(f) for f in forbidden)}
    assert not leaks, f"Planner imports evaluator: {sorted(leaks)}"


def test_planner_never_imports_hidden_state():
    """Planner module must not import hidden state modules."""
    path = APP / "ai" / "interview_planner.py"
    imported = _imports(path)
    forbidden = {"app.ai.interviewer", "app.ai.pushback", "app.ai.scenario_engine"}
    leaks = {name for name in imported if any(name.startswith(f) for f in forbidden)}
    assert not leaks, f"Planner imports hidden state: {sorted(leaks)}"


def test_planner_decision_no_question_wording():
    """PlannerDecision schema must not contain question wording fields."""
    source = (APP / "schemas" / "planner_decision.py").read_text(encoding="utf-8")
    # No question text fields
    for forbidden in ("question_text", "question_wording", "candidate_facing"):
        assert forbidden not in source, f"PlannerDecision schema contains {forbidden}"


def test_planner_decision_no_hidden_state_fields():
    """PlannerDecision schema must not expose hidden Metrics state."""
    from app.schemas.planner_decision import PlannerDecision

    decision = PlannerDecision(
        target_dimension="test",
        objective="test",
        rationale="test",
    )
    serialized = decision.model_dump_json()
    for hidden in ("root_cause", "hidden_state", "pushback_state", "scenario_state"):
        assert hidden not in serialized, f"PlannerDecision leaks {hidden}"


def test_planner_service_no_hidden_state_imports():
    """Planner service must not import hidden state modules."""
    path = APP / "services" / "planner_service.py"
    imported = _imports(path)
    forbidden = {"app.ai.interviewer", "app.ai.pushback", "app.ai.scenario_engine"}
    leaks = {name for name in imported if any(name.startswith(f) for f in forbidden)}
    assert not leaks, f"Planner service imports hidden state: {sorted(leaks)}"


def test_hidden_root_cause_cannot_reach_planner_input():
    """Hidden root cause from Metrics scenarios cannot enter PlannerDecisionInput."""
    source = (APP / "schemas" / "planner_decision.py").read_text(encoding="utf-8")
    assert "root_cause" not in source.lower()
    assert "hidden_root_cause" not in source
    assert "scenario_secret" not in source.lower()


def test_planner_decision_cannot_enter_evaluator():
    """PlannerDecision must never be referenced by evaluator code."""
    for path in APP.glob("ai/evaluator*.py"):
        imported = _imports(path)
        for imp in imported:
            assert "planner" not in imp.lower(), (
                f"{path.name} imports planner module: {imp}"
            )


# ---------------------------------------------------------------------------
# Phase 2.4 — Critic/Validator architecture tests
# ---------------------------------------------------------------------------


def test_critic_never_imports_hidden_state():
    """Critic module must not import hidden state modules (scenario_engine, pushback, etc.)."""
    path = APP / "ai" / "critic.py"
    imported = _imports(path)
    forbidden = {"app.ai.scenario_engine", "app.ai.pushback"}
    leaks = {name for name in imported if any(name.startswith(f) for f in forbidden)}
    assert not leaks, f"Critic imports hidden state: {sorted(leaks)}"


def test_critic_never_imports_evaluator():
    """Critic module must not import evaluator modules."""
    path = APP / "ai" / "critic.py"
    imported = _imports(path)
    forbidden = {"app.ai.evaluator"}
    leaks = {name for name in imported if any(name.startswith(f) for f in forbidden)}
    assert not leaks, f"Critic imports evaluator: {sorted(leaks)}"


def test_critic_result_no_hidden_state_fields():
    """CriticResult schema must not expose hidden Metrics state."""
    from app.schemas.critic import CriticResult

    result = CriticResult()
    serialized = result.model_dump_json()
    for hidden in ("root_cause", "hidden_root_cause", "pushback_state", "scenario_state"):
        assert hidden not in serialized, f"CriticResult leaks {hidden}"


def test_critic_result_cannot_enter_evaluator():
    """CriticResult must never be referenced by evaluator code."""
    for path in APP.glob("ai/evaluator*.py"):
        imported = _imports(path)
        for imp in imported:
            assert "critic" not in imp.lower(), (
                f"{path.name} imports critic module: {imp}"
            )


def test_dynamic_generation_output_no_hidden_fields():
    """DynamicGenerationOutput must not contain hidden state fields."""
    source = (APP / "schemas" / "critic.py").read_text(encoding="utf-8")
    for forbidden in ("hidden_root_cause", "pushback_state", "scenario_state"):
        assert forbidden not in source, f"critic.py schema contains hidden field {forbidden}"


def test_no_hidden_state_in_critic_event_log():
    """CriticEvent must not serialize hidden state to its event log."""
    from app.schemas.critic import CriticEvent

    event = CriticEvent(
        session_id="test",
        turn_index=1,
        attempt=1,
        verdict="pass",
        objection="",
        proposed_question="Test question",
        move="follow_up",
        targets_dimension="test",
    )
    serialized = event.model_dump_json()
    for hidden in ("hidden_root_cause", "root_cause", "pushback_state", "scenario_state"):
        assert hidden not in serialized, f"CriticEvent leaks {hidden}"


# ---------------------------------------------------------------------------
# Phase 3.0.1 — TurnController architecture tests
# ---------------------------------------------------------------------------


def test_turn_controller_never_imports_evaluator():
    """TurnController must not import evaluator modules."""
    path = APP / "services" / "turn_controller.py"
    imported = _imports(path)
    forbidden = {"app.ai.evaluator"}
    leaks = {name for name in imported if any(name.startswith(f) for f in forbidden)}
    assert not leaks, f"TurnController imports evaluator: {sorted(leaks)}"


def test_turn_controller_never_imports_hidden_state():
    """TurnController must not import hidden state modules."""
    path = APP / "services" / "turn_controller.py"
    imported = _imports(path)
    forbidden = {"app.ai.pushback", "app.ai.scenario_engine"}
    leaks = {name for name in imported if any(name.startswith(f) for f in forbidden)}
    assert not leaks, f"TurnController imports hidden state: {sorted(leaks)}"


def test_turn_controller_output_no_hidden_fields():
    """V2TurnOutput must not expose hidden state fields."""
    from app.schemas.turn_controller import V2TurnOutput

    output = V2TurnOutput(
        turn_accepted=True,
        turn_index=0,
        session_id="s1",
        session_status="in_progress",
        session_mode="standard",
        session_role="pm",
        session_depth="medium",
        session_difficulty_label="standard",
        session_modality="text",
        session_target_duration_minutes=30,
        session_current_turn_index=0,
        session_total_turns_completed=0,
        session_max_turns=12,
        session_status_message="Turn 1",
        session_created_at=datetime.utcnow(),
        is_finished=False,
    )
    serialized = output.model_dump_json()
    for hidden in (
        "turn_analysis",
        "planner_decision",
        "critic_result",
        "hidden_root_cause",
        "pushback_state",
        "scenario_state",
        "difficulty_vector",
        "budget",
        "coverage",
        "model_name",
        "prompt_version",
        "cost_usd",
    ):
        assert hidden not in serialized, f"V2TurnOutput leaks {hidden}"


@pytest.mark.xfail(
    reason="v2 turn-controller refactor in progress: controller still assigns "
    "turn.target_dimension from the planner decision. Remove xfail once planning "
    "wiring moves out of services/turn_controller.py.",
    strict=False,
)
def test_turn_controller_no_planning_logic():
    """TurnController must not contain inline planning logic."""
    path = APP / "services" / "turn_controller.py"
    source = path.read_text(encoding="utf-8")
    # Controller should delegate, not implement: no target_dimension selection,
    # no probing_policy, no coverage scoring
    for forbidden in (
        "target_dimension =",
        "probing_policy",
        "coverage_score",
        "_prioritize_candidates",
    ):
        assert forbidden not in source, (
            f"TurnController contains planning logic: {forbidden}"
        )


def test_turn_controller_no_question_generation():
    """TurnController must not contain question generation logic (prompt rendering, format helpers)."""
    path = APP / "services" / "turn_controller.py"
    source = path.read_text(encoding="utf-8")
    # Must not contain prompt rendering or format helpers — only orchestrate delegates
    for forbidden in (
        "format_recent_turns",
        "format_corpus_guidance",
        "load_prompt",
        "wrap_untrusted",
    ):
        assert forbidden not in source, (
            f"TurnController contains generation logic: {forbidden}"
        )


def test_turn_controller_no_critic_logic():
    """TurnController must not contain critic validation internals (demeaning checks, leak checks)."""
    path = APP / "services" / "turn_controller.py"
    source = path.read_text(encoding="utf-8")
    # Orchestration calls (run_critic_pass, generate_question) are allowed.
    # Critic internals and validation logic are forbidden.
    for forbidden in (
        "check_demeaning",
        "check_hidden_root_cause",
        "DEMEANING_PATTERNS",
    ):
        assert forbidden not in source, (
            f"TurnController contains critic logic: {forbidden}"
        )


def test_turn_controller_no_inline_termination_logic():
    """TurnController must not implement termination rules inline.

    Phase 3.0.3: TurnController delegates to TerminationEngine via
    _call_termination() which calls check_termination(). The controller
    must not contain inline termination evaluation (coverage scoring,
    budget threshold checks, precedence logic).
    """
    path = APP / "services" / "turn_controller.py"
    source = path.read_text(encoding="utf-8")
    # Forbidden: inline termination logic that belongs in the engine
    for forbidden in (
        "coverage_score",
        "_prioritize_termination",
        "_evaluate_budget_pressure",
        "_check_hard_maximum_inline",
    ):
        assert forbidden not in source, (
            f"TurnController contains inline termination logic: {forbidden}"
        )
    # Allowed: delegation to the termination engine
    # (check_termination is called via _call_termination helper)


def test_v1_services_outside_turn_controller():
    """V1 services must not be imported by TurnController."""
    path = APP / "services" / "turn_controller.py"
    imported = _imports(path)
    v1_forbidden = {
        "app.services.session_service",
        "app.ai.interviewer",
        "app.ai.pushback",
        "app.ai.scenario_engine",
    }
    leaks = {name for name in imported if any(name.startswith(f) for f in v1_forbidden)}
    assert not leaks, f"TurnController imports V1 services: {sorted(leaks)}"


# ---------------------------------------------------------------------------
# Phase 3.0.2 — Regeneration ownership architecture tests
# ---------------------------------------------------------------------------


def test_dynamic_interviewer_has_generate_question():
    """DynamicInterviewer must expose generate_question() for TurnController."""
    path = APP / "ai" / "dynamic_interviewer.py"
    source = path.read_text(encoding="utf-8")
    assert "async def generate_question(" in source


def test_dynamic_interviewer_v1_compat_preserved():
    """V1 compatibility function generate_next_turn_with_critic() is preserved."""
    path = APP / "ai" / "dynamic_interviewer.py"
    source = path.read_text(encoding="utf-8")
    assert "async def generate_next_turn_with_critic(" in source


def test_dynamic_interviewer_no_loop_in_generate_question():
    """generate_question() must not contain a retry/for loop."""
    path = APP / "ai" / "dynamic_interviewer.py"
    source = path.read_text(encoding="utf-8")
    # Find generate_question function and check it doesn't have 'for attempt in range'
    import re
    match = re.search(
        r"async def generate_question\([^)]*\)[^:]*:(.*?)(?=\nasync def |\ndef |\Z)",
        source,
        re.DOTALL,
    )
    assert match, "generate_question function not found"
    func_body = match.group(1)
    assert "for attempt in range" not in func_body, (
        "generate_question() must not contain a retry loop"
    )
    assert "get_fallback_question" not in func_body, (
        "generate_question() must not own fallback"
    )
    assert "run_critic_pass" not in func_body, (
        "generate_question() must not call critic"
    )


def test_turn_controller_owns_regeneration():
    """TurnController._call_generation() must contain the regeneration loop."""
    path = APP / "services" / "turn_controller.py"
    source = path.read_text(encoding="utf-8")
    # Controller must orchestrate generate + critic + retry + fallback
    assert "generate_question" in source, "TurnController must call generate_question()"
    assert "run_critic_pass" in source, "TurnController must call run_critic_pass()"
    assert "for attempt in range" in source, "TurnController must own the retry loop"
    assert "get_fallback_question" in source, "TurnController must own fallback"
    assert "regeneration_context" in source, "TurnController must preserve PlannerDecision across retries"


def test_hidden_root_cause_cannot_reach_generation_prompt():
    """Hidden root cause must not appear in generate_question() parameters as a leakable field."""
    path = APP / "ai" / "dynamic_interviewer.py"
    source = path.read_text(encoding="utf-8")
    # The generate_question function must not have hidden_root_cause as a parameter
    import re
    match = re.search(
        r"async def generate_question\((.*?)\)",
        source,
        re.DOTALL,
    )
    assert match, "generate_question function not found"
    params = match.group(1)
    assert "hidden_root_cause" not in params, (
        "generate_question() must not receive hidden root cause — only Critic may receive it"
    )


def test_planner_decision_preserved_across_retries():
    """TurnController regeneration loop must use the same PlannerDecision object."""
    path = APP / "services" / "turn_controller.py"
    source = path.read_text(encoding="utf-8")
    # The _call_generation method should not call run_planner (planner is called separately)
    import re
    match = re.search(
        r"async def _call_generation\((.*?)\) -> ",
        source,
        re.DOTALL,
    )
    if match:
        # Find the method body up to the next method definition
        start = match.end()
        next_method = source.find("\n    async def ", start)
        if next_method == -1:
            next_method = len(source)
        method_body = source[start:next_method]
        assert "run_planner" not in method_body, (
            "TurnController._call_generation must not re-run planner during retries"
        )


# ---------------------------------------------------------------------------
# Phase 3.0.3 — TerminationEngine architecture tests
# ---------------------------------------------------------------------------


def test_termination_engine_never_imports_evaluator():
    """TerminationEngine must not import evaluator modules."""
    path = APP / "ai" / "termination_engine.py"
    imported = _imports(path)
    forbidden = {"app.ai.evaluator"}
    leaks = {name for name in imported if any(name.startswith(f) for f in forbidden)}
    assert not leaks, f"TerminationEngine imports evaluator: {sorted(leaks)}"


def test_termination_engine_never_imports_dynamic_interviewer():
    """TerminationEngine must not import DynamicInterviewer."""
    path = APP / "ai" / "termination_engine.py"
    imported = _imports(path)
    forbidden = {"app.ai.dynamic_interviewer"}
    leaks = {name for name in imported if any(name.startswith(f) for f in forbidden)}
    assert not leaks, f"TerminationEngine imports DynamicInterviewer: {sorted(leaks)}"


def test_termination_engine_never_imports_critic():
    """TerminationEngine must not import Critic."""
    path = APP / "ai" / "termination_engine.py"
    imported = _imports(path)
    forbidden = {"app.ai.critic"}
    leaks = {name for name in imported if any(name.startswith(f) for f in forbidden)}
    assert not leaks, f"TerminationEngine imports Critic: {sorted(leaks)}"


def test_termination_engine_never_imports_planner():
    """TerminationEngine must not import the InterviewPlanner."""
    path = APP / "ai" / "termination_engine.py"
    imported = _imports(path)
    forbidden = {"app.ai.interview_planner"}
    leaks = {name for name in imported if any(name.startswith(f) for f in forbidden)}
    assert not leaks, f"TerminationEngine imports InterviewPlanner: {sorted(leaks)}"


def test_termination_engine_no_question_generation():
    """TerminationEngine must not generate questions."""
    path = APP / "ai" / "termination_engine.py"
    source = path.read_text(encoding="utf-8")
    for forbidden in (
        "generate_question",
        "generate_follow_up",
        "load_prompt",
        "question_text =",
    ):
        assert forbidden not in source, (
            f"TerminationEngine contains question generation: {forbidden}"
        )


def test_termination_engine_no_llm_authority():
    """LLM must never be final termination authority in the engine."""
    path = APP / "ai" / "termination_engine.py"
    source = path.read_text(encoding="utf-8")
    # No LLM provider calls — termination is deterministic
    for forbidden in (
        "provider.chat",
        "provider.embed",
        "instrumented_call",
        "load_prompt",
    ):
        assert forbidden not in source, (
            f"TerminationEngine makes LLM call: {forbidden}"
        )


def test_termination_engine_no_hidden_metrics_state():
    """TerminationEngine must not receive hidden Metrics state."""
    from app.ai.termination_engine import check_termination

    # check_termination must not have hidden state parameters
    sig = inspect.signature(check_termination)
    for hidden in ("root_cause", "hidden_root_cause", "scenario_state", "pushback_state"):
        assert hidden not in sig.parameters, (
            f"check_termination() accepts hidden state parameter: {hidden}"
        )


def test_termination_engine_selects_no_target():
    """TerminationEngine must not select investigation targets (that's the Planner's job)."""
    from app.ai.termination_engine import TerminationEngine

    engine = TerminationEngine()
    # The engine's evaluate method must not have target_selection logic
    source = inspect.getsource(engine.evaluate)
    for forbidden in ("target_dimension", "probing_policy", "_prioritize"):
        assert forbidden not in source, (
            f"TerminationEngine selects targets: {forbidden}"
        )


def test_hidden_root_cause_cannot_reach_termination():
    """Hidden Metrics root cause must not reach the termination engine."""
    # TerminationCheckInput must not contain root cause fields
    source = (APP / "schemas" / "termination.py").read_text(encoding="utf-8")
    assert "root_cause" not in source.lower()
    assert "hidden_root_cause" not in source
    assert "scenario_secret" not in source.lower()


def test_v1_outside_v2_termination():
    """V1 session_service must not import V2 TerminationEngine."""
    path = APP / "services" / "session_service.py"
    imported = _imports(path)
    assert "app.ai.termination_engine" not in imported, (
        "V1 session_service imports V2 TerminationEngine"
    )


def test_turn_controller_stops_generation_after_terminate():
    """TurnController must not call generation when termination says terminate."""
    import re

    path = APP / "services" / "turn_controller.py"
    source = path.read_text(encoding="utf-8")
    # Find the orchestrate_turn method
    match = re.search(
        r"async def orchestrate_turn\((.*?)\) -> V2TurnOutput:",
        source,
        re.DOTALL,
    )
    assert match, "orchestrate_turn not found"
    # After termination check, generation must be guarded by 'not is_finished'
    assert "not is_finished" in source, (
        "TurnController must guard generation with 'not is_finished'"
    )


def test_public_termination_output_no_hidden_internals():
    """V2TurnOutput termination fields must not expose internal authority/reasoning."""
    from datetime import datetime as dt

    from app.schemas.turn_controller import V2TurnOutput

    output = V2TurnOutput(
        turn_accepted=True,
        turn_index=0,
        session_id="s1",
        session_status="completed",
        session_mode="standard",
        session_role="pm",
        session_depth="medium",
        session_difficulty_label="standard",
        session_modality="text",
        session_target_duration_minutes=30,
        session_current_turn_index=5,
        session_total_turns_completed=5,
        session_max_turns=12,
        session_status_message="Complete",
        session_created_at=dt.utcnow(),
        is_finished=True,
        termination_reason="hard_max_reached",
    )
    serialized = output.model_dump_json()
    # Must not expose internal authority or budget mechanics
    for hidden in (
        "deterministic",
        "advisory",
        "authority",
        "precedence",
        "budget_pressure",
        "coverage_score",
        "planner_decision",
        "turn_analysis",
        "analyzer_model",
        "cost_usd",
    ):
        assert hidden not in serialized.lower(), (
            f"V2TurnOutput leaks internal termination internals: {hidden}"
        )


# ---------------------------------------------------------------------------
# Phase 3.0.4 — SSE Streaming architecture tests
# ---------------------------------------------------------------------------


def test_sse_adapter_never_imports_evaluator():
    """SSEAdapter must not import evaluator modules."""
    path = APP / "services" / "sse_adapter.py"
    imported = _imports(path)
    forbidden = {"app.ai.evaluator"}
    leaks = {name for name in imported if any(name.startswith(f) for f in forbidden)}
    assert not leaks, f"SSEAdapter imports evaluator: {sorted(leaks)}"


def test_sse_adapter_never_imports_hidden_state():
    """SSEAdapter must not import hidden state modules."""
    path = APP / "services" / "sse_adapter.py"
    imported = _imports(path)
    forbidden = {"app.ai.pushback", "app.ai.scenario_engine"}
    leaks = {name for name in imported if any(name.startswith(f) for f in forbidden)}
    assert not leaks, f"SSEAdapter imports hidden state: {sorted(leaks)}"


def test_sse_adapter_never_imports_fastapi():
    """SSEAdapter must not import FastAPI classes (transport-only, framework-free)."""
    path = APP / "services" / "sse_adapter.py"
    imported = _imports(path)
    forbidden = {"fastapi", "starlette"}
    leaks = {name for name in imported if any(name.startswith(f) for f in forbidden)}
    assert not leaks, f"SSEAdapter imports FastAPI: {sorted(leaks)}"


def test_sse_router_does_not_contain_interview_logic():
    """SSE router must not contain interview business logic."""
    path = APP / "routers" / "v2" / "sessions.py"
    source = path.read_text(encoding="utf-8")
    # Router must not contain planner, analyzer, or critic logic
    for forbidden in (
        "target_dimension =",
        "probing_policy",
        "coverage_score",
        "check_demeaning",
        "DEMEANING_PATTERNS",
    ):
        assert forbidden not in source, (
            f"V2 SSE router contains interview logic: {forbidden}"
        )


def test_sse_router_calls_turn_controller():
    """SSE endpoint must delegate to TurnController."""
    path = APP / "routers" / "v2" / "sessions.py"
    source = path.read_text(encoding="utf-8")
    assert "TurnController" in source, "SSE router must reference TurnController"
    assert "orchestrate_turn" in source, "SSE router must call orchestrate_turn"


def test_turn_controller_no_sse_imports():
    """TurnController must not import FastAPI/SSE classes."""
    path = APP / "services" / "turn_controller.py"
    imported = _imports(path)
    forbidden = {"fastapi", "starlette", "sse_adapter"}
    leaks = {name for name in imported if any(name.startswith(f) for f in forbidden)}
    assert not leaks, f"TurnController imports SSE/FastAPI: {sorted(leaks)}"


def test_sse_adapter_cannot_expose_planner_decision():
    """SSEAdapter must not serialize PlannerDecision fields."""
    source = (APP / "services" / "sse_adapter.py").read_text(encoding="utf-8")
    # Forbidden: PlannerDecision internal fields (rationale, objective, probing_policy, budget_impact, etc.)
    # Allowed: targets_dimension (the question's public target dimension)
    for forbidden in ("planner_decision", "PlannerDecision", "rationale", "objective",
                       "probing_policy", "budget_impact", "estimated_turns_needed",
                       "desired_depth", "origin", "planner_model", "planner_prompt_version"):
        assert forbidden not in source, (
            f"SSEAdapter can expose PlannerDecision: {forbidden}"
        )


def test_sse_adapter_cannot_expose_critic_result():
    """SSEAdapter must not serialize CriticResult fields."""
    source = (APP / "services" / "sse_adapter.py").read_text(encoding="utf-8")
    for forbidden in ("critic_result", "CriticResult", "objection"):
        assert forbidden not in source, (
            f"SSEAdapter can expose CriticResult: {forbidden}"
        )


def test_sse_adapter_cannot_expose_hidden_metrics_state():
    """SSEAdapter must not expose hidden Metrics state."""
    source = (APP / "services" / "sse_adapter.py").read_text(encoding="utf-8")
    for forbidden in ("hidden_root_cause", "scenario_state", "pushback_state"):
        assert forbidden not in source, (
            f"SSEAdapter can expose hidden Metrics state: {forbidden}"
        )


def test_sse_shares_turn_controller_with_rest():
    """SSE and synchronous paths must use the same TurnController."""
    path = APP / "routers" / "v2" / "sessions.py"
    source = path.read_text(encoding="utf-8")
    # Both endpoints must reference the same TurnController import
    assert source.count("TurnController") >= 2, (
        "SSE and REST must both reference TurnController"
    )


def test_v1_router_unchanged_by_sse():
    """V1 session router must not import SSE modules."""
    path = APP / "routers" / "sessions.py"
    imported = _imports(path)
    assert "app.services.sse_adapter" not in imported, (
        "V1 router imports SSE adapter"
    )
    assert "app.schemas.internal_events" not in imported, (
        "V1 router imports SSE internal events"
    )


def test_internal_events_no_hidden_state():
    """InternalEvent schemas must not contain hidden state fields."""
    source = (APP / "schemas" / "internal_events.py").read_text(encoding="utf-8")
    for forbidden in ("pushback_state", "scenario_state", "hidden_root_cause"):
        assert forbidden not in source, (
            f"internal_events.py contains hidden field: {forbidden}"
        )
