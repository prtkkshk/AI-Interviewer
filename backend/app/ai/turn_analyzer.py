"""V2 TurnAnalyzer — extracts structured signals from a candidate's answer.

This module is responsible for understanding WHAT the candidate's answer contains.
It does NOT decide what question to ask next (that's the planner's job).
It does NOT generate question wording (that's the DynamicInterviewer's job).

Phase 2.1 — Foundation extraction. Produces TurnAnalysis from TurnAnalysisInput.

Design constraints:
- Single structured LLM call where possible (minimize round trips).
- Deterministic MockProvider compatibility.
- No dependency on FastAPI, frontend, or evaluator.
- Provider abstraction preserved (never hardcode model IDs).
- Injection scanning preserved before analysis.
- Guardrail behavior preserved.
- Evaluator isolation: TurnAnalysis never reaches PublicTranscript.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import UTC, datetime

from pydantic import BaseModel, ValidationError

from app.ai.prompts import load_prompt
from app.ai.provider import LLMProvider, Message, active_session_id, instrumented_call
from app.ai.sanitize import UNTRUSTED_DATA_RULE, wrap_untrusted
from app.config import get_settings
from app.schemas.turn_analysis import (
    ContradictionFlag,
    CoverageClassificationItem,
    EmergentTarget,
    QualityCategory,
    StrengthSignal,
    TurnAnalysis,
    TurnAnalysisInput,
    UncertaintySignal,
    WeaknessSignal,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LLM output schema — matches the prompt's requested JSON structure
# ---------------------------------------------------------------------------
# LLM output schema — matches the prompt's requested JSON structure
# ---------------------------------------------------------------------------


class _AnalyzerCoverageItem(BaseModel):
    dimension_id: str
    assessed_quality: str = "adequate"
    evidence_snippet: str = ""
    confidence: float = 1.0
    reasoning: str = ""


class _AnalyzerSignalItem(BaseModel):
    signal_type: str = "general"
    dimension_id: str | None = None
    evidence_snippet: str = ""
    confidence: float = 1.0


class _AnalyzerUncertaintyItem(BaseModel):
    dimension_id: str
    reason: str = ""
    confidence: float = 0.5


class _AnalyzerContradictionItem(BaseModel):
    claim: str = ""
    contradicted_by: str = ""
    dimension_id: str | None = None
    severity: str = "info"


class _AnalyzerEmergentTargetItem(BaseModel):
    dimension_id: str
    reason: str = ""
    suggested_priority: float = 5.0


class _AnalyzerModeSpecificSignals(BaseModel):
    pushback_relevance: str | None = None
    investigation_signal: str | None = None
    star_completeness: str | None = None


class _AnalyzerDifficultySnapshot(BaseModel):
    perceived_difficulty: float | None = None
    reasoning_depth: float | None = None


class _AnalyzerLLMOutput(BaseModel):
    """Structured output from the turn analyzer LLM call."""

    coverage_classifications: list[_AnalyzerCoverageItem] = []
    overall_turn_quality: str = "adequate"
    strength_signals: list[_AnalyzerSignalItem] = []
    weakness_signals: list[_AnalyzerSignalItem] = []
    uncertainty_signals: list[_AnalyzerUncertaintyItem] = []
    contradiction_flags: list[_AnalyzerContradictionItem] = []
    emergent_targets: list[_AnalyzerEmergentTargetItem] = []
    mode_specific_signals: _AnalyzerModeSpecificSignals = _AnalyzerModeSpecificSignals()
    difficulty_snapshot: _AnalyzerDifficultySnapshot = _AnalyzerDifficultySnapshot()


# ---------------------------------------------------------------------------
# Fallback / abstention result
# ---------------------------------------------------------------------------


def _empty_analysis(
    input_data: TurnAnalysisInput,
    *,
    latency_ms: int = 0,
    model: str = "",
    prompt_version: int = 1,
    reason: str = "analysis_failed",
) -> TurnAnalysis:
    """Produce a safe abstention TurnAnalysis when the LLM call fails."""
    return TurnAnalysis(
        session_id=input_data.session_id,
        turn_index=input_data.turn_index,
        coverage_classifications=[],
        overall_turn_quality=QualityCategory.INSUFFICIENT,
        strength_signals=[],
        weakness_signals=[],
        uncertainty_signals=[
            UncertaintySignal(
                dimension_id="all",
                reason=reason,
                confidence=0.0,
            )
        ],
        contradiction_flags=[],
        emergent_targets=[],
        mode_specific_signals={},
        difficulty_snapshot={},
        analyzer_model=model,
        analyzer_prompt_version=prompt_version,
        latency_ms=latency_ms,
        analyzed_at=datetime.now(UTC).isoformat(),
    )


# ---------------------------------------------------------------------------
# Format helpers
# ---------------------------------------------------------------------------


def _format_coverage_summary(coverage: dict[str, dict]) -> str:
    """Format current coverage state for the prompt."""
    if not coverage:
        return "No dimensions tracked."
    lines: list[str] = []
    for dim_id, cov in coverage.items():
        status = cov.get("status", "unprobed")
        turns = cov.get("turns", [])
        lines.append(f"- {dim_id}: {status} (turns: {turns})")
    return "\n".join(lines)


def _format_prior_turns(prior_turns: list[dict], max_turns: int = 3) -> str:
    """Format recent prior turns for context. Limited to avoid prompt bloat."""
    if not prior_turns:
        return "None yet (first substantive turn)."
    recent = prior_turns[-max_turns:]
    lines: list[str] = []
    for t in recent:
        q = t.get("question_text", "")
        a = t.get("answer_text", "")
        idx = t.get("index", "?")
        lines.append(f"Turn {idx} Question: {q}")
        lines.append(f"Turn {idx} Answer: {a}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Parse LLM output into typed TurnAnalysis
# ---------------------------------------------------------------------------


def _parse_llm_output(
    raw: _AnalyzerLLMOutput,
    input_data: TurnAnalysisInput,
    *,
    model: str = "",
    prompt_version: int = 1,
    latency_ms: int = 0,
) -> TurnAnalysis:
    """Convert raw LLM output into a typed TurnAnalysis."""

    coverage_items = []
    for c in raw.coverage_classifications:
        if isinstance(c, dict):
            dim_id = c.get("dimension_id", "")
            quality = c.get("assessed_quality", "unprobed")
            snippet = c.get("evidence_snippet", "")
            conf = float(c.get("confidence", 1.0))
            reasoning = c.get("reasoning", "")
        else:
            dim_id = getattr(c, "dimension_id", "")
            quality = getattr(c, "assessed_quality", "unprobed")
            snippet = getattr(c, "evidence_snippet", "")
            conf = float(getattr(c, "confidence", 1.0))
            reasoning = getattr(c, "reasoning", "")
        if dim_id:
            coverage_items.append(
                CoverageClassificationItem(
                    dimension_id=dim_id,
                    assessed_quality=quality,
                    evidence_snippet=snippet,
                    confidence=conf,
                    reasoning=reasoning,
                )
            )

    strength_signals = []
    for s in raw.strength_signals:
        if isinstance(s, dict):
            st = s.get("signal_type", "general")
            did = s.get("dimension_id")
            snip = s.get("evidence_snippet", "")
            conf = float(s.get("confidence", 1.0))
        else:
            st = getattr(s, "signal_type", "general")
            did = getattr(s, "dimension_id", None)
            snip = getattr(s, "evidence_snippet", "")
            conf = float(getattr(s, "confidence", 1.0))
        strength_signals.append(
            StrengthSignal(
                signal_type=st,
                dimension_id=did,
                evidence_snippet=snip,
                confidence=conf,
            )
        )

    weakness_signals = []
    for w in raw.weakness_signals:
        if isinstance(w, dict):
            st = w.get("signal_type", "general")
            did = w.get("dimension_id")
            snip = w.get("evidence_snippet", "")
            conf = float(w.get("confidence", 1.0))
        else:
            st = getattr(w, "signal_type", "general")
            did = getattr(w, "dimension_id", None)
            snip = getattr(w, "evidence_snippet", "")
            conf = float(getattr(w, "confidence", 1.0))
        weakness_signals.append(
            WeaknessSignal(
                signal_type=st,
                dimension_id=did,
                evidence_snippet=snip,
                confidence=conf,
            )
        )

    uncertainty_signals = []
    for u in raw.uncertainty_signals:
        if isinstance(u, dict):
            did = u.get("dimension_id", "")
            reas = u.get("reason", "")
            conf = float(u.get("confidence", 0.5))
        else:
            did = getattr(u, "dimension_id", "")
            reas = getattr(u, "reason", "")
            conf = float(getattr(u, "confidence", 0.5))
        if did:
            uncertainty_signals.append(
                UncertaintySignal(
                    dimension_id=did,
                    reason=reas,
                    confidence=conf,
                )
            )

    contradiction_flags = []
    for c in raw.contradiction_flags:
        if isinstance(c, dict):
            claim = c.get("claim", "")
            cb = c.get("contradicted_by", "")
            did = c.get("dimension_id")
            sev = c.get("severity", "info")
        else:
            claim = getattr(c, "claim", "")
            cb = getattr(c, "contradicted_by", "")
            did = getattr(c, "dimension_id", None)
            sev = getattr(c, "severity", "info")
        contradiction_flags.append(
            ContradictionFlag(
                claim=claim,
                contradicted_by=cb,
                dimension_id=did,
                severity=sev,
            )
        )

    emergent_targets = []
    for e in raw.emergent_targets:
        if isinstance(e, dict):
            did = e.get("dimension_id", "")
            reas = e.get("reason", "")
            prio = float(e.get("suggested_priority", 5.0))
        else:
            did = getattr(e, "dimension_id", "")
            reas = getattr(e, "reason", "")
            prio = float(getattr(e, "suggested_priority", 5.0))
        if did:
            emergent_targets.append(
                EmergentTarget(
                    dimension_id=did,
                    reason=reas,
                    suggested_priority=prio,
                )
            )

    # Validate overall_turn_quality against known categories
    quality = raw.overall_turn_quality
    try:
        QualityCategory(quality)
    except ValueError:
        quality = QualityCategory.ADEQUATE

    mode_signals = (
        raw.mode_specific_signals.model_dump(exclude_none=True)
        if hasattr(raw.mode_specific_signals, "model_dump")
        else (raw.mode_specific_signals or {})
    )
    diff_snapshot = (
        raw.difficulty_snapshot.model_dump(exclude_none=True)
        if hasattr(raw.difficulty_snapshot, "model_dump")
        else (raw.difficulty_snapshot or {})
    )

    return TurnAnalysis(
        session_id=input_data.session_id,
        turn_index=input_data.turn_index,
        coverage_classifications=coverage_items,
        overall_turn_quality=quality,
        strength_signals=strength_signals,
        weakness_signals=weakness_signals,
        uncertainty_signals=uncertainty_signals,
        contradiction_flags=contradiction_flags,
        emergent_targets=emergent_targets,
        mode_specific_signals=mode_signals,
        difficulty_snapshot=diff_snapshot,
        analyzer_model=model,
        analyzer_prompt_version=prompt_version,
        latency_ms=latency_ms,
        analyzed_at=datetime.now(UTC).isoformat(),
    )


# ---------------------------------------------------------------------------
# Main analysis function
# ---------------------------------------------------------------------------


async def analyze_turn(
    provider: LLMProvider,
    input_data: TurnAnalysisInput,
    *,
    session_id: str | None = None,
) -> TurnAnalysis:
    """Analyze a candidate's turn and produce a structured TurnAnalysis.

    This is the single entry point for V2 turn analysis. It:
    1. Formats the analysis prompt with the input data.
    2. Makes a single structured LLM call.
    3. Parses the output into a TurnAnalysis.
    4. Falls back to abstention on failure.

    The TurnAnalysis output is internal state — it feeds the planner but
    must never reach the evaluator or PublicTranscript.
    """
    settings = get_settings()
    prompt_tmpl = load_prompt("turn_analyzer_analysis")

    # Resolve the model role for turn analysis
    model = settings.resolved_model_for_role(settings.v2_model_roles.turn_analysis)

    # Format prompt inputs
    coverage_summary = _format_coverage_summary(input_data.current_coverage)
    prior_turns_ctx = _format_prior_turns(input_data.prior_turns)
    answer_text = input_data.answer_text or ""

    prompt_str = prompt_tmpl.render(
        untrusted_data_rule=UNTRUSTED_DATA_RULE,
        role=input_data.role,
        mode=input_data.mode,
        coverage_summary=coverage_summary,
        prior_turns_context=prior_turns_ctx,
        question=input_data.question_text,
        answer_block=wrap_untrusted(answer_text, source="candidate_answer"),
    )

    # Single LLM call — the core analysis
    started = time.perf_counter()
    token = active_session_id.set(session_id or input_data.session_id) if (session_id or input_data.session_id) else None

    try:
        res = await instrumented_call(
            provider,
            prompt_tmpl.name,
            prompt_tmpl.version,
            [Message(role="user", content=prompt_str)],
            temperature=prompt_tmpl.temperature or 0.0,
            max_tokens=prompt_tmpl.max_tokens or 800,
            json_schema=_AnalyzerLLMOutput,
        )

        raw = _AnalyzerLLMOutput.model_validate_json(res.text)
        latency_ms = int((time.perf_counter() - started) * 1000)

        return _parse_llm_output(
            raw,
            input_data,
            model=model,
            prompt_version=prompt_tmpl.version,
            latency_ms=latency_ms,
        )

    except (ValidationError, json.JSONDecodeError) as parse_err:
        logger.warning(
            "TurnAnalyzer JSON parse failed, attempting repair: %s",
            parse_err,
        )
        # Attempt one repair call
        try:
            repair_res = await instrumented_call(
                provider,
                f"{prompt_tmpl.name}_repair",
                prompt_tmpl.version,
                [
                    Message(role="user", content=prompt_str),
                    Message(role="assistant", content=res.text),
                    Message(
                        role="user",
                        content=(
                            "The output was not valid JSON matching the schema. "
                            "Please output strictly valid JSON matching the requested schema."
                        ),
                    ),
                ],
                temperature=0.0,
                max_tokens=prompt_tmpl.max_tokens or 800,
                json_schema=_AnalyzerLLMOutput,
            )
            raw = _AnalyzerLLMOutput.model_validate_json(repair_res.text)
            latency_ms = int((time.perf_counter() - started) * 1000)

            return _parse_llm_output(
                raw,
                input_data,
                model=model,
                prompt_version=prompt_tmpl.version,
                latency_ms=latency_ms,
            )
        except Exception as repair_err:
            logger.error(
                "TurnAnalyzer repair failed: %s. Returning abstention.", repair_err
            )
            latency_ms = int((time.perf_counter() - started) * 1000)
            return _empty_analysis(
                input_data,
                latency_ms=latency_ms,
                model=model,
                prompt_version=prompt_tmpl.version,
                reason=f"analysis_parse_failed: {parse_err}",
            )

    except Exception as call_err:
        logger.error("TurnAnalyzer LLM call failed: %s. Returning abstention.", call_err)
        latency_ms = int((time.perf_counter() - started) * 1000)
        return _empty_analysis(
            input_data,
            latency_ms=latency_ms,
            model=model,
            prompt_version=prompt_tmpl.version,
            reason=f"analysis_call_failed: {call_err}",
        )

    finally:
        if token is not None:
            active_session_id.reset(token)


# ---------------------------------------------------------------------------
# Deterministic fast-path checks (pre-LLM)
# ---------------------------------------------------------------------------


def fast_path_quality(answer_text: str) -> str | None:
    """Deterministic quality check before the LLM call.

    Returns a QualityCategory value if the answer is clearly empty or too short,
    or None if the LLM should decide.
    """
    if not answer_text or not answer_text.strip():
        return QualityCategory.EMPTY

    stripped = answer_text.strip()
    words = stripped.split()
    if len(words) < 5:
        return QualityCategory.INSUFFICIENT

    return None


async def analyze_turn_with_fast_path(
    provider: LLMProvider,
    input_data: TurnAnalysisInput,
    *,
    session_id: str | None = None,
) -> TurnAnalysis:
    """Analyze with deterministic fast-path checks before the LLM call.

    If the answer is clearly empty/insufficient, returns immediately without
    spending an LLM call. Otherwise delegates to the full analyzer.
    """
    fast_quality = fast_path_quality(input_data.answer_text)
    if fast_quality is not None:
        return TurnAnalysis(
            session_id=input_data.session_id,
            turn_index=input_data.turn_index,
            coverage_classifications=[],
            overall_turn_quality=fast_quality,
            strength_signals=[],
            weakness_signals=[],
            uncertainty_signals=[],
            contradiction_flags=[],
            emergent_targets=[],
            mode_specific_signals={},
            difficulty_snapshot={},
            analyzer_model="deterministic",
            analyzer_prompt_version=0,
            latency_ms=0,
            analyzed_at=datetime.now(UTC).isoformat(),
        )

    return await analyze_turn(provider, input_data, session_id=session_id)
