"""Coverage-update classifier call.

Evaluates the candidate's last answer in context of current coverage dimensions,
producing a structured classification result.
"""

from __future__ import annotations

import json
import logging

from pydantic import ValidationError

from app.ai.prompts import load_prompt
from app.ai.provider import LLMProvider, Message, active_session_id, instrumented_call
from app.ai.sanitize import UNTRUSTED_DATA_RULE, wrap_untrusted
from app.schemas.interview_plan import CoverageClassificationResult, InterviewPlanState

logger = logging.getLogger(__name__)


async def classify_turn_coverage(
    provider: LLMProvider,
    plan: InterviewPlanState,
    question: str,
    answer: str,
    role: str,
    mode: str,
    session_id: str | None = None,
) -> CoverageClassificationResult:
    """Invokes LLM to classify which dimensions were demonstrated in the answer."""
    prompt_tmpl = load_prompt("classifier_coverage")

    # Format coverage summary lines
    coverage_lines: list[str] = []
    for dim_id, cov in plan.coverage.items():
        status_val = cov.status.value if hasattr(cov.status, "value") else str(cov.status)
        coverage_lines.append(f"- {dim_id}: {status_val} (turns: {cov.turns})")
    coverage_summary = "\n".join(coverage_lines) if coverage_lines else "No dimensions tracked."

    prompt_str = prompt_tmpl.render(
        untrusted_data_rule=UNTRUSTED_DATA_RULE,
        role=role,
        mode=mode,
        coverage_summary=coverage_summary,
        question=question,
        answer_block=wrap_untrusted(answer, source="candidate_answer"),
    )

    token = active_session_id.set(session_id) if session_id else None
    try:
        res = await instrumented_call(
            provider,
            "classifier_coverage",
            prompt_tmpl.version,
            [Message(role="user", content=prompt_str)],
            temperature=prompt_tmpl.temperature or 0.0,
            json_schema=CoverageClassificationResult,
        )
        return CoverageClassificationResult.model_validate_json(res.text)
    except (ValidationError, json.JSONDecodeError) as err:
        logger.warning("Failed to parse coverage classification JSON, attempting repair: %s", err)
        # Attempt repair
        repair_prompt = (
            f"The following output was not valid JSON conforming to the requested schema. "
            f"Please output strictly valid JSON matching the schema:\n\n{res.text}"
        )
        try:
            repair_res = await instrumented_call(
                provider,
                "classifier_coverage_repair",
                prompt_tmpl.version,
                [
                    Message(role="user", content=prompt_str),
                    Message(role="assistant", content=res.text),
                    Message(role="user", content=repair_prompt),
                ],
                temperature=0.0,
                json_schema=CoverageClassificationResult,
            )
            return CoverageClassificationResult.model_validate_json(repair_res.text)
        except Exception as repair_err:
            logger.error(
                "Coverage classifier repair failed: %s. Returning fallback result.", repair_err
            )
            return CoverageClassificationResult(
                targeted_dimensions=[],
                turn_quality="adequate",
                summary_of_answer="Candidate answered the turn.",
            )
    finally:
        if token is not None:
            active_session_id.reset(token)
