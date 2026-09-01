"""Scenario Engine for Metrics Mode root-cause investigations.

Per design-v2.md s3.5: Clue-unlock structure, keyword matching, and hidden_root_cause
remain deterministic data structures. The phrasing of clue reveals and no-signal replies
goes through the dynamic generation + critic path, with leaks_hidden_scenario_info
strictly enforced against scenario.hidden_root_cause.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from pydantic import BaseModel

from app.ai.critic import run_critic_pass
from app.ai.prompts import load_prompt
from app.ai.provider import LLMProvider, Message, instrumented_call
from app.ai.sanitize import UNTRUSTED_DATA_RULE, wrap_untrusted
from app.models.scenario import ScenarioBank
from app.schemas.interview_plan import InterviewPlanState

logger = logging.getLogger(__name__)


class ClassifierOutput(BaseModel):
    clue_id: str | None


class NeutralOutput(BaseModel):
    interviewer_response: str


class RevealOutput(BaseModel):
    interviewer_response: str
    leaks_root_cause: bool = False


class ScenarioEngine:
    def __init__(self, provider: LLMProvider):
        self.provider = provider

    async def process_turn(
        self,
        scenario: ScenarioBank,
        revealed_clues_ids: list[str],
        candidate_question: str,
        plan: InterviewPlanState | None = None,
        session_id: str | None = None,
    ) -> tuple[str | None, str]:
        """Returns (unlocked_clue_id, response_text).

        Deterministic keyword and intent matching unlocks clues;
        Phrasing is generated dynamically and verified against hidden_root_cause leaks.
        """
        candidate_lower = candidate_question.lower()
        all_clues = scenario.clues

        locked_clues = [c for c in all_clues if c["id"] not in revealed_clues_ids]

        # 1. Deterministic keyword match
        for clue in locked_clues:
            for kw in clue["unlock_keywords"]:
                pattern = r"\b" + re.escape(kw.lower()) + r"\b"
                if re.search(pattern, candidate_lower):
                    dynamic_reveal = await self._generate_dynamic_reveal(
                        scenario, clue, candidate_question, plan, session_id
                    )
                    return clue["id"], dynamic_reveal

        if not locked_clues:
            neutral = await self._generate_neutral(scenario, candidate_question, plan, session_id)
            return None, neutral

        # 2. Classifier fallback
        matched_id = await self._classify_intent(locked_clues, candidate_question)
        if matched_id:
            for c in locked_clues:
                if c["id"] == matched_id:
                    dynamic_reveal = await self._generate_dynamic_reveal(
                        scenario, c, candidate_question, plan, session_id
                    )
                    return matched_id, dynamic_reveal

        # 3. No match -> dynamic neutral response
        neutral_text = await self._generate_neutral(scenario, candidate_question, plan, session_id)
        return None, neutral_text

    async def _classify_intent(
        self, locked_clues: list[dict[str, Any]], candidate_question: str
    ) -> str | None:
        prompt_tmpl = load_prompt("scenario_classify")

        clues_json = json.dumps(
            [{"id": c["id"], "unlock_intent": c["unlock_intent"]} for c in locked_clues], indent=2
        )

        prompt_text = prompt_tmpl.render(
            locked_clues=clues_json,
            candidate_question=wrap_untrusted(candidate_question, source="candidate_question"),
        )

        response = await instrumented_call(
            provider=self.provider,
            messages=[Message(role="user", content=prompt_text)],
            temperature=prompt_tmpl.temperature or 0.0,
            json_schema=ClassifierOutput,
            prompt_name=prompt_tmpl.name,
            prompt_version=prompt_tmpl.version,
        )

        parsed = ClassifierOutput.model_validate_json(response.text)
        return parsed.clue_id

    async def _generate_dynamic_reveal(
        self,
        scenario: ScenarioBank,
        clue: dict[str, Any],
        candidate_question: str,
        plan: InterviewPlanState | None = None,
        session_id: str | None = None,
    ) -> str:
        """Generates dynamic phrasing for the unlocked clue and validates with the critic."""
        prompt_tmpl = load_prompt("scenario_reveal")

        prompt_text = prompt_tmpl.render(
            untrusted_data_rule=UNTRUSTED_DATA_RULE,
            brief=scenario.brief,
            candidate_question_block=wrap_untrusted(
                candidate_question, source="candidate_question"
            ),
            clue_status=f"Unlocked clue '{clue['id']}'",
            clue_reveal_text=clue["reveal"],
        )

        try:
            response = await instrumented_call(
                provider=self.provider,
                messages=[Message(role="user", content=prompt_text)],
                temperature=prompt_tmpl.temperature or 0.5,
                json_schema=RevealOutput,
                prompt_name=prompt_tmpl.name,
                prompt_version=prompt_tmpl.version,
            )
            parsed = RevealOutput.model_validate_json(response.text)
            text = parsed.interviewer_response.strip()

            # Critic validation pass against hidden root cause leak
            if plan is not None:
                role_val = scenario.role[0] if isinstance(scenario.role, list) else scenario.role
                critic_res = await run_critic_pass(
                    provider=self.provider,
                    proposed_question=text,
                    plan=plan,
                    role=role_val,
                    mode="metrics",
                    asked_questions=[],
                    hidden_root_cause=scenario.hidden_root_cause,
                    session_id=session_id,
                )
                if critic_res.verdict != "pass" or critic_res.leaks_hidden_scenario_info:
                    logger.warning(
                        "Dynamic clue phrasing critic check failed (%s). Falling back to static reveal.",
                        critic_res.objection,
                    )
                    return clue["reveal"]

            return text
        except Exception as err:
            logger.warning(
                "Dynamic clue reveal generation encountered error: %s. Using static reveal.", err
            )
            return clue["reveal"]

    async def _generate_neutral(
        self,
        scenario: ScenarioBank,
        candidate_question: str,
        plan: InterviewPlanState | None = None,
        session_id: str | None = None,
    ) -> str:
        prompt_tmpl = load_prompt("scenario_neutral")

        prompt_text = prompt_tmpl.render(
            brief=scenario.brief,
            candidate_question=wrap_untrusted(candidate_question, source="candidate_question"),
        )

        try:
            response = await instrumented_call(
                provider=self.provider,
                messages=[Message(role="user", content=prompt_text)],
                temperature=prompt_tmpl.temperature or 0.7,
                json_schema=NeutralOutput,
                prompt_name=prompt_tmpl.name,
                prompt_version=prompt_tmpl.version,
            )
            parsed = NeutralOutput.model_validate_json(response.text)
            text = parsed.interviewer_response.strip()

            # Verify no leak
            if plan is not None:
                role_val = scenario.role[0] if isinstance(scenario.role, list) else scenario.role
                critic_res = await run_critic_pass(
                    provider=self.provider,
                    proposed_question=text,
                    plan=plan,
                    role=role_val,
                    mode="metrics",
                    asked_questions=[],
                    hidden_root_cause=scenario.hidden_root_cause,
                    session_id=session_id,
                )
                if critic_res.verdict != "pass" or critic_res.leaks_hidden_scenario_info:
                    logger.warning(
                        "Dynamic neutral response critic check failed (%s). Falling back to safe generic neutral.",
                        critic_res.objection,
                    )
                    return "That segment shows no anomalous variance or unusual patterns."

            return text
        except Exception as err:
            logger.warning(
                "Dynamic neutral generation encountered error: %s. Using safe default.", err
            )
            return "That segment shows no anomalous variance or unusual patterns."
