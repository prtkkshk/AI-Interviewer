"""Rolling summarization and context window management for dynamic interviews.

Ensures that open-ended interviews do not incur unbounded token costs as turns increase,
by rolling older transcript history into a dense 2-4 sentence summary while preserving
the full transcript in the database.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import BaseModel

from app.ai.prompts import load_prompt
from app.ai.provider import LLMProvider, Message, active_session_id, instrumented_call
from app.ai.sanitize import UNTRUSTED_DATA_RULE, wrap_untrusted

logger = logging.getLogger(__name__)

DEFAULT_RAW_TURN_TOKEN_BUDGET = 800


class SummaryOutputSchema(BaseModel):
    summary: str


def estimate_tokens(text: str | None) -> int:
    """Fast character-based token estimation (~4 chars per token)."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def calculate_turns_tokens(turns: list[Any]) -> int:
    """Calculates total estimated tokens across all given turns (questions and answers)."""
    total = 0
    for t in turns:
        q_text = getattr(t, "question_text", None) or (
            t.get("question_text") if isinstance(t, dict) else ""
        )
        a_text = getattr(t, "answer_text", None) or (
            t.get("answer_text") if isinstance(t, dict) else ""
        )
        total += estimate_tokens(q_text)
        total += estimate_tokens(a_text)
    return total


def should_regenerate_summary(
    turns: list[Any], token_budget: int = DEFAULT_RAW_TURN_TOKEN_BUDGET
) -> bool:
    """Returns True if raw turn history exceeds the configured token budget."""
    return calculate_turns_tokens(turns) > token_budget


async def regenerate_rolling_summary(
    provider: LLMProvider,
    existing_summary: str,
    turns_to_fold: list[Any],
    role: str,
    mode: str,
    session_id: str | None = None,
) -> str:
    """Calls LLM to generate a dense 2-4 sentence running summary of the session so far."""
    if not turns_to_fold:
        return existing_summary

    prompt_tmpl = load_prompt("classifier_summarize")

    lines = []
    for t in turns_to_fold:
        idx = (
            getattr(t, "index", None)
            if hasattr(t, "index")
            else (t.get("index") if isinstance(t, dict) else "?")
        )
        q = (
            getattr(t, "question_text", "")
            if hasattr(t, "question_text")
            else (t.get("question_text", "") if isinstance(t, dict) else "")
        )
        a = (
            getattr(t, "answer_text", "")
            if hasattr(t, "answer_text")
            else (t.get("answer_text", "") if isinstance(t, dict) else "")
        )
        lines.append(f"Turn {idx} Question: {q}")
        lines.append(f"Turn {idx} Answer: {a}")
    new_turns_text = "\n".join(lines)

    prompt_str = prompt_tmpl.render(
        untrusted_data_rule=UNTRUSTED_DATA_RULE,
        role=role,
        mode=mode,
        existing_summary=existing_summary or "None yet (start of session).",
        new_turns_block=wrap_untrusted(new_turns_text, source="session_turns"),
    )

    token = active_session_id.set(session_id) if session_id else None
    try:
        res = await instrumented_call(
            provider,
            "classifier_summarize",
            prompt_tmpl.version,
            [Message(role="user", content=prompt_str)],
            temperature=prompt_tmpl.temperature or 0.0,
            json_schema=SummaryOutputSchema,
        )
        try:
            data = json.loads(res.text)
            return data.get("summary", res.text.strip())
        except Exception:
            return res.text.strip()
    finally:
        if token is not None:
            active_session_id.reset(token)


def get_bounded_generation_context(
    turns: list[Any],
    rolling_summary: str,
    token_budget: int = DEFAULT_RAW_TURN_TOKEN_BUDGET,
    min_recent_turns: int = 2,
) -> tuple[str, list[Any]]:
    """Returns (rolling_summary, recent_turns) bounded by token_budget for generation calls.

    Does not modify database session_turns; only bounds prompt context.
    """
    if len(turns) <= min_recent_turns or not should_regenerate_summary(turns, token_budget):
        return rolling_summary, turns

    # Keep at least min_recent_turns from the end
    recent_turns = turns[-min_recent_turns:]
    return rolling_summary, recent_turns
