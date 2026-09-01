from __future__ import annotations

import json

from sqlalchemy.orm import Session

from app.ai.prompts import load_prompt
from app.ai.provider import LLMProvider, Message, instrumented_call
from app.ai.sanitize import UNTRUSTED_DATA_RULE
from app.models import QuestionBank
from app.models.enums import SourceType


async def generate_variation(
    db: Session,
    provider: LLMProvider,
    seed_question: QuestionBank,
    profile: dict | None = None,
) -> QuestionBank:
    """Generate an AI variation of a seed question, constrained to rephrase/re-contextualize."""
    prompt = load_prompt("generate_ai_variant")

    candidate_profile_section = ""
    if profile:
        profile_text = json.dumps(profile, indent=2)
        candidate_profile_section = (
            f"Candidate Profile:\n"
            f'<untrusted_data source="candidate_profile">\n'
            f"{profile_text}\n"
            f"</untrusted_data>"
        )

    system = prompt.render(
        role_label=seed_question.role,
        untrusted_data_rule=UNTRUSTED_DATA_RULE,
        seed_question=seed_question.text,
        candidate_profile_section=candidate_profile_section,
    )

    response = await instrumented_call(
        provider,
        prompt.name,
        prompt.version,
        [Message(role="user", content=system)],
        temperature=prompt.temperature or 0.7,
        max_tokens=200,
    )

    variant_text = response.text.strip().strip('"').strip()

    variant = QuestionBank(
        role=seed_question.role,
        mode=seed_question.mode,
        competency=seed_question.competency,
        text=variant_text,
        source_type=SourceType.AI_VARIANT,
        parent_question_id=seed_question.id,
    )
    db.add(variant)
    db.commit()
    db.refresh(variant)

    return variant
