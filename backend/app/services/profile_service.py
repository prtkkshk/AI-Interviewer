from __future__ import annotations

from sqlalchemy.orm import Session

from app.ai.provider import LLMProvider
from app.ai.sanitize import wrap_untrusted
from app.config import get_settings
from app.models.profile import CandidateProfile, CandidateProfileRevision
from app.schemas.profile import StructuredProfile


async def extract_structured_profile(
    provider: LLMProvider, resume_text: str | None, jd_text: str | None
) -> StructuredProfile:
    from pathlib import Path

    from app.ai.provider import Message

    prompts_dir = Path(__file__).resolve().parent.parent / "ai" / "prompts"
    prompt_path = prompts_dir / "profile_extract.md"
    prompt_text = prompt_path.read_text(encoding="utf-8")

    # Strip frontmatter if present
    if prompt_text.startswith("---"):
        _, _, prompt_text = prompt_text.partition("---")
        prompt_text = prompt_text.partition("---")[2].strip()

    resume_section = ""
    if resume_text:
        resume_section = wrap_untrusted(resume_text, source="resume")

    jd_section = ""
    if jd_text:
        jd_section = wrap_untrusted(jd_text, source="jd")

    filled_prompt = prompt_text.replace("{{resume_section}}", resume_section).replace(
        "{{jd_section}}", jd_section
    )

    messages = [Message(role="user", content=filled_prompt)]

    settings = get_settings()
    response = await provider.chat(
        messages=messages,
        temperature=0.0,
        json_schema=StructuredProfile,
        timeout_s=settings.llm_timeout_s,
    )

    return StructuredProfile.model_validate_json(response.text)


def create_profile(
    db: Session,
    user_id: str,
    resume_text: str | None,
    jd_text: str | None,
    structured_profile: StructuredProfile,
) -> CandidateProfile:
    profile = CandidateProfile(
        user_id=user_id,
        raw_resume_text=resume_text,
        raw_jd_text=jd_text,
        structured_profile=structured_profile.model_dump(),
        is_approved=False,
        version=1,
    )
    db.add(profile)
    db.flush()

    revision = CandidateProfileRevision(
        profile_id=profile.id,
        version=profile.version,
        structured_profile=profile.structured_profile,
        edited_by="system",
    )
    db.add(revision)
    db.commit()
    db.refresh(profile)
    return profile


def get_profile(db: Session, user_id: str, profile_id: str) -> CandidateProfile | None:
    return (
        db.query(CandidateProfile)
        .filter(CandidateProfile.id == profile_id, CandidateProfile.user_id == user_id)
        .first()
    )


def update_profile(
    db: Session, user_id: str, profile_id: str, structured_profile: StructuredProfile
) -> CandidateProfile | None:
    profile = get_profile(db, user_id, profile_id)
    if not profile:
        return None

    profile.structured_profile = structured_profile.model_dump()
    profile.version += 1
    profile.is_approved = False

    revision = CandidateProfileRevision(
        profile_id=profile.id,
        version=profile.version,
        structured_profile=profile.structured_profile,
        edited_by="user",
    )
    db.add(revision)
    db.commit()
    db.refresh(profile)
    return profile


def approve_profile(db: Session, user_id: str, profile_id: str) -> CandidateProfile | None:
    profile = get_profile(db, user_id, profile_id)
    if not profile:
        return None

    profile.is_approved = True
    db.commit()
    db.refresh(profile)
    return profile
