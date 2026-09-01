from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.ai.sanitize import scan_for_injection
from app.db import get_db
from app.deps import current_user_id, get_provider
from app.models.evaluation import GuardrailFlag
from app.schemas.profile import ProfileCreateRequest, ProfileResponse, ProfileUpdateRequest
from app.services.profile_service import (
    approve_profile,
    create_profile,
    extract_structured_profile,
    get_profile,
    update_profile,
)

router = APIRouter(prefix="/api/profiles", tags=["profiles"])


@router.post("", response_model=ProfileResponse)
async def create_profile_endpoint(
    request: ProfileCreateRequest,
    user_id: str = Depends(current_user_id),
    db: Session = Depends(get_db),
    provider=Depends(get_provider),
):

    # Check for injection in both text fields
    combined_text = (request.resume_text or "") + "\n" + (request.jd_text or "")
    scan = scan_for_injection(combined_text)
    if scan.detected:
        flag = GuardrailFlag(
            user_id=user_id,
            type="injection_attempt",
            severity="info",
            detail=scan.as_flag_detail(),
            shown_to_user=False,
        )
        db.add(flag)
        db.flush()

    structured_profile = await extract_structured_profile(
        provider, request.resume_text, request.jd_text
    )
    profile = create_profile(db, user_id, request.resume_text, request.jd_text, structured_profile)
    return profile


@router.get("/{profile_id}", response_model=ProfileResponse)
def get_profile_endpoint(
    profile_id: str,
    user_id: str = Depends(current_user_id),
    db: Session = Depends(get_db),
    provider=Depends(get_provider),
):
    profile = get_profile(db, user_id, profile_id)
    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found")
    return profile


@router.patch("/{profile_id}", response_model=ProfileResponse)
def update_profile_endpoint(
    profile_id: str,
    request: ProfileUpdateRequest,
    user_id: str = Depends(current_user_id),
    db: Session = Depends(get_db),
    provider=Depends(get_provider),
):
    profile = update_profile(db, user_id, profile_id, request.structured_profile)
    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found")
    return profile


@router.post("/{profile_id}/approve", response_model=ProfileResponse)
def approve_profile_endpoint(
    profile_id: str,
    user_id: str = Depends(current_user_id),
    db: Session = Depends(get_db),
    provider=Depends(get_provider),
):
    profile = approve_profile(db, user_id, profile_id)
    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found")
    return profile
