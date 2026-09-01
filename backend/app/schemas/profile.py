from datetime import datetime

from pydantic import BaseModel, Field


class ProfileMetric(BaseModel):
    name: str = Field(description="Name of the metric, e.g. retention, DAU")
    delta: str = Field(description="The change or value, e.g. +20%, $1M")


class ResumeEvidence(BaseModel):
    id: str = Field(description="Unique ID for this evidence, e.g. re_1")
    claim: str = Field(description="The main achievement or claim")
    kind: str = Field(description="Type of evidence: project, internship, coursework, role, etc.")
    period: str = Field(description="When this occurred, e.g. 2025, final year")
    metrics: list[ProfileMetric] = Field(
        default_factory=list, description="Any quantifiable metrics mentioned"
    )


class StructuredProfile(BaseModel):
    role_target: str = Field(description="The targeted role")
    resume_evidence: list[ResumeEvidence] = Field(description="Extracted claims from the resume")
    jd_emphasis: list[str] = Field(description="Key themes or requirements emphasized in the JD")
    skills: list[str] = Field(description="List of skills")
    notes: str = Field(default="", description="Any additional context")


class ProfileCreateRequest(BaseModel):
    resume_text: str | None = None
    jd_text: str | None = None


class ProfileResponse(BaseModel):
    id: str
    is_approved: bool
    version: int
    structured_profile: StructuredProfile
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class ProfileUpdateRequest(BaseModel):
    structured_profile: StructuredProfile
