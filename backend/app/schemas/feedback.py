from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class FeedbackCreate(BaseModel):
    rating: int = Field(ge=1, le=5, description="1-5 satisfaction rating")
    harder_than_chatgpt: bool | None = Field(
        default=None,
        description="Whether the interview felt harder and more useful than ChatGPT",
    )
    free_text: str = Field(default="", max_length=10000, description="Qualitative feedback")


class FeedbackResponse(BaseModel):
    id: str
    session_id: str
    user_id: str
    rating: int
    harder_than_chatgpt: bool | None
    free_text: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
