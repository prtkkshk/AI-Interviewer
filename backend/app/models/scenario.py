from typing import Any

from sqlalchemy import JSON, Boolean, String
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base
from app.models.enums import Role


class ScenarioBank(Base):
    __tablename__ = "scenario_bank"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    role: Mapped[Role] = mapped_column(String, nullable=False)
    title: Mapped[str] = mapped_column(String, nullable=False)
    brief: Mapped[str] = mapped_column(String, nullable=False)
    hidden_root_cause: Mapped[str] = mapped_column(String, nullable=False)
    clues: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False)
    ideal_path: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    closing_criteria: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
