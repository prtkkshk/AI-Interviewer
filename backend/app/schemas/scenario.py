from typing import Literal

from pydantic import BaseModel, model_validator

from app.models.enums import Role


class ClueSchema(BaseModel):
    id: str
    unlock_keywords: list[str]
    unlock_intent: str
    reveal: str
    is_red_herring: bool = False
    weight: Literal["critical", "important", "neutral"]


class ClosingCriteriaSchema(BaseModel):
    must_name: list[str]
    min_critical_clues: int


class ScenarioSchema(BaseModel):
    id: str
    role: list[Role]
    title: str
    brief: str
    hidden_root_cause: str
    dimensions_probed: list[str]
    clues: list[ClueSchema]
    ideal_path: list[str]
    closing_criteria: ClosingCriteriaSchema

    @model_validator(mode="after")
    def validate_scenario(self) -> "ScenarioSchema":
        clue_ids = {clue.id for clue in self.clues}

        # Check that all ideal_path ids exist in clues
        for path_id in self.ideal_path:
            if path_id not in clue_ids:
                raise ValueError(f"ideal_path references unknown clue id: {path_id}")

        critical_clues = [clue for clue in self.clues if clue.weight == "critical"]
        if len(critical_clues) < 2:
            raise ValueError("Scenario must have at least 2 critical clues")

        red_herrings = [clue for clue in self.clues if clue.is_red_herring]
        if not red_herrings:
            raise ValueError("Scenario must have at least 1 red herring clue")

        # The hidden_root_cause is exactly one string as defined in the schema.
        return self
