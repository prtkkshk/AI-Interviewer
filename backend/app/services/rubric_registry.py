from pathlib import Path

import yaml
from pydantic import BaseModel, field_validator


class Dimension(BaseModel):
    id: str
    name: str
    definition: str
    anchors: dict[int, str]

    @field_validator("anchors")
    def validate_anchors(cls, v: dict[int, str]) -> dict[int, str]:
        if set(v.keys()) != {1, 2, 3, 4, 5}:
            raise ValueError("Anchors must contain exactly keys 1, 2, 3, 4, 5")
        return v


class RubricRegistry:
    def __init__(self) -> None:
        self.dimensions: dict[str, Dimension] = {}

    def load_from_yaml(self, filepath: Path) -> None:
        data = yaml.safe_load(filepath.read_text(encoding="utf-8"))
        for dim_data in data.get("dimensions", []):
            dim = Dimension(**dim_data)
            if dim.id in self.dimensions:
                raise ValueError(f"Dimension ID '{dim.id}' already exists. IDs must be unique.")
            self.dimensions[dim.id] = dim

    def load_all(self, directory: Path) -> None:
        self.dimensions.clear()
        for file in sorted(directory.glob("*.yaml")):
            self.load_from_yaml(file)

    def get_dimension(self, dimension_id: str) -> Dimension:
        if dimension_id not in self.dimensions:
            raise KeyError(f"Dimension '{dimension_id}' not found in registry")
        return self.dimensions[dimension_id]


# Global instance
registry = RubricRegistry()
