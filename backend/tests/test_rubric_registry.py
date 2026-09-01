from pathlib import Path

import pytest
from pydantic import ValidationError

from app.services.rubric_registry import RubricRegistry


def test_rubric_registry_loads_valid_yaml(tmp_path):
    valid_yaml = """
dimensions:
  - id: test_dim
    name: Test Dimension
    definition: "Test definition"
    anchors:
      1: "One"
      2: "Two"
      3: "Three"
      4: "Four"
      5: "Five"
"""
    file_path = tmp_path / "valid.yaml"
    file_path.write_text(valid_yaml)

    registry = RubricRegistry()
    registry.load_from_yaml(file_path)

    dim = registry.get_dimension("test_dim")
    assert dim.name == "Test Dimension"
    assert dim.anchors[1] == "One"
    assert dim.anchors[5] == "Five"


def test_rubric_registry_fails_on_missing_anchors(tmp_path):
    invalid_yaml = """
dimensions:
  - id: test_dim
    name: Test Dimension
    definition: "Test definition"
    anchors:
      1: "One"
      3: "Three"
      5: "Five"
"""
    file_path = tmp_path / "invalid.yaml"
    file_path.write_text(invalid_yaml)

    registry = RubricRegistry()
    with pytest.raises(ValidationError):
        registry.load_from_yaml(file_path)


def test_rubric_registry_fails_on_duplicate_ids(tmp_path):
    yaml_one = """
dimensions:
  - id: collide
    name: Dim One
    definition: "Def"
    anchors: {1: "a", 2: "b", 3: "c", 4: "d", 5: "e"}
"""
    yaml_two = """
dimensions:
  - id: collide
    name: Dim Two
    definition: "Def"
    anchors: {1: "a", 2: "b", 3: "c", 4: "d", 5: "e"}
"""
    dir_path = tmp_path / "rubrics"
    dir_path.mkdir()
    (dir_path / "one.yaml").write_text(yaml_one)
    (dir_path / "two.yaml").write_text(yaml_two)

    registry = RubricRegistry()
    with pytest.raises(ValueError, match="already exists"):
        registry.load_all(dir_path)


def test_actual_content_rubrics_load():
    registry = RubricRegistry()
    content_dir = Path(__file__).resolve().parent.parent / "app" / "content" / "rubrics"
    registry.load_all(content_dir)
    assert len(registry.dimensions) == 16  # 7 universal + 5 pm + 4 ai_pm
