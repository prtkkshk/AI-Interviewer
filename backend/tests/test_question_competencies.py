from pathlib import Path

import yaml

from app.services.rubric_registry import RubricRegistry


def test_all_questions_competencies_resolve():
    registry = RubricRegistry()
    content_dir = Path(__file__).resolve().parent.parent / "app" / "content" / "rubrics"
    registry.load_all(content_dir)

    questions_dir = Path(__file__).resolve().parent.parent / "app" / "content" / "questions"
    for path in questions_dir.glob("*.yaml"):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        for item in data["questions"]:
            competency = item["competency"]
            # Should not raise KeyError
            assert registry.get_dimension(competency) is not None, (
                f"Question {item['id']} has invalid competency {competency}"
            )
