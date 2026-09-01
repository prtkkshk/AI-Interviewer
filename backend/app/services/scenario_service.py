from pathlib import Path

import yaml
from sqlalchemy.orm import Session

from app.models.enums import Role
from app.models.scenario import ScenarioBank
from app.schemas.scenario import ScenarioSchema

CONTENT_DIR = Path(__file__).parent.parent / "content"


def load_scenarios(db: Session) -> int:
    scenarios_dir = CONTENT_DIR / "scenarios"
    if not scenarios_dir.exists():
        scenarios_dir.mkdir(parents=True)
        return 0

    count = 0
    # sorted(): Path.glob() returns filesystem order, which is not alphabetical and not stable
    # across platforms/filesystems -- unsorted iteration here made scenario insertion order (and
    # therefore get_next_scenario's un-ordered `.first()`) effectively random per machine.
    for yaml_file in sorted(scenarios_dir.glob("*.yaml")):
        with open(yaml_file, encoding="utf-8") as f:
            data = yaml.safe_load(f)
            if not data:
                continue

            # If the file contains a list of scenarios, or just one
            scenario_dicts = data if isinstance(data, list) else [data]

            for s_dict in scenario_dicts:
                schema = ScenarioSchema(**s_dict)
                for r in schema.role:
                    # check if already exists
                    existing = (
                        db.query(ScenarioBank)
                        .filter(ScenarioBank.id == schema.id, ScenarioBank.role == r)
                        .first()
                    )

                    if existing:
                        existing.title = schema.title
                        existing.brief = schema.brief
                        existing.hidden_root_cause = schema.hidden_root_cause
                        existing.clues = [c.model_dump() for c in schema.clues]
                        existing.ideal_path = schema.ideal_path
                        existing.closing_criteria = schema.closing_criteria.model_dump()
                    else:
                        new_scenario = ScenarioBank(
                            id=schema.id,
                            role=r,
                            title=schema.title,
                            brief=schema.brief,
                            hidden_root_cause=schema.hidden_root_cause,
                            clues=[c.model_dump() for c in schema.clues],
                            ideal_path=schema.ideal_path,
                            closing_criteria=schema.closing_criteria.model_dump(),
                        )
                        db.add(new_scenario)
                    count += 1
    db.commit()
    return count


def get_scenario(db: Session, scenario_id: str, role: str | Role) -> ScenarioBank | None:
    role_str = str(role.value if isinstance(role, Role) else role)
    return (
        db.query(ScenarioBank)
        .filter(
            ScenarioBank.id == scenario_id,
            ScenarioBank.role == role_str,
            ScenarioBank.active.is_(True),
        )
        .first()
    )


def get_next_scenario(
    db: Session, role: str | Role, exclude_ids: list[str] | None = None
) -> ScenarioBank | None:
    role_str = str(role.value if isinstance(role, Role) else role)
    query = db.query(ScenarioBank).filter(
        ScenarioBank.role == role_str, ScenarioBank.active.is_(True)
    )
    if exclude_ids:
        query = query.filter(ScenarioBank.id.notin_(exclude_ids))

    # Deterministic ordering: without ORDER BY, SQL row order is unspecified, and it drifted
    # with insertion order above. True no-repeat-across-sessions selection is a later refinement
    # (mirrors the Phase 2 question_service pattern) -- this at least makes "the first one" a
    # stable, reproducible choice rather than whatever the filesystem/DB happened to return.
    return query.order_by(ScenarioBank.id).first()
