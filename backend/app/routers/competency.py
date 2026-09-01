from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db import get_db
from app.deps import current_user_id
from app.models.evaluation import CompetencySnapshot

router = APIRouter(prefix="/api/competency", tags=["competency"])


class CompetencyTrendData(BaseModel):
    session_id: str
    date: str
    score: int
    ewma: float


class CompetencySeries(BaseModel):
    competency: str
    data: list[CompetencyTrendData]


class CompetencyResponse(BaseModel):
    role: str
    series: list[CompetencySeries]


@router.get("", response_model=CompetencyResponse)
def get_competency_series(
    role: str,
    db: Session = Depends(get_db),
    user_id: str = Depends(current_user_id),
):
    snapshots = (
        db.query(CompetencySnapshot)
        .filter_by(user_id=user_id, role=role)
        .order_by(CompetencySnapshot.created_at.asc())
        .all()
    )

    # Group by competency
    grouped: dict[str, list[CompetencySnapshot]] = {}
    for snap in snapshots:
        if snap.competency not in grouped:
            grouped[snap.competency] = []
        grouped[snap.competency].append(snap)

    series_out = []
    alpha = 0.4

    for comp, snaps in grouped.items():
        data_out = []
        current_ewma = None
        for s in snaps:
            if current_ewma is None:
                current_ewma = float(s.score)
            else:
                current_ewma = (alpha * s.score) + ((1 - alpha) * current_ewma)

            data_out.append(
                CompetencyTrendData(
                    session_id=s.session_id or "",
                    date=s.created_at.isoformat(),
                    score=s.score,
                    ewma=round(current_ewma, 2),
                )
            )
        series_out.append(CompetencySeries(competency=comp, data=data_out))

    return CompetencyResponse(role=role, series=series_out)
