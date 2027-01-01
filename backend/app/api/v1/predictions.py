from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.api.deps import get_assessment_orchestrator
from app.db.session import get_db
from app.models.disaster import RiskAssessment
from app.schemas.predictions import (
    LiveAssessmentRequest,
    RiskAssessmentHistoryItem,
    RiskAssessmentResponse,
    RiskHistoryResponse,
    ScenarioSimulationRequest,
)
from app.services.assessment_service import AssessmentOrchestrator
from app.services.weather_service import ExternalAPIError

router = APIRouter(prefix="/predictions", tags=["Predictions"])


@router.post("/assess", response_model=RiskAssessmentResponse)
def assess_live_risk(
    payload: LiveAssessmentRequest,
    db: Session = Depends(get_db),
    orchestrator: AssessmentOrchestrator = Depends(get_assessment_orchestrator),
) -> RiskAssessmentResponse:
    """Run live multi-hazard prediction using real-time Open-Meteo & GloFAS telemetry."""
    try:
        return orchestrator.assess_live(db, payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ExternalAPIError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/simulate", response_model=RiskAssessmentResponse)
def simulate_risk_scenario(
    payload: ScenarioSimulationRequest,
    db: Session = Depends(get_db),
    orchestrator: AssessmentOrchestrator = Depends(get_assessment_orchestrator),
) -> RiskAssessmentResponse:
    """Run custom scenario simulation without conflating inputs with live observations."""
    return orchestrator.simulate_scenario(db, payload)


@router.get("/history", response_model=RiskHistoryResponse)
def get_prediction_history(
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    mode: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> RiskHistoryResponse:
    """List recent multi-hazard risk assessment history persisted in database."""
    count_stmt = select(func.count(RiskAssessment.id))
    stmt = select(RiskAssessment)
    if mode:
        count_stmt = count_stmt.where(RiskAssessment.mode == mode)
        stmt = stmt.where(RiskAssessment.mode == mode)

    total = db.scalar(count_stmt) or 0
    rows = db.scalars(
        stmt.order_by(desc(RiskAssessment.created_at)).offset(offset).limit(limit)
    ).all()
    return RiskHistoryResponse(
        total_records=int(total),
        items=[RiskAssessmentHistoryItem.model_validate(r) for r in rows],
    )
