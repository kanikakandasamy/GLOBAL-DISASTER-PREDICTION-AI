from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.api.deps import get_cyclone_service, get_ml_service
from app.db.session import get_db
from app.models.disaster import AlertEvent, MonitoredLocation, RiskAssessment
from app.schemas.alerts import (
    AlertEventRead,
    AlertsListResponse,
    AlertUpdateRequest,
    DashboardOverviewResponse,
)
from app.services.alert_service import get_alert_counts
from app.services.cyclone_service import LiveCycloneService
from app.services.ml_service import MLPredictorService

router = APIRouter(tags=["Alerts & Overview"])


@router.get("/alerts", response_model=AlertsListResponse)
def list_alerts(
    status: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    hazard_type: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> AlertsListResponse:
    """List early warning alerts with optional status, severity, and hazard filters."""
    stmt = select(AlertEvent)
    if status:
        stmt = stmt.where(AlertEvent.status == status)
    if severity:
        stmt = stmt.where(AlertEvent.severity == severity)
    if hazard_type:
        stmt = stmt.where(AlertEvent.hazard_type == hazard_type)

    rows = db.scalars(stmt.order_by(desc(AlertEvent.created_at)).limit(limit)).all()
    counts = get_alert_counts(db)
    return AlertsListResponse(
        total_count=counts["total_count"],
        active_count=counts["active_count"],
        critical_active_count=counts["critical_active_count"],
        high_active_count=counts["high_active_count"],
        alerts=[AlertEventRead.model_validate(r) for r in rows],
    )


@router.patch("/alerts/{alert_id}", response_model=AlertEventRead)
def update_alert_status(
    alert_id: int,
    payload: AlertUpdateRequest,
    db: Session = Depends(get_db),
) -> AlertEventRead:
    """Acknowledge or resolve an existing alert event."""
    row = db.scalar(select(AlertEvent).where(AlertEvent.id == alert_id))
    if row is None:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found.")
    row.status = payload.status
    if payload.acknowledged_note is not None:
        row.acknowledged_note = payload.acknowledged_note
    db.commit()
    db.refresh(row)
    return AlertEventRead.model_validate(row)


@router.get("/overview", response_model=DashboardOverviewResponse)
def get_dashboard_overview(
    db: Session = Depends(get_db),
    cyclone_service: LiveCycloneService = Depends(get_cyclone_service),
    ml_service: MLPredictorService = Depends(get_ml_service),
) -> DashboardOverviewResponse:
    """Return high-level global situational summary across all modules."""
    monitored_total = db.scalar(select(func.count(MonitoredLocation.location_id))) or 0
    holdouts_total = (
        db.scalar(
            select(func.count(MonitoredLocation.location_id)).where(MonitoredLocation.geo_holdout.is_(True))
        )
        or 0
    )
    total_assessments = db.scalar(select(func.count(RiskAssessment.id))) or 0
    alert_counts = get_alert_counts(db)

    latest_rows = db.scalars(
        select(RiskAssessment).order_by(desc(RiskAssessment.created_at)).limit(8)
    ).all()
    recent_alerts = db.scalars(
        select(AlertEvent).order_by(desc(AlertEvent.created_at)).limit(6)
    ).all()

    try:
        cyclones = cyclone_service.get_live_cyclones()
        active_cyclones_count = cyclones.active_count
    except Exception:
        active_cyclones_count = 0

    return DashboardOverviewResponse(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        monitored_locations_count=int(monitored_total),
        geo_holdout_count=int(holdouts_total),
        total_assessments_run=int(total_assessments),
        active_alerts_count=alert_counts["active_count"],
        critical_alerts_count=alert_counts["critical_active_count"],
        active_cyclones_count=active_cyclones_count,
        ml_mode="trained_sklearn_models" if ml_service.models_loaded else "prototype_heuristic_fallback",
        latest_assessments=[
            {
                "id": r.id,
                "location_id": r.location_id,
                "location_name": r.location_name,
                "mode": r.mode,
                "composite_risk_score": r.composite_risk_score,
                "composite_risk_level": r.composite_risk_level,
                "flood_probability": r.flood_probability,
                "rainfall_probability": r.rainfall_probability,
                "heatwave_probability": r.heatwave_probability,
                "created_at": r.created_at.isoformat(),
            }
            for r in latest_rows
        ],
        recent_alerts=[AlertEventRead.model_validate(a) for a in recent_alerts],
    )
