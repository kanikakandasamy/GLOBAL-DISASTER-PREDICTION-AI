from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.common import AlertSeverity, AlertStatus


class AlertEventRead(BaseModel):
    """Serialized early warning alert record."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    updated_at: datetime
    assessment_id: int | None = None
    location_id: str | None = None
    location_name: str
    latitude: float
    longitude: float
    hazard_type: str
    severity: str
    status: str
    probability_score: float | None = None
    title: str
    message: str
    source_name: str
    is_experimental_project_advisory: bool
    acknowledged_note: str | None = None


class AlertUpdateRequest(BaseModel):
    """Request to update alert lifecycle status."""

    status: AlertStatus
    acknowledged_note: str | None = Field(default=None, max_length=500)


class AlertsListResponse(BaseModel):
    """Alert listing with summary severity/status counts."""

    total_count: int
    active_count: int
    critical_active_count: int
    high_active_count: int
    alerts: list[AlertEventRead]


class DashboardOverviewResponse(BaseModel):
    """Aggregated global status snapshot for the home overview dashboard."""

    generated_at_utc: str
    monitored_locations_count: int
    geo_holdout_count: int
    total_assessments_run: int
    active_alerts_count: int
    critical_alerts_count: int
    active_cyclones_count: int
    ml_mode: str
    latest_assessments: list[dict]
    recent_alerts: list[AlertEventRead]
