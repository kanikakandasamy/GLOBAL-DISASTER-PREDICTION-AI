from typing import Any, Literal

from pydantic import BaseModel, Field

RiskLevel = Literal["Low", "Moderate", "High", "Critical"]
AssessmentMode = Literal["live_assessment", "scenario_simulation"]
HazardType = Literal["flood", "heavy_rainfall", "heatwave", "cyclone", "composite"]
AlertSeverity = Literal["moderate", "high", "critical"]
AlertStatus = Literal["active", "acknowledged", "resolved"]


class FeatureDriver(BaseModel):
    """Top feature contributing to a hazard model's prediction."""

    feature: str
    label: str
    value: float
    unit: str = ""
    relative_importance: float = Field(ge=0.0, le=1.0)


class DataSourceProvenance(BaseModel):
    """Transparent source, timestamp, and observation-vs-forecast metadata."""

    source_name: str
    endpoint: str
    retrieved_at_utc: str
    data_kind: Literal["observation_and_reanalysis", "model_forecast", "live_advisory_feed", "user_simulation"]
    freshness_note: str
    attribution: str


class HealthResponse(BaseModel):
    """System health check response."""

    status: str
    service: str
    version: str
    environment: str
    database_backend: str
    database_connected: bool
    ml_models_loaded: bool
    ml_mode: Literal["trained_sklearn_models", "prototype_heuristic_fallback"]
    timestamp_utc: str
