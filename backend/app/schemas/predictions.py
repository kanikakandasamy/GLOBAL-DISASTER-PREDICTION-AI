from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.common import AssessmentMode, DataSourceProvenance, FeatureDriver, RiskLevel
from app.schemas.weather import DailyWeatherFloodPoint


class LiveAssessmentRequest(BaseModel):
    """Request to assess live multi-hazard risk by location_id or coordinates."""

    location_id: str | None = None
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    location_name: str | None = Field(default=None, max_length=160)
    save_history: bool = True

    @model_validator(mode="after")
    def check_target_present(self) -> "LiveAssessmentRequest":
        """Ensure either location_id or both coordinates are provided."""
        if not self.location_id and (self.latitude is None or self.longitude is None):
            raise ValueError("Provide either location_id or both latitude and longitude.")
        return self


class ScenarioSimulationRequest(BaseModel):
    """What-if meteorological/hydrological stress-test payload."""

    location_name: str = Field(default="Custom Scenario Simulation", max_length=160)
    latitude: float = Field(default=25.59, ge=-90.0, le=90.0)
    longitude: float = Field(default=85.14, ge=-180.0, le=180.0)
    elevation_m: float = Field(default=55.0, ge=-100.0, le=6000.0)
    month: int = Field(default=7, ge=1, le=12)

    # Meteorological & hydrological parameters
    temp_max_c: float = Field(default=34.0, ge=-45.0, le=58.0)
    temp_min_c: float = Field(default=25.0, ge=-50.0, le=45.0)
    apparent_temp_max_c: float = Field(default=39.0, ge=-50.0, le=65.0)
    temp_max_3d_mean_c: float = Field(default=33.5, ge=-45.0, le=58.0)
    temp_max_anomaly_vs_train_c: float = Field(default=2.5, ge=-25.0, le=25.0)
    rh_mean_pct: float = Field(default=82.0, ge=0.0, le=100.0)
    rh_min_pct: float = Field(default=64.0, ge=0.0, le=100.0)
    pressure_msl_mean_hpa: float = Field(default=1003.0, ge=900.0, le=1060.0)
    pressure_msl_min_hpa: float = Field(default=999.0, ge=890.0, le=1060.0)
    pressure_drop_24h_hpa: float = Field(default=-4.5, ge=-50.0, le=50.0)
    wind_speed_max_kmh: float = Field(default=36.0, ge=0.0, le=300.0)
    wind_gusts_max_kmh: float = Field(default=58.0, ge=0.0, le=360.0)
    precip_1d_mm: float = Field(default=42.0, ge=0.0, le=1000.0)
    precip_3d_sum_mm: float = Field(default=110.0, ge=0.0, le=2000.0)
    precip_7d_sum_mm: float = Field(default=165.0, ge=0.0, le=3000.0)
    precip_14d_sum_mm: float = Field(default=220.0, ge=0.0, le=4000.0)
    precip_hours: float = Field(default=12.0, ge=0.0, le=24.0)
    soil_moisture_0_7cm_mean: float = Field(default=0.41, ge=0.0, le=0.8)
    soil_moisture_0_7cm_max: float = Field(default=0.45, ge=0.0, le=0.8)
    river_discharge_m3s: float = Field(default=650.0, ge=0.0, le=300000.0)
    river_discharge_max_m3s: float = Field(default=720.0, ge=0.0, le=300000.0)
    river_discharge_3d_mean_m3s: float = Field(default=540.0, ge=0.0, le=300000.0)
    river_discharge_change_1d_m3s: float = Field(default=120.0, ge=-100000.0, le=100000.0)
    river_discharge_anomaly_ratio: float = Field(default=2.8, ge=0.0, le=100.0)
    consecutive_hot_days_to_date: int = Field(default=0, ge=0, le=60)
    hot_day_flag_obs: int = Field(default=0, ge=0, le=1)
    regional_heavy_rain_threshold_mm: float = Field(default=35.0, ge=10.0, le=400.0)
    heat_tmax_threshold_c: float = Field(default=36.0, ge=20.0, le=55.0)
    heat_tmin_threshold_c: float = Field(default=23.0, ge=5.0, le=40.0)
    save_history: bool = False


class HazardPredictionDetail(BaseModel):
    """Single hazard prediction outcome, model metadata, drivers, and disclosures."""

    hazard_type: str
    probability: float = Field(ge=0.0, le=1.0)
    risk_score_pct: float = Field(ge=0.0, le=100.0)
    risk_level: RiskLevel
    decision_threshold: float
    model_name: str
    is_prototype: bool
    horizon_label: str
    label_definition_note: str
    top_drivers: list[FeatureDriver]


class RiskAssessmentResponse(BaseModel):
    """Full multi-hazard prediction result with telemetry and source disclosures."""

    assessment_id: int | None = None
    created_at_utc: str
    mode: AssessmentMode
    location_id: str | None = None
    location_name: str
    latitude: float
    longitude: float
    elevation_m: float | None = None
    observation_timestamp: str | None = None
    model_is_prototype: bool

    composite_risk_score_pct: float
    composite_risk_level: RiskLevel
    primary_hazard: str
    summary_advisory: str

    flood: HazardPredictionDetail
    heavy_rainfall: HazardPredictionDetail
    heatwave: HazardPredictionDetail

    alerts_generated_count: int = 0
    latest_telemetry: dict[str, Any]
    daily_series: list[DailyWeatherFloodPoint] = Field(default_factory=list)
    sources: list[DataSourceProvenance]
    scientific_disclosures: list[str]


class RiskAssessmentHistoryItem(BaseModel):
    """Compact stored risk assessment record for dashboard tables."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    location_id: str | None
    location_name: str
    latitude: float
    longitude: float
    mode: str
    flood_probability: float
    flood_risk_level: str
    rainfall_probability: float
    rainfall_risk_level: str
    heatwave_probability: float
    heatwave_risk_level: str
    composite_risk_score: float
    composite_risk_level: str
    model_is_prototype: bool
    observation_timestamp: str | None


class RiskHistoryResponse(BaseModel):
    """Paginated risk assessment history and overview metrics."""

    total_records: int
    items: list[RiskAssessmentHistoryItem]


class BatchAssessmentRequest(BaseModel):
    """Request to assess multiple monitored stations with batching and fault isolation."""

    location_ids: list[str] | None = Field(default=None, max_length=50)
    save_history: bool = True


class BatchStationFailure(BaseModel):
    """Per-station error details captured without aborting sibling assessments."""

    location_id: str | None = None
    location_name: str
    status_code: int = 502
    is_rate_limited: bool = False
    retry_after_seconds: float | None = None
    error: str


class BatchAssessmentResponse(BaseModel):
    """Aggregated multi-station risk assessment results with partial failure reporting."""

    total_requested: int
    succeeded_count: int
    failed_count: int
    cache_hits_count: int = 0
    rate_limited: bool = False
    retry_after_seconds: float | None = None
    results: list[RiskAssessmentResponse] = Field(default_factory=list)
    failures: list[BatchStationFailure] = Field(default_factory=list)
