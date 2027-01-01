from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.disaster import MonitoredLocation, RiskAssessment
from app.schemas.common import DataSourceProvenance, RiskLevel
from app.schemas.predictions import (
    HazardPredictionDetail,
    LiveAssessmentRequest,
    RiskAssessmentResponse,
    ScenarioSimulationRequest,
)
from app.services.alert_service import generate_alerts_for_assessment
from app.services.ml_service import MLPredictorService
from app.services.weather_service import LiveWeatherService

STANDARD_DISCLOSURES = [
    "Flood predictions estimate statistical proximity to historical hydrological proxy extremes (GloFAS discharge anomalies), not verified civil flood inundation records.",
    "Heavy rainfall and heatwave outputs use 2010-2021 ERA5 training baselines and must not substitute for official meteorological agency warnings (WMO / NOAA / IMD).",
]


def _composite_score(flood: HazardPredictionDetail, rain: HazardPredictionDetail, heat: HazardPredictionDetail) -> tuple[float, RiskLevel, str]:
    """Compute overall multi-hazard composite score, tier, and dominant hazard."""
    probs = {
        "flood": flood.probability,
        "heavy_rainfall": rain.probability,
        "heatwave": heat.probability,
    }
    primary = max(probs, key=probs.get)  # type: ignore[arg-type]
    max_p = probs[primary]
    weighted = 0.55 * max_p + 0.45 * (sum(probs.values()) / 3.0)
    score_pct = round(min(100.0, weighted * 100.0), 1)

    order = {"Low": 0, "Moderate": 1, "High": 2, "Critical": 3}
    highest_tier = max([flood.risk_level, rain.risk_level, heat.risk_level], key=lambda t: order[t])
    return score_pct, highest_tier, primary


class AssessmentOrchestrator:
    """Coordinates live weather/flood retrieval, ML inference, persistence, and alerting."""

    def __init__(self, weather_service: LiveWeatherService, ml_service: MLPredictorService) -> None:
        self.weather_service = weather_service
        self.ml_service = ml_service

    def assess_live(self, db: Session, req: LiveAssessmentRequest) -> RiskAssessmentResponse:
        """Execute end-to-end live assessment for a monitored city or clicked map point."""
        loc_row: MonitoredLocation | None = None
        if req.location_id:
            loc_row = db.scalar(
                select(MonitoredLocation).where(MonitoredLocation.location_id == req.location_id)
            )
            if loc_row is None:
                raise KeyError(f"Unknown monitored location_id '{req.location_id}'.")
            lat, lon = loc_row.latitude, loc_row.longitude
            loc_name = f"{loc_row.name}, {loc_row.country}"
            loc_id = loc_row.location_id
        else:
            assert req.latitude is not None and req.longitude is not None
            lat, lon = float(req.latitude), float(req.longitude)
            loc_id = None
            loc_name = req.location_name or f"Custom Coordinate ({lat:.2f}, {lon:.2f})"

        weather = self.weather_service.fetch_live_weather_and_flood(
            latitude=lat, longitude=lon, location_name=loc_name, location_id=loc_id
        )
        flood, rain, heat, enriched_obs = self.ml_service.predict_live(weather)
        comp_pct, comp_level, primary = _composite_score(flood, rain, heat)
        any_proto = flood.is_prototype or rain.is_prototype or heat.is_prototype

        advisory = (
            f"Primary hazard signal: {primary.replace('_', ' ').title()} ({comp_level} tier). "
            f"Computed from live Open-Meteo Forecast & GloFAS analysis for reference date {weather.reference_date_utc}."
        )

        assessment_id: int | None = None
        alerts_created = 0
        if req.save_history:
            rec = RiskAssessment(
                location_id=loc_id,
                location_name=loc_name,
                latitude=weather.latitude,
                longitude=weather.longitude,
                mode="live_assessment",
                flood_probability=flood.probability,
                flood_risk_level=flood.risk_level,
                rainfall_probability=rain.probability,
                rainfall_risk_level=rain.risk_level,
                heatwave_probability=heat.probability,
                heatwave_risk_level=heat.risk_level,
                composite_risk_score=comp_pct,
                composite_risk_level=comp_level,
                model_is_prototype=any_proto,
                observation_timestamp=weather.reference_date_utc,
                data_sources_json={"sources": [s.model_dump() for s in weather.sources]},
                input_features_json=enriched_obs,
                hazard_details_json={
                    "flood": flood.model_dump(),
                    "heavy_rainfall": rain.model_dump(),
                    "heatwave": heat.model_dump(),
                },
            )
            db.add(rec)
            db.flush()
            alerts = generate_alerts_for_assessment(db, rec, [flood, rain, heat], is_scenario=False)
            db.commit()
            db.refresh(rec)
            assessment_id = rec.id
            alerts_created = len(alerts)

        return RiskAssessmentResponse(
            assessment_id=assessment_id,
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            mode="live_assessment",
            location_id=loc_id,
            location_name=loc_name,
            latitude=weather.latitude,
            longitude=weather.longitude,
            elevation_m=weather.elevation_m,
            observation_timestamp=weather.reference_date_utc,
            model_is_prototype=any_proto,
            composite_risk_score_pct=comp_pct,
            composite_risk_level=comp_level,
            primary_hazard=primary,
            summary_advisory=advisory,
            flood=flood,
            heavy_rainfall=rain,
            heatwave=heat,
            alerts_generated_count=alerts_created,
            latest_telemetry=enriched_obs,
            daily_series=weather.daily_series,
            sources=weather.sources,
            scientific_disclosures=STANDARD_DISCLOSURES,
        )

    def simulate_scenario(self, db: Session, req: ScenarioSimulationRequest) -> RiskAssessmentResponse:
        """Execute user-configured what-if risk scenario without mixing with live observations."""
        flood, rain, heat = self.ml_service.predict_scenario(req)
        comp_pct, comp_level, primary = _composite_score(flood, rain, heat)
        any_proto = flood.is_prototype or rain.is_prototype or heat.is_prototype
        now_iso = datetime.now(timezone.utc).isoformat()

        src = DataSourceProvenance(
            source_name="User What-If Scenario Input",
            endpoint="/api/v1/predictions/simulate",
            retrieved_at_utc=now_iso,
            data_kind="user_simulation",
            freshness_note="User-configured hypothetical parameters for stress-testing only; NOT live observations.",
            attribution="Local Scikit-learn inference on user-entered meteorological values.",
        )

        assessment_id: int | None = None
        if req.save_history:
            rec = RiskAssessment(
                location_id=None,
                location_name=req.location_name,
                latitude=req.latitude,
                longitude=req.longitude,
                mode="scenario_simulation",
                flood_probability=flood.probability,
                flood_risk_level=flood.risk_level,
                rainfall_probability=rain.probability,
                rainfall_risk_level=rain.risk_level,
                heatwave_probability=heat.probability,
                heatwave_risk_level=heat.risk_level,
                composite_risk_score=comp_pct,
                composite_risk_level=comp_level,
                model_is_prototype=any_proto,
                observation_timestamp=None,
                data_sources_json={"sources": [src.model_dump()]},
                input_features_json=req.model_dump(),
                hazard_details_json={
                    "flood": flood.model_dump(),
                    "heavy_rainfall": rain.model_dump(),
                    "heatwave": heat.model_dump(),
                },
            )
            db.add(rec)
            db.commit()
            db.refresh(rec)
            assessment_id = rec.id

        return RiskAssessmentResponse(
            assessment_id=assessment_id,
            created_at_utc=now_iso,
            mode="scenario_simulation",
            location_id=None,
            location_name=req.location_name,
            latitude=req.latitude,
            longitude=req.longitude,
            elevation_m=req.elevation_m,
            observation_timestamp=None,
            model_is_prototype=any_proto,
            composite_risk_score_pct=comp_pct,
            composite_risk_level=comp_level,
            primary_hazard=primary,
            summary_advisory=(
                f"SCENARIO SIMULATION — Primary hazard signal: {primary.replace('_', ' ').title()} ({comp_level} tier). "
                "Reflects synthetic user inputs only."
            ),
            flood=flood,
            heavy_rainfall=rain,
            heatwave=heat,
            alerts_generated_count=0,
            latest_telemetry=req.model_dump(),
            daily_series=[],
            sources=[src],
            scientific_disclosures=[
                "Scenario Simulation Mode: Values were manually configured for sensitivity testing and do not represent real-time meteorological telemetry.",
                *STANDARD_DISCLOSURES,
            ],
        )
