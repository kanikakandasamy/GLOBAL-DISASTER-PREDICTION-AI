from typing import Any

from pydantic import BaseModel, Field

from app.schemas.common import DataSourceProvenance


class DailyWeatherFloodPoint(BaseModel):
    """Single day of combined meteorological & river discharge series."""

    date: str
    series_kind: str  # observed_recent | forecast_7d
    temperature_2m_max: float | None = None
    temperature_2m_min: float | None = None
    apparent_temperature_max: float | None = None
    precipitation_sum: float | None = None
    precipitation_hours: float | None = None
    wind_speed_10m_max: float | None = None
    wind_gusts_10m_max: float | None = None
    rh_mean_pct: float | None = None
    rh_min_pct: float | None = None
    pressure_msl_mean_hpa: float | None = None
    pressure_msl_min_hpa: float | None = None
    soil_moisture_0_7cm_mean: float | None = None
    soil_moisture_0_7cm_max: float | None = None
    river_discharge_m3s: float | None = None


class LiveWeatherResponse(BaseModel):
    """Live Open-Meteo Weather & GloFAS Flood time-series for a coordinate."""

    location_id: str | None = None
    location_name: str
    latitude: float
    longitude: float
    elevation_m: float | None = None
    timezone: str
    reference_date_utc: str
    retrieved_at_utc: str
    past_days_count: int
    forecast_days_count: int
    latest_observed: dict[str, Any]
    daily_series: list[DailyWeatherFloodPoint]
    sources: list[DataSourceProvenance]
    flood_telemetry_available: bool = True
    telemetry_warnings: list[str] = Field(default_factory=list)
    cache_hit: bool = False
