from typing import Any

from pydantic import BaseModel, ConfigDict


class MonitoredLocationRead(BaseModel):
    """Serialized global monitored station metadata."""

    model_config = ConfigDict(from_attributes=True)

    location_id: str
    name: str
    country: str
    region: str
    climate_zone: str
    latitude: float
    longitude: float
    elevation_m: float | None = None
    ghcn_station_id: str | None = None
    geo_holdout: bool
    active: bool
    baseline_summary_json: dict[str, Any] | None = None
    latest_assessment: dict[str, Any] | None = None


class LocationsListResponse(BaseModel):
    """Response container for monitored global locations."""

    total_count: int
    geo_train_count: int
    geo_holdout_count: int
    regions: list[str]
    locations: list[MonitoredLocationRead]
