from typing import Any

from pydantic import BaseModel

from app.schemas.common import DataSourceProvenance


class CycloneTrackPoint(BaseModel):
    """Timestamped coordinate along a cyclone / severe storm track."""

    date: str | None = None
    latitude: float
    longitude: float
    magnitude_value: float | None = None
    magnitude_unit: str | None = None


class CycloneEventRead(BaseModel):
    """Normalized tropical cyclone / severe storm entry from GDACS or NASA EONET."""

    event_id: str
    source: str  # GDACS | NASA EONET
    title: str
    category: str
    alert_level: str  # Red | Orange | Green | Advisory
    latitude: float | None = None
    longitude: float | None = None
    published_at: str | None = None
    updated_at: str | None = None
    data_kind: str  # advisory_bulletin | satellite_event_track
    is_observation_vs_forecast: str
    source_url: str | None = None
    description: str | None = None
    severity_summary: str | None = None
    track_points: list[CycloneTrackPoint] = []
    metadata: dict[str, Any] = {}


class CyclonesLiveResponse(BaseModel):
    """Aggregated live tropical cyclone feed status and storm list."""

    retrieved_at_utc: str
    feed_status: str  # live | degraded | unavailable
    active_count: int
    gdacs_count: int
    nasa_eonet_count: int
    feed_notes: list[str]
    events: list[CycloneEventRead]
    sources: list[DataSourceProvenance]
