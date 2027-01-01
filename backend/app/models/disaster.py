from datetime import datetime, timezone
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class MonitoredLocation(Base):
    """Curated global monitoring station backed by historical calibration metadata."""

    __tablename__ = "monitored_locations"

    location_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    country: Mapped[str] = mapped_column(String(120), nullable=False)
    region: Mapped[str] = mapped_column(String(80), nullable=False)
    climate_zone: Mapped[str] = mapped_column(String(160), nullable=False)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    elevation_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    ghcn_station_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    geo_holdout: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    baseline_summary_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)


class RiskAssessment(Base):
    """Persisted multi-hazard ML risk assessment record."""

    __tablename__ = "risk_assessments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True, nullable=False)
    location_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("monitored_locations.location_id", ondelete="SET NULL"), nullable=True
    )
    location_name: Mapped[str] = mapped_column(String(160), nullable=False)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    mode: Mapped[str] = mapped_column(String(48), nullable=False)  # live_assessment | scenario_simulation

    flood_probability: Mapped[float] = mapped_column(Float, nullable=False)
    flood_risk_level: Mapped[str] = mapped_column(String(24), nullable=False)
    rainfall_probability: Mapped[float] = mapped_column(Float, nullable=False)
    rainfall_risk_level: Mapped[str] = mapped_column(String(24), nullable=False)
    heatwave_probability: Mapped[float] = mapped_column(Float, nullable=False)
    heatwave_risk_level: Mapped[str] = mapped_column(String(24), nullable=False)
    composite_risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    composite_risk_level: Mapped[str] = mapped_column(String(24), nullable=False)

    model_is_prototype: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    observation_timestamp: Mapped[str | None] = mapped_column(String(64), nullable=True)
    data_sources_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    input_features_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    hazard_details_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    alerts: Mapped[list["AlertEvent"]] = relationship(back_populates="assessment")


class AlertEvent(Base):
    """Early warning alert generated from elevated ML predictions or active cyclones."""

    __tablename__ = "alert_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)
    assessment_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("risk_assessments.id", ondelete="SET NULL"), nullable=True
    )
    location_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    location_name: Mapped[str] = mapped_column(String(160), nullable=False)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)

    hazard_type: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    severity: Mapped[str] = mapped_column(String(24), index=True, nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="active", index=True, nullable=False)
    probability_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    title: Mapped[str] = mapped_column(String(240), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    source_name: Mapped[str] = mapped_column(String(120), nullable=False)
    is_experimental_project_advisory: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    acknowledged_note: Mapped[str | None] = mapped_column(Text, nullable=True)

    assessment: Mapped[RiskAssessment | None] = relationship(back_populates="alerts")


class CycloneSnapshot(Base):
    """Cached historical/live tropical storm records ingested from GDACS & NASA EONET."""

    __tablename__ = "cyclone_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True, nullable=False)
    external_id: Mapped[str] = mapped_column(String(120), index=True, nullable=False)
    source: Mapped[str] = mapped_column(String(32), nullable=False)  # gdacs | nasa_eonet
    title: Mapped[str] = mapped_column(String(240), nullable=False)
    alert_level: Mapped[str] = mapped_column(String(32), nullable=False)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    event_timestamp: Mapped[str | None] = mapped_column(String(64), nullable=True)
    source_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
