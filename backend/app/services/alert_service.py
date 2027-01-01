from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.disaster import AlertEvent, MonitoredLocation, RiskAssessment
from app.schemas.predictions import HazardPredictionDetail


def generate_alerts_for_assessment(
    db: Session,
    assessment: RiskAssessment,
    hazards: list[HazardPredictionDetail],
    is_scenario: bool,
) -> list[AlertEvent]:
    """Create early warning alert records when non-simulation risk reaches High or Critical."""
    if is_scenario:
        return []

    created: list[AlertEvent] = []
    cutoff = datetime.now(timezone.utc) - timedelta(hours=6)

    for detail in hazards:
        if detail.risk_level not in {"High", "Critical"}:
            continue
        severity = "critical" if detail.risk_level == "Critical" else "high"

        # Deduplicate active alerts for the same coordinate/location + hazard within 6h
        existing = db.scalar(
            select(AlertEvent).where(
                AlertEvent.location_name == assessment.location_name,
                AlertEvent.hazard_type == detail.hazard_type,
                AlertEvent.status == "active",
                AlertEvent.created_at >= cutoff,
            )
        )
        if existing is not None:
            existing.probability_score = detail.probability
            existing.severity = severity
            existing.assessment_id = assessment.id
            continue

        hazard_title = detail.hazard_type.replace("_", " ").title()
        alert = AlertEvent(
            assessment_id=assessment.id,
            location_id=assessment.location_id,
            location_name=assessment.location_name,
            latitude=assessment.latitude,
            longitude=assessment.longitude,
            hazard_type=detail.hazard_type,
            severity=severity,
            status="active",
            probability_score=detail.probability,
            title=f"{detail.risk_level} {hazard_title} Advisory — {assessment.location_name}",
            message=(
                f"Automated project assessment estimated {detail.risk_score_pct:.1f}% risk for "
                f"{hazard_title} ({detail.horizon_label}). {detail.label_definition_note}"
            ),
            source_name=f"{detail.model_name} + Open-Meteo",
            is_experimental_project_advisory=True,
        )
        db.add(alert)
        created.append(alert)

    db.flush()
    return created


def seed_monitored_locations(db: Session, locations: list[dict]) -> int:
    """Idempotently populate curated monitored_locations table."""
    existing_ids = set(db.scalars(select(MonitoredLocation.location_id)).all())
    added = 0
    for loc in locations:
        if loc["location_id"] in existing_ids:
            continue
        db.add(
            MonitoredLocation(
                location_id=loc["location_id"],
                name=loc["name"],
                country=loc["country"],
                region=loc["region"],
                climate_zone=loc["climate_zone"],
                latitude=float(loc["latitude"]),
                longitude=float(loc["longitude"]),
                elevation_m=loc.get("elevation_m"),
                ghcn_station_id=loc.get("ghcn_station_id"),
                geo_holdout=bool(loc.get("geo_holdout", False)),
                active=True,
                baseline_summary_json=loc.get("baseline_summary_json"),
            )
        )
        added += 1
    if added > 0:
        db.commit()
    return added


def get_alert_counts(db: Session) -> dict[str, int]:
    """Return active and total alert counts aggregated from database."""
    total = db.scalar(select(func.count(AlertEvent.id))) or 0
    active = db.scalar(select(func.count(AlertEvent.id)).where(AlertEvent.status == "active")) or 0
    critical = (
        db.scalar(
            select(func.count(AlertEvent.id)).where(
                AlertEvent.status == "active", AlertEvent.severity == "critical"
            )
        )
        or 0
    )
    high = (
        db.scalar(
            select(func.count(AlertEvent.id)).where(
                AlertEvent.status == "active", AlertEvent.severity == "high"
            )
        )
        or 0
    )
    return {
        "total_count": int(total),
        "active_count": int(active),
        "critical_active_count": int(critical),
        "high_active_count": int(high),
    }
