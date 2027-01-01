from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.disaster import MonitoredLocation, RiskAssessment
from app.schemas.locations import LocationsListResponse, MonitoredLocationRead

router = APIRouter(prefix="/locations", tags=["Locations"])


@router.get("", response_model=LocationsListResponse)
def list_monitored_locations(
    region: str | None = Query(default=None),
    include_holdouts: bool = Query(default=True),
    db: Session = Depends(get_db),
) -> LocationsListResponse:
    """List curated global monitoring locations along with their latest saved assessment."""
    stmt = select(MonitoredLocation).where(MonitoredLocation.active.is_(True))
    if region:
        stmt = stmt.where(MonitoredLocation.region == region)
    if not include_holdouts:
        stmt = stmt.where(MonitoredLocation.geo_holdout.is_(False))

    rows = list(db.scalars(stmt.order_by(MonitoredLocation.region, MonitoredLocation.name)).all())

    # Map latest assessment per location_id cleanly in one pass
    recent = db.scalars(
        select(RiskAssessment)
        .where(RiskAssessment.location_id.is_not(None), RiskAssessment.mode == "live_assessment")
        .order_by(desc(RiskAssessment.created_at))
        .limit(200)
    ).all()
    latest_by_loc: dict[str, dict] = {}
    for rec in recent:
        if rec.location_id and rec.location_id not in latest_by_loc:
            latest_by_loc[rec.location_id] = {
                "assessment_id": rec.id,
                "created_at": rec.created_at.isoformat(),
                "composite_risk_score": rec.composite_risk_score,
                "composite_risk_level": rec.composite_risk_level,
                "flood_probability": rec.flood_probability,
                "rainfall_probability": rec.rainfall_probability,
                "heatwave_probability": rec.heatwave_probability,
                "flood_risk_level": rec.flood_risk_level,
                "rainfall_risk_level": rec.rainfall_risk_level,
                "heatwave_risk_level": rec.heatwave_risk_level,
            }

    items = [
        MonitoredLocationRead(
            location_id=r.location_id,
            name=r.name,
            country=r.country,
            region=r.region,
            climate_zone=r.climate_zone,
            latitude=r.latitude,
            longitude=r.longitude,
            elevation_m=r.elevation_m,
            ghcn_station_id=r.ghcn_station_id,
            geo_holdout=r.geo_holdout,
            active=r.active,
            baseline_summary_json=r.baseline_summary_json,
            latest_assessment=latest_by_loc.get(r.location_id),
        )
        for r in rows
    ]
    regions = sorted({r.region for r in rows})
    holdouts = sum(1 for r in rows if r.geo_holdout)
    return LocationsListResponse(
        total_count=len(items),
        geo_train_count=len(items) - holdouts,
        geo_holdout_count=holdouts,
        regions=regions,
        locations=items,
    )


@router.get("/{location_id}", response_model=MonitoredLocationRead)
def get_monitored_location(location_id: str, db: Session = Depends(get_db)) -> MonitoredLocationRead:
    """Return metadata for a single monitored location."""
    row = db.scalar(select(MonitoredLocation).where(MonitoredLocation.location_id == location_id))
    if row is None:
        raise HTTPException(status_code=404, detail=f"Location '{location_id}' not found.")
    return MonitoredLocationRead.model_validate(row)
