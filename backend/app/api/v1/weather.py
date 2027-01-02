from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_weather_service
from app.api.v1.errors import raise_upstream_http_exception
from app.db.session import get_db
from app.models.disaster import MonitoredLocation
from app.schemas.weather import LiveWeatherResponse
from app.services.weather_service import ExternalAPIError, LiveWeatherService

router = APIRouter(prefix="/weather", tags=["Weather"])


@router.get("/live", response_model=LiveWeatherResponse)
def get_live_weather(
    location_id: str | None = Query(default=None),
    lat: float | None = Query(default=None, ge=-90.0, le=90.0),
    lon: float | None = Query(default=None, ge=-180.0, le=180.0),
    bypass_cache: bool = Query(default=False),
    db: Session = Depends(get_db),
    weather_service: LiveWeatherService = Depends(get_weather_service),
) -> LiveWeatherResponse:
    """Fetch live Open-Meteo Forecast + GloFAS river discharge series for a station or coordinate."""
    loc_name: str | None = None
    if location_id:
        row = db.scalar(select(MonitoredLocation).where(MonitoredLocation.location_id == location_id))
        if row is None:
            raise HTTPException(status_code=404, detail=f"Location '{location_id}' not found.")
        lat = row.latitude
        lon = row.longitude
        loc_name = f"{row.name}, {row.country}"
    elif lat is None or lon is None:
        raise HTTPException(status_code=422, detail="Provide either location_id or both lat and lon.")

    try:
        return weather_service.fetch_live_weather_and_flood(
            latitude=lat,
            longitude=lon,
            location_name=loc_name,
            location_id=location_id,
            bypass_cache=bypass_cache,
        )
    except ExternalAPIError as exc:
        raise_upstream_http_exception(exc)
