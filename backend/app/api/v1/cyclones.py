from fastapi import APIRouter, Depends, Query

from app.api.deps import get_cyclone_service
from app.schemas.cyclones import CyclonesLiveResponse
from app.services.cyclone_service import LiveCycloneService

router = APIRouter(prefix="/cyclones", tags=["Cyclone Monitoring"])


@router.get("/live", response_model=CyclonesLiveResponse)
def get_live_cyclones(
    bypass_cache: bool = Query(default=False),
    cyclone_service: LiveCycloneService = Depends(get_cyclone_service),
) -> CyclonesLiveResponse:
    """Return live GDACS tropical cyclone bulletins and NASA EONET severe storm tracks."""
    return cyclone_service.get_live_cyclones(bypass_cache=bypass_cache)
