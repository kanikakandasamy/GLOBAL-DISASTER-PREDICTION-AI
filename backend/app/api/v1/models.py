from fastapi import APIRouter, Depends

from app.api.deps import get_ml_service
from app.schemas.models import ModelsStatusResponse
from app.services.ml_service import MLPredictorService

router = APIRouter(prefix="/models", tags=["ML Models & Validation"])


@router.get("/status", response_model=ModelsStatusResponse)
def get_models_status(
    ml_service: MLPredictorService = Depends(get_ml_service),
) -> ModelsStatusResponse:
    """Expose trained model benchmarks, splits, geo-holdout scores, and disclosures."""
    ev = ml_service.evaluation_report
    reg = ml_service.registry
    return ModelsStatusResponse(
        models_loaded=ml_service.models_loaded,
        ml_mode="trained_sklearn_models" if ml_service.models_loaded else "prototype_heuristic_fallback",
        generated_at_utc=ev.get("generated_at_utc") or reg.get("generated_at_utc"),
        dataset_summary=ev.get("dataset_summary", reg.get("dataset_summary", {})),
        hazards=ev.get("hazards", {}),
        ghcn_cross_validation=ev.get("ghcn_cross_validation", {}),
        limitations_and_disclosures=ev.get(
            "limitations_and_disclosures",
            [
                "Flood labels are GloFAS discharge percentile + rainfall/soil moisture hydrological proxies, not verified disaster loss databases.",
                "Heatwave labels are experimental climatological persistence thresholds, not official WMO/civil warnings.",
                "Geographic holdouts (6 cities across 6 continents) were excluded from training and model selection to measure spatial generalization.",
            ],
        ),
        attributions={
            "open_meteo": "Historical Weather, Forecast, and Global Flood (GloFAS) data by Open-Meteo.com (CC BY 4.0) via Copernicus C3S ERA5 & CEMS.",
            "noaa_ghcn_daily": "NOAA Global Historical Climatology Network Daily (noaa-ghcn-pds), CC0-1.0.",
            "gdacs": "Tropical Cyclone Bulletins from Global Disaster Alert and Coordination System (GDACS).",
            "nasa_eonet": "Severe Storm Events & Tracks from NASA Earth Observatory Natural Event Tracker (EONET v3).",
        },
    )
