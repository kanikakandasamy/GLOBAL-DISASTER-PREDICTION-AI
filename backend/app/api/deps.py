from functools import lru_cache

from fastapi import Depends

from app.services.assessment_service import AssessmentOrchestrator
from app.services.cyclone_service import LiveCycloneService
from app.services.ml_service import MLPredictorService
from app.services.weather_service import LiveWeatherService


@lru_cache
def get_weather_service() -> LiveWeatherService:
    """Return singleton live weather & flood service with TTL cache."""
    return LiveWeatherService()


@lru_cache
def get_cyclone_service() -> LiveCycloneService:
    """Return singleton live cyclone monitoring service with TTL cache."""
    return LiveCycloneService()


@lru_cache
def get_ml_service() -> MLPredictorService:
    """Return singleton ML predictor service loaded from artifacts directory."""
    return MLPredictorService()


def get_assessment_orchestrator(
    weather_service: LiveWeatherService = Depends(get_weather_service),
    ml_service: MLPredictorService = Depends(get_ml_service),
) -> AssessmentOrchestrator:
    """Construct assessment orchestrator bound to FastAPI-injected weather and ML services."""
    return AssessmentOrchestrator(
        weather_service=weather_service,
        ml_service=ml_service,
    )
