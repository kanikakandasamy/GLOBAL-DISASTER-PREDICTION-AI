from fastapi import APIRouter

from app.api.v1 import alerts, cyclones, locations, models, predictions, weather

api_router = APIRouter()
api_router.include_router(locations.router)
api_router.include_router(weather.router)
api_router.include_router(predictions.router)
api_router.include_router(cyclones.router)
api_router.include_router(alerts.router)
api_router.include_router(models.router)
