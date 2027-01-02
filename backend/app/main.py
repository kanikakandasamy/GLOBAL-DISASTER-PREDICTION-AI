from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from app.api.deps import get_ml_service
from app.api.v1.router import api_router
from app.core.config import get_settings
from app.db import session as db_session
from app.schemas.common import HealthResponse
from app.services.alert_service import seed_monitored_locations
from app.services.catalog import load_curated_locations


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize schema, seed monitored locations, and load trained ML models on startup."""
    db_session.init_db()
    locations = load_curated_locations()
    with db_session.SessionLocal() as db:
        seed_monitored_locations(db, locations)
    get_ml_service().load_artifacts()
    yield


def create_application() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()

    application = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        debug=settings.DEBUG,
        openapi_url=f"{settings.API_V1_PREFIX}/openapi.json",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Retry-After"],
    )

    application.include_router(api_router, prefix=settings.API_V1_PREFIX)

    def _build_health() -> HealthResponse:
        db_ok = False
        try:
            with db_session.SessionLocal() as db:
                db.execute(text("SELECT 1"))
            db_ok = True
        except Exception:
            db_ok = False

        ml_svc = get_ml_service()
        return HealthResponse(
            status="ok" if db_ok else "degraded",
            service=settings.APP_NAME,
            version=settings.APP_VERSION,
            environment=settings.ENVIRONMENT,
            database_backend="postgresql" if settings.is_postgres else "sqlite_local_fallback",
            database_connected=db_ok,
            ml_models_loaded=ml_svc.models_loaded,
            ml_mode="trained_sklearn_models" if ml_svc.models_loaded else "prototype_heuristic_fallback",
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
        )

    @application.get("/health", response_model=HealthResponse, tags=["Health"])
    def health_check() -> HealthResponse:
        """System health check endpoint."""
        return _build_health()

    @application.get(f"{settings.API_V1_PREFIX}/health", response_model=HealthResponse, tags=["Health"])
    def health_check_v1() -> HealthResponse:
        """Versioned health check endpoint."""
        return _build_health()

    return application


app = create_application()
