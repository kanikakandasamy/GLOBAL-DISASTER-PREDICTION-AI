from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent
DEFAULT_SQLITE_PATH = BACKEND_DIR / "local_disaster_ew.db"
DEFAULT_ML_ARTIFACTS_DIR = BACKEND_DIR / "app" / "ml_artifacts"


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    APP_NAME: str = "Global Disaster Prediction and Early Warning System"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = True
    API_V1_PREFIX: str = "/api/v1"
    BACKEND_CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173"
    CACHE_TTL_SECONDS: int = 1800
    OPEN_METEO_MIN_REQUEST_INTERVAL_SECONDS: float = 0.25
    OPEN_METEO_MAX_RETRIES: int = 2
    OPEN_METEO_RETRY_BACKOFF_SECONDS: float = 0.5
    OPEN_METEO_MAX_RETRY_WAIT_SECONDS: float = 5.0
    OPEN_METEO_MAX_COOLDOWN_SECONDS: float = 300.0
    OPEN_METEO_BATCH_SIZE: int = 10
    OPEN_METEO_CACHE_COORD_DECIMALS: int = 2

    # Database URL: Supabase PostgreSQL in production, local SQLite fallback when unset
    DATABASE_URL: str = ""

    # External Meteorological & Disaster APIs
    OPEN_METEO_FORECAST_URL: str = "https://api.open-meteo.com/v1"
    OPEN_METEO_FLOOD_URL: str = "https://flood-api.open-meteo.com/v1"
    GDACS_FEED_URL: str = "https://www.gdacs.org/xml/rss.xml"
    NASA_EONET_BASE_URL: str = "https://eonet.gsfc.nasa.gov/api/v3"
    EXTERNAL_API_TIMEOUT_SECONDS: int = 15

    # Trained ML artifacts directory
    ML_ARTIFACTS_DIR: str = str(DEFAULT_ML_ARTIFACTS_DIR)

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origins_list(self) -> list[str]:
        """Return parsed CORS origin list."""
        return [
            origin.strip()
            for origin in self.BACKEND_CORS_ORIGINS.split(",")
            if origin.strip()
        ]

    @property
    def resolved_database_url(self) -> str:
        """Return PostgreSQL URL (normalized for psycopg) or local SQLite fallback."""
        raw = self.DATABASE_URL.strip()
        if not raw:
            return f"sqlite+pysqlite:///{DEFAULT_SQLITE_PATH.as_posix()}"
        if raw.startswith("postgres://"):
            return "postgresql+psycopg://" + raw[len("postgres://") :]
        if raw.startswith("postgresql://"):
            return "postgresql+psycopg://" + raw[len("postgresql://") :]
        return raw

    @property
    def is_postgres(self) -> bool:
        """Return True when configured against a PostgreSQL database."""
        return self.resolved_database_url.startswith("postgresql")

    @property
    def ml_artifacts_path(self) -> Path:
        """Return resolved filesystem path to ML model artifacts."""
        return Path(self.ML_ARTIFACTS_DIR).resolve()


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
