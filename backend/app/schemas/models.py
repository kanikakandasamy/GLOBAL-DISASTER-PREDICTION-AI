from typing import Any

from pydantic import BaseModel


class ModelsStatusResponse(BaseModel):
    """Complete model registry, training benchmarks, geo-holdout scores, and disclosures."""

    models_loaded: bool
    ml_mode: str
    generated_at_utc: str | None = None
    dataset_summary: dict[str, Any]
    hazards: dict[str, Any]
    ghcn_cross_validation: dict[str, Any]
    limitations_and_disclosures: list[str]
    attributions: dict[str, str]
