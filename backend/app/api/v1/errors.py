import math
from typing import NoReturn

from fastapi import HTTPException

from app.services.weather_service import ExternalAPIError


def raise_upstream_http_exception(exc: ExternalAPIError) -> NoReturn:
    """Translate upstream ExternalAPIError into HTTP 429 (with Retry-After) or HTTP 502."""
    if exc.is_rate_limited:
        headers = None
        if exc.retry_after_seconds is not None and exc.retry_after_seconds > 0:
            headers = {"Retry-After": str(max(1, int(math.ceil(exc.retry_after_seconds))))}
        raise HTTPException(status_code=429, detail=str(exc), headers=headers) from exc
    raise HTTPException(status_code=502, detail=str(exc)) from exc
