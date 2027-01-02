from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import random
from threading import Event, Lock
import time
from typing import Any

import httpx
import numpy as np
import pandas as pd
from cachetools import TTLCache

from app.core.config import Settings, get_settings
from app.schemas.common import DataSourceProvenance
from app.schemas.weather import DailyWeatherFloodPoint, LiveWeatherResponse

FORECAST_DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "apparent_temperature_max",
    "precipitation_sum",
    "precipitation_hours",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
]
FORECAST_HOURLY_VARS = [
    "relative_humidity_2m",
    "pressure_msl",
    "soil_moisture_0_to_1cm",
    "soil_moisture_1_to_3cm",
    "soil_moisture_3_to_9cm",
]
FLOOD_DAILY_VARS = ["river_discharge", "river_discharge_max"]
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class ExternalAPIError(RuntimeError):
    """Raised when an upstream meteorological API request fails or returns invalid data."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
        is_rate_limited: bool = False,
        host: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds
        self.is_rate_limited = is_rate_limited
        self.host = host


@dataclass
class _InflightSlot:
    """Coordination slot for single-flight coalescing of concurrent coordinate fetches."""

    event: Event = field(default_factory=Event)
    result: LiveWeatherResponse | None = None
    error: ExternalAPIError | None = None


@dataclass
class BatchTelemetryResult:
    """Outcome container for multi-station telemetry fetching with partial fault isolation."""

    responses: dict[int, LiveWeatherResponse] = field(default_factory=dict)
    failures: dict[int, ExternalAPIError] = field(default_factory=dict)


class LiveWeatherService:
    """Fetches, deduplicates, paces, and caches Open-Meteo Forecast & GloFAS River Discharge series."""

    def __init__(self, settings: Settings | None = None, client: httpx.Client | None = None) -> None:
        self.settings = settings or get_settings()
        self._injected_client = client
        self._owned_client: httpx.Client | None = None
        self._client_lock = Lock()

        self._cache: TTLCache[tuple[float, float], LiveWeatherResponse] = TTLCache(
            maxsize=256, ttl=max(60, self.settings.CACHE_TTL_SECONDS)
        )
        self._inflight: dict[tuple[float, float], _InflightSlot] = {}
        self._lock = Lock()

        self._rate_lock = Lock()
        self._last_request_at: dict[str, float] = {}
        self._cooldown_until: dict[str, float] = {}
        self._cooldown_retry_after: dict[str, float] = {}
        self._host_min_interval: dict[str, float] = {}

    def close(self) -> None:
        """Close the shared HTTP client if managed internally."""
        with self._client_lock:
            if self._owned_client is not None:
                self._owned_client.close()
                self._owned_client = None

    def _get_client(self) -> httpx.Client:
        """Return injected test client or lazily initialize a shared pooled httpx.Client."""
        if self._injected_client is not None:
            return self._injected_client
        with self._client_lock:
            if self._owned_client is None:
                self._owned_client = httpx.Client(
                    timeout=self.settings.EXTERNAL_API_TIMEOUT_SECONDS,
                    follow_redirects=True,
                    limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
                )
            return self._owned_client

    def _cache_key(self, latitude: float, longitude: float) -> tuple[float, float]:
        """Quantize coordinates onto a ~1.1 km spatial cache grid so nearby clicks coalesce."""
        decimals = max(0, min(4, int(self.settings.OPEN_METEO_CACHE_COORD_DECIMALS)))
        return (round(float(latitude), decimals) + 0.0, round(float(longitude), decimals) + 0.0)

    @staticmethod
    def _display_name(latitude: float, longitude: float, location_name: str | None) -> str:
        return location_name or f"Coordinate ({latitude:.2f}, {longitude:.2f})"

    @staticmethod
    def _clone_for_target(
        cached: LiveWeatherResponse,
        *,
        location_id: str | None,
        location_name: str,
        cache_hit: bool,
    ) -> LiveWeatherResponse:
        return cached.model_copy(
            update={
                "location_id": location_id,
                "location_name": location_name,
                "cache_hit": cache_hit,
            }
        )

    @staticmethod
    def _parse_retry_after_seconds(headers: httpx.Headers) -> float | None:
        """Parse RFC 9110 Retry-After (seconds or HTTP-date) and Open-Meteo rate-limit reset headers."""
        raw = headers.get("retry-after")
        if raw:
            cleaned = raw.strip()
            try:
                return round(max(0.0, float(cleaned)), 2)
            except ValueError:
                try:
                    dt = parsedate_to_datetime(cleaned)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    delta = (dt.astimezone(timezone.utc) - datetime.now(timezone.utc)).total_seconds()
                    return round(max(0.0, delta), 2)
                except (TypeError, ValueError):
                    pass

        rem_raw = headers.get("x-ratelimit-remaining")
        reset_raw = headers.get("x-ratelimit-reset")
        if rem_raw is not None and reset_raw is not None:
            try:
                if float(rem_raw) <= 0.0:
                    delta = float(reset_raw) - time.time()
                    if 0.0 < delta <= 86400.0:
                        return round(delta, 2)
            except ValueError:
                pass
        return None

    def _set_cooldown(self, host: str, retry_after: float) -> float:
        """Record a bounded host cooldown so subsequent calls fail fast instead of retry-spamming."""
        capped = min(max(1.0, float(retry_after)), max(1.0, float(self.settings.OPEN_METEO_MAX_COOLDOWN_SECONDS)))
        with self._rate_lock:
            now = time.monotonic()
            until = now + capped
            if until > self._cooldown_until.get(host, 0.0):
                self._cooldown_until[host] = until
                self._cooldown_retry_after[host] = capped
        return round(capped, 1)

    def _wait_for_rate_slot(self, host: str) -> None:
        """Enforce host cooldown and inter-request pacing without holding the lock across sleep."""
        while True:
            with self._rate_lock:
                now = time.monotonic()
                cooldown_until = self._cooldown_until.get(host, 0.0)
                if now < cooldown_until:
                    rem = round(max(1.0, cooldown_until - now), 1)
                    raise ExternalAPIError(
                        f"Open-Meteo host {host} is in rate-limit cooldown for ~{rem}s.",
                        status_code=429,
                        retry_after_seconds=rem,
                        is_rate_limited=True,
                        host=host,
                    )
                min_gap = max(
                    0.0,
                    self._host_min_interval.get(host, self.settings.OPEN_METEO_MIN_REQUEST_INTERVAL_SECONDS),
                )
                last_at = self._last_request_at.get(host)
                scheduled = max(now, last_at + min_gap) if last_at is not None else now
                self._last_request_at[host] = scheduled
                wait_s = scheduled - now

            if wait_s <= 0.0:
                return
            time.sleep(wait_s)
            with self._rate_lock:
                cooldown_until = self._cooldown_until.get(host, 0.0)
                now = time.monotonic()
                if now < cooldown_until:
                    rem = round(max(1.0, cooldown_until - now), 1)
                    raise ExternalAPIError(
                        f"Open-Meteo host {host} entered rate-limit cooldown during pacing (~{rem}s).",
                        status_code=429,
                        retry_after_seconds=rem,
                        is_rate_limited=True,
                        host=host,
                    )
            return

    def _adapt_pacing_from_headers(self, host: str, headers: httpx.Headers) -> None:
        """Slow outbound request cadence if Open-Meteo reports low remaining window budget."""
        rem_raw = headers.get("x-ratelimit-remaining")
        if rem_raw is None:
            return
        try:
            rem = float(rem_raw)
        except ValueError:
            return
        base = max(0.0, self.settings.OPEN_METEO_MIN_REQUEST_INTERVAL_SECONDS)
        with self._rate_lock:
            if rem < 15.0:
                self._host_min_interval[host] = max(base, 1.0)
            elif rem > 100.0:
                self._host_min_interval[host] = base

    def _get_json(self, url: str, params: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
        """Perform HTTP GET request with pacing, cooldown guard, Retry-After handling, and bounded backoff."""
        client = self._get_client()
        host = httpx.URL(url).host or "open-meteo"
        max_retries = max(0, int(self.settings.OPEN_METEO_MAX_RETRIES))
        base_backoff = max(0.0, float(self.settings.OPEN_METEO_RETRY_BACKOFF_SECONDS))
        max_wait = max(0.0, float(self.settings.OPEN_METEO_MAX_RETRY_WAIT_SECONDS))

        last_exc: ExternalAPIError | None = None
        for attempt in range(max_retries + 1):
            self._wait_for_rate_slot(host)
            try:
                resp = client.get(url, params=params)
            except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                last_exc = ExternalAPIError(
                    f"Upstream network error for {url}: {exc}",
                    status_code=503,
                    host=host,
                )
                if attempt < max_retries:
                    delay = min(max_wait, base_backoff * (2**attempt) + random.uniform(0.02, 0.15))
                    if delay > 0:
                        time.sleep(delay)
                    continue
                raise last_exc from exc
            except httpx.HTTPError as exc:
                raise ExternalAPIError(f"Upstream HTTP error for {url}: {exc}", status_code=502, host=host) from exc

            self._adapt_pacing_from_headers(host, resp.headers)

            # Handle HTTP 429 Too Many Requests respectfully with Retry-After and cooldown circuit breaker
            if resp.status_code == 429:
                retry_after = self._parse_retry_after_seconds(resp.headers)
                if retry_after is not None and retry_after > max_wait:
                    capped = self._set_cooldown(host, retry_after)
                    raise ExternalAPIError(
                        f"Open-Meteo rate limit (HTTP 429) on {host}; Retry-After={retry_after}s exceeds "
                        f"interactive wait budget ({max_wait}s). Cooldown active for {capped}s.",
                        status_code=429,
                        retry_after_seconds=retry_after,
                        is_rate_limited=True,
                        host=host,
                    )
                if attempt < max_retries:
                    delay = (
                        retry_after
                        if retry_after is not None
                        else base_backoff * (2**attempt) + random.uniform(0.05, 0.2)
                    )
                    bounded_delay = min(max_wait, max(0.0, delay))
                    if bounded_delay > 0:
                        time.sleep(bounded_delay)
                    continue

                cooldown_hint = retry_after if retry_after is not None else 60.0
                capped = self._set_cooldown(host, cooldown_hint)
                raise ExternalAPIError(
                    f"Open-Meteo rate limit (HTTP 429) persisted on {host} after {max_retries + 1} attempts. "
                    f"Cooldown active for {capped}s.",
                    status_code=429,
                    retry_after_seconds=retry_after or capped,
                    is_rate_limited=True,
                    host=host,
                )

            if resp.status_code in RETRYABLE_STATUS_CODES:
                last_exc = ExternalAPIError(
                    f"Upstream HTTP {resp.status_code} for {url}",
                    status_code=resp.status_code,
                    host=host,
                )
                if attempt < max_retries:
                    delay = min(max_wait, base_backoff * (2**attempt) + random.uniform(0.02, 0.15))
                    if delay > 0:
                        time.sleep(delay)
                    continue
                raise last_exc

            if resp.is_error:
                raise ExternalAPIError(
                    f"Upstream request rejected ({resp.status_code}) for {url}: {resp.text[:200]}",
                    status_code=resp.status_code,
                    host=host,
                )

            try:
                payload = resp.json()
            except ValueError as exc:
                raise ExternalAPIError(
                    f"Invalid JSON payload received from {url}",
                    status_code=502,
                    host=host,
                ) from exc

            if isinstance(payload, dict) and payload.get("error"):
                reason = str(payload.get("reason", payload))
                lowered = reason.lower()
                if "limit" in lowered or "too many" in lowered or "rate" in lowered:
                    retry_after = self._parse_retry_after_seconds(resp.headers) or 60.0
                    capped = self._set_cooldown(host, retry_after)
                    raise ExternalAPIError(
                        f"Open-Meteo API limit reached on {host}: {reason} (cooldown {capped}s).",
                        status_code=429,
                        retry_after_seconds=retry_after,
                        is_rate_limited=True,
                        host=host,
                    )
                raise ExternalAPIError(f"Open-Meteo returned API error: {reason}", status_code=400, host=host)

            return payload

        raise last_exc or ExternalAPIError(f"Upstream request failed for {url}", status_code=502, host=host)

    @staticmethod
    def _build_daily_weather_df(payload: dict[str, Any]) -> pd.DataFrame:
        """Aggregate Open-Meteo Forecast daily & hourly arrays into clean daily frame."""
        daily_raw = pd.DataFrame(payload.get("daily", {}))
        if daily_raw.empty or "time" not in daily_raw.columns:
            raise ExternalAPIError("Open-Meteo forecast payload missing daily time series.")
        daily_raw["date"] = pd.to_datetime(daily_raw["time"])

        hourly_raw = pd.DataFrame(payload.get("hourly", {}))
        if hourly_raw.empty or "time" not in hourly_raw.columns:
            raise ExternalAPIError("Open-Meteo forecast payload missing hourly time series.")
        hourly_raw["date"] = pd.to_datetime(hourly_raw["time"]).dt.normalize()

        # Approximate ERA5 0-7 cm top-layer soil moisture via depth-weighted Forecast layers (0-1, 1-3, 3-9 cm)
        s01 = pd.to_numeric(hourly_raw.get("soil_moisture_0_to_1cm"), errors="coerce")
        s13 = pd.to_numeric(hourly_raw.get("soil_moisture_1_to_3cm"), errors="coerce")
        s39 = pd.to_numeric(hourly_raw.get("soil_moisture_3_to_9cm"), errors="coerce")
        weighted_sm = (1.0 * s01 + 2.0 * s13 + 4.0 * s39) / 7.0
        hourly_raw["soil_moisture_0_7cm"] = weighted_sm.where(s01.notna() & s13.notna() & s39.notna(), np.nan)

        hourly_agg = (
            hourly_raw.groupby("date", as_index=False)
            .agg(
                rh_mean_pct=("relative_humidity_2m", "mean"),
                rh_min_pct=("relative_humidity_2m", "min"),
                pressure_msl_mean_hpa=("pressure_msl", "mean"),
                pressure_msl_min_hpa=("pressure_msl", "min"),
                soil_moisture_0_7cm_mean=("soil_moisture_0_7cm", "mean"),
                soil_moisture_0_7cm_max=("soil_moisture_0_7cm", "max"),
            )
            .reset_index(drop=True)
        )
        merged = pd.merge(daily_raw.drop(columns=["time"]), hourly_agg, on="date", how="left")
        return merged.sort_values("date").reset_index(drop=True)

    @staticmethod
    def _build_daily_flood_df(payload: dict[str, Any] | None) -> pd.DataFrame:
        """Parse Open-Meteo Flood GloFAS daily river discharge series."""
        if not payload:
            return pd.DataFrame(columns=["date", "river_discharge_m3s", "river_discharge_max_m3s"])
        daily_raw = pd.DataFrame(payload.get("daily", {}))
        if daily_raw.empty or "time" not in daily_raw.columns:
            return pd.DataFrame(columns=["date", "river_discharge_m3s", "river_discharge_max_m3s"])
        daily_raw["date"] = pd.to_datetime(daily_raw["time"])
        return (
            daily_raw.drop(columns=["time"])
            .rename(
                columns={
                    "river_discharge": "river_discharge_m3s",
                    "river_discharge_mean": "river_discharge_mean_m3s",
                    "river_discharge_max": "river_discharge_max_m3s",
                }
            )
            .sort_values("date")
            .reset_index(drop=True)
        )

    def _assemble_live_response(
        self,
        *,
        w_payload: dict[str, Any],
        f_payload: dict[str, Any] | None,
        latitude: float,
        longitude: float,
        location_name: str | None,
        location_id: str | None,
        forecast_url: str,
        flood_url: str,
        retrieved_at: datetime,
        flood_error_note: str | None = None,
    ) -> LiveWeatherResponse:
        """Assemble normalized LiveWeatherResponse from Forecast + optional GloFAS Flood payloads."""
        if isinstance(w_payload, dict) and w_payload.get("error"):
            raise ExternalAPIError(f"Open-Meteo forecast error: {w_payload.get('reason', w_payload)}", status_code=400)

        today_utc = pd.Timestamp(retrieved_at.date())
        w_df = self._build_daily_weather_df(w_payload)
        flood_available = f_payload is not None and not (isinstance(f_payload, dict) and f_payload.get("error"))
        if isinstance(f_payload, dict) and f_payload.get("error") and not flood_error_note:
            flood_error_note = str(f_payload.get("reason", f_payload))
            f_payload = None

        f_df = self._build_daily_flood_df(f_payload)
        if not f_df.empty:
            combined = pd.merge(w_df, f_df, on="date", how="left").sort_values("date").reset_index(drop=True)
        else:
            combined = w_df.sort_values("date").reset_index(drop=True)
            combined["river_discharge_m3s"] = np.nan
            combined["river_discharge_max_m3s"] = np.nan

        # Rolling & lag telemetry computed directly on chronological series
        combined["precip_3d_sum_mm"] = combined["precipitation_sum"].rolling(3, min_periods=1).sum()
        combined["precip_7d_sum_mm"] = combined["precipitation_sum"].rolling(7, min_periods=1).sum()
        combined["precip_14d_sum_mm"] = combined["precipitation_sum"].rolling(14, min_periods=1).sum()
        combined["temp_max_3d_mean_c"] = combined["temperature_2m_max"].rolling(3, min_periods=1).mean()
        combined["pressure_drop_24h_hpa"] = combined["pressure_msl_mean_hpa"] - combined["pressure_msl_mean_hpa"].shift(1)
        combined["river_discharge_3d_mean_m3s"] = combined["river_discharge_m3s"].rolling(3, min_periods=1).mean()
        combined["river_discharge_change_1d_m3s"] = combined["river_discharge_m3s"].diff(1)

        f_past = f_df.loc[f_df["date"] <= today_utc, "river_discharge_m3s"].dropna() if not f_df.empty else pd.Series(dtype=float)
        if flood_available:
            recent_median_q: float | None = round(float(f_past.median()), 4) if len(f_past) > 0 else 0.0
        else:
            recent_median_q = None

        combined["series_kind"] = np.where(combined["date"] <= today_utc, "observed_recent", "forecast_7d")
        past_rows = combined[combined["date"] <= today_utc]
        ref_row = past_rows.iloc[-1] if not past_rows.empty else combined.iloc[0]

        def _val(v: Any) -> float | None:
            return None if pd.isna(v) else round(float(v), 4)

        latest_observed = {
            "date": ref_row["date"].strftime("%Y-%m-%d"),
            "temp_max_c": _val(ref_row.get("temperature_2m_max")),
            "temp_min_c": _val(ref_row.get("temperature_2m_min")),
            "apparent_temp_max_c": _val(ref_row.get("apparent_temperature_max")),
            "temp_max_3d_mean_c": _val(ref_row.get("temp_max_3d_mean_c")),
            "precip_1d_mm": _val(ref_row.get("precipitation_sum")),
            "precip_3d_sum_mm": _val(ref_row.get("precip_3d_sum_mm")),
            "precip_7d_sum_mm": _val(ref_row.get("precip_7d_sum_mm")),
            "precip_14d_sum_mm": _val(ref_row.get("precip_14d_sum_mm")),
            "precipitation_hours": _val(ref_row.get("precipitation_hours")),
            "wind_speed_max_kmh": _val(ref_row.get("wind_speed_10m_max")),
            "wind_gusts_max_kmh": _val(ref_row.get("wind_gusts_10m_max")),
            "rh_mean_pct": _val(ref_row.get("rh_mean_pct")),
            "rh_min_pct": _val(ref_row.get("rh_min_pct")),
            "pressure_msl_mean_hpa": _val(ref_row.get("pressure_msl_mean_hpa")),
            "pressure_msl_min_hpa": _val(ref_row.get("pressure_msl_min_hpa")),
            "pressure_drop_24h_hpa": _val(ref_row.get("pressure_drop_24h_hpa")),
            "soil_moisture_0_7cm_mean": _val(ref_row.get("soil_moisture_0_7cm_mean")),
            "soil_moisture_0_7cm_max": _val(ref_row.get("soil_moisture_0_7cm_max")),
            "river_discharge_m3s": _val(ref_row.get("river_discharge_m3s")),
            "river_discharge_max_m3s": _val(ref_row.get("river_discharge_max_m3s")),
            "river_discharge_3d_mean_m3s": _val(ref_row.get("river_discharge_3d_mean_m3s")),
            "river_discharge_change_1d_m3s": _val(ref_row.get("river_discharge_change_1d_m3s")),
            "recent_30d_median_discharge_m3s": recent_median_q,
            "elevation_m": _val(w_payload.get("elevation")),
            "month": int(ref_row["date"].month),
            "day_of_year": int(ref_row["date"].dayofyear),
            "recent_hot_days_series": [
                {
                    "date": r["date"].strftime("%Y-%m-%d"),
                    "tmax": _val(r.get("temperature_2m_max")),
                    "tmin": _val(r.get("temperature_2m_min")),
                }
                for _, r in past_rows.tail(14).iterrows()
            ],
        }

        daily_points = [
            DailyWeatherFloodPoint(
                date=row["date"].strftime("%Y-%m-%d"),
                series_kind=str(row["series_kind"]),
                temperature_2m_max=_val(row.get("temperature_2m_max")),
                temperature_2m_min=_val(row.get("temperature_2m_min")),
                apparent_temperature_max=_val(row.get("apparent_temperature_max")),
                precipitation_sum=_val(row.get("precipitation_sum")),
                precipitation_hours=_val(row.get("precipitation_hours")),
                wind_speed_10m_max=_val(row.get("wind_speed_10m_max")),
                wind_gusts_10m_max=_val(row.get("wind_gusts_10m_max")),
                rh_mean_pct=_val(row.get("rh_mean_pct")),
                rh_min_pct=_val(row.get("rh_min_pct")),
                pressure_msl_mean_hpa=_val(row.get("pressure_msl_mean_hpa")),
                pressure_msl_min_hpa=_val(row.get("pressure_msl_min_hpa")),
                soil_moisture_0_7cm_mean=_val(row.get("soil_moisture_0_7cm_mean")),
                soil_moisture_0_7cm_max=_val(row.get("soil_moisture_0_7cm_max")),
                river_discharge_m3s=_val(row.get("river_discharge_m3s")),
            )
            for _, row in combined.iterrows()
        ]

        past_count = int((combined["series_kind"] == "observed_recent").sum())
        fc_count = int((combined["series_kind"] == "forecast_7d").sum())
        display_name = self._display_name(latitude, longitude, location_name)
        ts_iso = retrieved_at.isoformat()

        warnings: list[str] = []
        flood_note = "Past 30 days modeled river discharge + 7-day GloFAS hydrological forecast."
        if not flood_available:
            reason_text = flood_error_note or "Upstream GloFAS Flood endpoint unavailable."
            warnings.append(f"GloFAS flood telemetry unavailable ({reason_text}); discharge metrics left null (not fabricated).")
            flood_note = f"Upstream GloFAS feed unavailable ({reason_text}); river discharge omitted (not fabricated)."

        return LiveWeatherResponse(
            location_id=location_id,
            location_name=display_name,
            latitude=float(w_payload.get("latitude", latitude)),
            longitude=float(w_payload.get("longitude", longitude)),
            elevation_m=_val(w_payload.get("elevation")),
            timezone=str(w_payload.get("timezone", "UTC")),
            reference_date_utc=str(latest_observed["date"]),
            retrieved_at_utc=ts_iso,
            past_days_count=past_count,
            forecast_days_count=fc_count,
            latest_observed=latest_observed,
            daily_series=daily_points,
            sources=[
                DataSourceProvenance(
                    source_name="Open-Meteo Weather Forecast API",
                    endpoint=forecast_url,
                    retrieved_at_utc=ts_iso,
                    data_kind="model_forecast",
                    freshness_note="Past 14 days recent model analysis + 7-day forecast in UTC; depth-weighted 0-7 cm soil moisture.",
                    attribution="Weather data by Open-Meteo.com (CC BY 4.0).",
                ),
                DataSourceProvenance(
                    source_name="Open-Meteo Global Flood API (CEMS GloFAS)",
                    endpoint=flood_url,
                    retrieved_at_utc=ts_iso,
                    data_kind="model_forecast",
                    freshness_note=flood_note,
                    attribution="River discharge by Copernicus EMS GloFAS via Open-Meteo Flood API (CC BY 4.0).",
                ),
            ],
            flood_telemetry_available=flood_available,
            telemetry_warnings=warnings,
            cache_hit=False,
        )

    def _endpoints(self) -> tuple[str, str]:
        return (
            f"{self.settings.OPEN_METEO_FORECAST_URL.rstrip('/')}/forecast",
            f"{self.settings.OPEN_METEO_FLOOD_URL.rstrip('/')}/flood",
        )

    def _forecast_params(self, latitudes: str | float, longitudes: str | float) -> dict[str, Any]:
        return {
            "latitude": latitudes,
            "longitude": longitudes,
            "daily": ",".join(FORECAST_DAILY_VARS),
            "hourly": ",".join(FORECAST_HOURLY_VARS),
            "past_days": 14,
            "forecast_days": 7,
            "timezone": "UTC",
        }

    def _flood_params(self, latitudes: str | float, longitudes: str | float) -> dict[str, Any]:
        return {
            "latitude": latitudes,
            "longitude": longitudes,
            "daily": ",".join(FLOOD_DAILY_VARS),
            "past_days": 30,
            "forecast_days": 7,
        }

    @staticmethod
    def _normalize_batch_payload(
        payload: dict[str, Any] | list[dict[str, Any]],
        expected_len: int,
    ) -> list[dict[str, Any]]:
        """Normalize single-coordinate dict or multi-coordinate list responses from Open-Meteo."""
        if isinstance(payload, list):
            if len(payload) != expected_len:
                raise ExternalAPIError(
                    f"Open-Meteo batch response count mismatch: expected {expected_len}, got {len(payload)}",
                    status_code=502,
                )
            return payload
        if expected_len == 1 and isinstance(payload, dict):
            return [payload]
        raise ExternalAPIError(
            f"Unexpected Open-Meteo batch response format for {expected_len} coordinates.",
            status_code=502,
        )

    def _fetch_single_uncached(
        self,
        *,
        latitude: float,
        longitude: float,
        location_name: str | None,
        location_id: str | None,
    ) -> LiveWeatherResponse:
        """Fetch live Open-Meteo Forecast + optional Flood payload for a single coordinate."""
        forecast_url, flood_url = self._endpoints()
        retrieved_at = datetime.now(timezone.utc)

        w_raw = self._get_json(forecast_url, self._forecast_params(round(latitude, 4), round(longitude, 4)))
        w_payload = w_raw[0] if isinstance(w_raw, list) and w_raw else w_raw
        if not isinstance(w_payload, dict):
            raise ExternalAPIError("Open-Meteo forecast returned invalid payload structure.", status_code=502)

        f_payload: dict[str, Any] | None = None
        flood_error_note: str | None = None
        try:
            f_raw = self._get_json(flood_url, self._flood_params(round(latitude, 4), round(longitude, 4)))
            candidate = f_raw[0] if isinstance(f_raw, list) and f_raw else f_raw
            if isinstance(candidate, dict):
                f_payload = candidate
        except ExternalAPIError as exc:
            flood_error_note = str(exc)

        return self._assemble_live_response(
            w_payload=w_payload,
            f_payload=f_payload,
            latitude=latitude,
            longitude=longitude,
            location_name=location_name,
            location_id=location_id,
            forecast_url=forecast_url,
            flood_url=flood_url,
            retrieved_at=retrieved_at,
            flood_error_note=flood_error_note,
        )

    def fetch_live_weather_and_flood(
        self,
        latitude: float,
        longitude: float,
        location_name: str | None = None,
        location_id: str | None = None,
        bypass_cache: bool = False,
    ) -> LiveWeatherResponse:
        """Fetch past 14-30d observations + 7-day forecast weather and GloFAS discharge with dedup & cache."""
        cache_key = self._cache_key(latitude, longitude)
        display_name = self._display_name(latitude, longitude, location_name)
        slot: _InflightSlot | None = None
        is_owner = False

        while True:
            with self._lock:
                if not bypass_cache:
                    cached = self._cache.get(cache_key)
                    if cached is not None:
                        return self._clone_for_target(
                            cached,
                            location_id=location_id,
                            location_name=display_name,
                            cache_hit=True,
                        )
                existing_slot = self._inflight.get(cache_key)
                if existing_slot is None:
                    slot = _InflightSlot()
                    self._inflight[cache_key] = slot
                    is_owner = True
                    break
            # Coalesce onto active in-flight fetch outside the lock
            existing_slot.event.wait()
            if existing_slot.error is not None:
                raise existing_slot.error
            if existing_slot.result is not None and not bypass_cache:
                return self._clone_for_target(
                    existing_slot.result,
                    location_id=location_id,
                    location_name=display_name,
                    cache_hit=True,
                )
            # Concurrent owner exited cleanly without cacheable result or bypass_cache requested: loop to re-check/re-acquire

        assert is_owner and slot is not None
        try:
            result = self._fetch_single_uncached(
                latitude=latitude,
                longitude=longitude,
                location_name=display_name,
                location_id=location_id,
            )
            slot.result = result
            if result.flood_telemetry_available:
                with self._lock:
                    self._cache[cache_key] = result
            return result
        except ExternalAPIError as exc:
            slot.error = exc
            raise
        except Exception as exc:  # pragma: no cover - defensive conversion
            err = ExternalAPIError(f"Unexpected telemetry failure: {exc}", status_code=502)
            slot.error = err
            raise err from exc
        finally:
            with self._lock:
                if slot.result is None and slot.error is None:
                    slot.error = ExternalAPIError("Telemetry request aborted before completion.", status_code=502)
                if self._inflight.get(cache_key) is slot:
                    self._inflight.pop(cache_key, None)
            slot.event.set()

    def _record_batch_slot_success(
        self,
        outcome: BatchTelemetryResult,
        key: tuple[float, float],
        target_list: list[tuple[int, dict[str, Any]]],
        slot: _InflightSlot,
        res: LiveWeatherResponse,
    ) -> None:
        """Finalize a succeeded batch item across its single-flight slot, cache, and caller targets."""
        slot.result = res
        if res.flood_telemetry_available:
            with self._lock:
                self._cache[key] = res
        lead_idx = target_list[0][0]
        for idx, tgt in target_list:
            name = self._display_name(
                float(tgt["latitude"]), float(tgt["longitude"]), tgt.get("location_name")
            )
            outcome.responses[idx] = (
                res
                if idx == lead_idx
                else self._clone_for_target(
                    res,
                    location_id=tgt.get("location_id"),
                    location_name=name,
                    cache_hit=True,
                )
            )

    @staticmethod
    def _record_batch_slot_error(
        outcome: BatchTelemetryResult,
        target_list: list[tuple[int, dict[str, Any]]],
        slot: _InflightSlot,
        exc: Exception,
    ) -> ExternalAPIError:
        """Convert any per-station batch failure into ExternalAPIError(502) unless already typed."""
        err = (
            exc
            if isinstance(exc, ExternalAPIError)
            else ExternalAPIError(f"Unexpected upstream response failure: {exc}", status_code=502)
        )
        slot.error = err
        for idx, _ in target_list:
            outcome.failures[idx] = err
        return err

    def fetch_batch_weather_and_flood(
        self,
        targets: list[dict[str, Any]],
        bypass_cache: bool = False,
    ) -> BatchTelemetryResult:
        """Fetch live telemetry across many stations via cache, dedup, and sequential multi-coordinate batches."""
        outcome = BatchTelemetryResult()
        if not targets:
            return outcome

        pending_by_key: dict[tuple[float, float], list[tuple[int, dict[str, Any]]]] = {}
        wait_slots: list[tuple[int, dict[str, Any], tuple[float, float], _InflightSlot]] = []

        with self._lock:
            for idx, target in enumerate(targets):
                lat = float(target["latitude"])
                lon = float(target["longitude"])
                key = self._cache_key(lat, lon)
                name = self._display_name(lat, lon, target.get("location_name"))
                loc_id = target.get("location_id")

                if not bypass_cache:
                    cached = self._cache.get(key)
                    if cached is not None:
                        outcome.responses[idx] = self._clone_for_target(
                            cached, location_id=loc_id, location_name=name, cache_hit=True
                        )
                        continue

                active_slot = self._inflight.get(key)
                if active_slot is not None:
                    wait_slots.append((idx, target, key, active_slot))
                else:
                    pending_by_key.setdefault(key, []).append((idx, target))

        # Wait outside lock for any keys already being fetched elsewhere
        for idx, target, _key, slot in wait_slots:
            slot.event.wait()
            lat = float(target["latitude"])
            lon = float(target["longitude"])
            name = self._display_name(lat, lon, target.get("location_name"))
            loc_id = target.get("location_id")
            if slot.error is not None:
                outcome.failures[idx] = slot.error
            elif slot.result is not None:
                outcome.responses[idx] = self._clone_for_target(
                    slot.result, location_id=loc_id, location_name=name, cache_hit=True
                )

        if not pending_by_key:
            return outcome

        # Register single-flight slots for all uncached unique keys this batch call now owns
        owned_slots: dict[tuple[float, float], _InflightSlot] = {}
        with self._lock:
            requeued_wait: list[tuple[tuple[float, float], _InflightSlot]] = []
            for key in list(pending_by_key.keys()):
                if not bypass_cache:
                    cached = self._cache.get(key)
                    if cached is not None:
                        for idx, target in pending_by_key.pop(key):
                            name = self._display_name(float(target["latitude"]), float(target["longitude"]), target.get("location_name"))
                            outcome.responses[idx] = self._clone_for_target(
                                cached, location_id=target.get("location_id"), location_name=name, cache_hit=True
                            )
                        continue
                active = self._inflight.get(key)
                if active is not None:
                    requeued_wait.append((key, active))
                else:
                    slot = _InflightSlot()
                    self._inflight[key] = slot
                    owned_slots[key] = slot

        for key, active in requeued_wait:
            active.event.wait()
            for idx, target in pending_by_key.pop(key, []):
                name = self._display_name(float(target["latitude"]), float(target["longitude"]), target.get("location_name"))
                if active.error is not None:
                    outcome.failures[idx] = active.error
                elif active.result is not None:
                    outcome.responses[idx] = self._clone_for_target(
                        active.result, location_id=target.get("location_id"), location_name=name, cache_hit=True
                    )

        unique_items = list(pending_by_key.items())
        chunk_size = max(1, min(15, int(self.settings.OPEN_METEO_BATCH_SIZE)))
        forecast_url, flood_url = self._endpoints()

        try:
            rate_limit_halted_exc: ExternalAPIError | None = None
            for start in range(0, len(unique_items), chunk_size):
                chunk = unique_items[start : start + chunk_size]
                if rate_limit_halted_exc is not None:
                    for key, target_list in chunk:
                        slot = owned_slots[key]
                        slot.error = rate_limit_halted_exc
                        for idx, _ in target_list:
                            outcome.failures[idx] = rate_limit_halted_exc
                    continue

                rep_targets = [target_list[0][1] for _key, target_list in chunk]
                lats_param = ",".join(f"{float(t['latitude']):.4f}" for t in rep_targets)
                lons_param = ",".join(f"{float(t['longitude']):.4f}" for t in rep_targets)
                retrieved_at = datetime.now(timezone.utc)

                w_items: list[dict[str, Any]] | None = None
                try:
                    w_raw = self._get_json(forecast_url, self._forecast_params(lats_param, lons_param))
                    w_items = self._normalize_batch_payload(w_raw, len(chunk))
                except ExternalAPIError as chunk_exc:
                    if chunk_exc.is_rate_limited:
                        rate_limit_halted_exc = chunk_exc
                        for key, target_list in chunk:
                            owned_slots[key].error = chunk_exc
                            for idx, _ in target_list:
                                outcome.failures[idx] = chunk_exc
                        continue
                    # Non-rate-limit chunk failure: fall back to isolated single-coordinate fetches
                    for key, target_list in chunk:
                        _lead_idx, lead_target = target_list[0]
                        slot = owned_slots[key]
                        try:
                            res = self._fetch_single_uncached(
                                latitude=float(lead_target["latitude"]),
                                longitude=float(lead_target["longitude"]),
                                location_name=lead_target.get("location_name"),
                                location_id=lead_target.get("location_id"),
                            )
                            self._record_batch_slot_success(outcome, key, target_list, slot, res)
                        except Exception as single_exc:
                            err = self._record_batch_slot_error(outcome, target_list, slot, single_exc)
                            if err.is_rate_limited:
                                rate_limit_halted_exc = err
                    continue

                f_items: list[dict[str, Any] | None] = [None] * len(chunk)
                flood_error_note: str | None = None
                try:
                    f_raw = self._get_json(flood_url, self._flood_params(lats_param, lons_param))
                    f_items = list(self._normalize_batch_payload(f_raw, len(chunk)))
                except ExternalAPIError as flood_exc:
                    flood_error_note = str(flood_exc)

                for pos, (key, target_list) in enumerate(chunk):
                    _lead_idx, lead_target = target_list[0]
                    slot = owned_slots[key]
                    try:
                        res = self._assemble_live_response(
                            w_payload=w_items[pos],
                            f_payload=f_items[pos],
                            latitude=float(lead_target["latitude"]),
                            longitude=float(lead_target["longitude"]),
                            location_name=lead_target.get("location_name"),
                            location_id=lead_target.get("location_id"),
                            forecast_url=forecast_url,
                            flood_url=flood_url,
                            retrieved_at=retrieved_at,
                            flood_error_note=flood_error_note,
                        )
                        self._record_batch_slot_success(outcome, key, target_list, slot, res)
                    except Exception as item_exc:
                        self._record_batch_slot_error(outcome, target_list, slot, item_exc)
        finally:
            with self._lock:
                for key, slot in owned_slots.items():
                    if slot.result is None and slot.error is None:
                        fallback_err = ExternalAPIError(
                            "Telemetry batch request failed before resolving station data.",
                            status_code=502,
                        )
                        slot.error = fallback_err
                        for idx, _ in pending_by_key.get(key, []):
                            outcome.failures.setdefault(idx, fallback_err)
                    if self._inflight.get(key) is slot:
                        self._inflight.pop(key, None)
                    slot.event.set()

        return outcome
