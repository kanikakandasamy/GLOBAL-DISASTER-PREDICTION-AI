from datetime import datetime, timezone
from threading import Lock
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
FLOOD_DAILY_VARS = ["river_discharge", "river_discharge_mean", "river_discharge_max"]


class ExternalAPIError(RuntimeError):
    """Raised when an upstream meteorological API request fails or returns invalid data."""


class LiveWeatherService:
    """Fetches and caches live Open-Meteo Forecast & GloFAS River Discharge series."""

    def __init__(self, settings: Settings | None = None, client: httpx.Client | None = None) -> None:
        self.settings = settings or get_settings()
        self._client = client
        self._cache: TTLCache[tuple[float, float], LiveWeatherResponse] = TTLCache(
            maxsize=128, ttl=max(60, self.settings.CACHE_TTL_SECONDS)
        )
        self._lock = Lock()

    def _get_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        """Perform HTTP GET request with explicit timeout and status checks."""
        owns_client = self._client is None
        client = self._client or httpx.Client(timeout=self.settings.EXTERNAL_API_TIMEOUT_SECONDS, follow_redirects=True)
        try:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, dict) and payload.get("error"):
                raise ExternalAPIError(f"Open-Meteo returned API error: {payload.get('reason', payload)}")
            return payload
        except httpx.HTTPError as exc:
            raise ExternalAPIError(f"Upstream request failed for {url}: {exc}") from exc
        finally:
            if owns_client:
                client.close()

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
    def _build_daily_flood_df(payload: dict[str, Any]) -> pd.DataFrame:
        """Parse Open-Meteo Flood GloFAS daily river discharge series."""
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

    def fetch_live_weather_and_flood(
        self,
        latitude: float,
        longitude: float,
        location_name: str | None = None,
        location_id: str | None = None,
        bypass_cache: bool = False,
    ) -> LiveWeatherResponse:
        """Fetch past 14-30d observations + 7-day forecast weather and GloFAS discharge."""
        cache_key = (round(latitude, 4), round(longitude, 4))
        if not bypass_cache:
            with self._lock:
                cached = self._cache.get(cache_key)
                if cached is not None:
                    return cached

        retrieved_at = datetime.now(timezone.utc)
        today_utc = pd.Timestamp(retrieved_at.date())

        forecast_url = f"{self.settings.OPEN_METEO_FORECAST_URL.rstrip('/')}/forecast"
        flood_url = f"{self.settings.OPEN_METEO_FLOOD_URL.rstrip('/')}/flood"

        w_payload = self._get_json(
            forecast_url,
            {
                "latitude": latitude,
                "longitude": longitude,
                "past_days": 14,
                "forecast_days": 7,
                "daily": ",".join(FORECAST_DAILY_VARS),
                "hourly": ",".join(FORECAST_HOURLY_VARS),
                "timezone": "UTC",
            },
        )
        f_payload = self._get_json(
            flood_url,
            {
                "latitude": latitude,
                "longitude": longitude,
                "past_days": 30,
                "forecast_days": 7,
                "daily": ",".join(FLOOD_DAILY_VARS),
            },
        )

        w_df = self._build_daily_weather_df(w_payload)
        f_df = self._build_daily_flood_df(f_payload)
        combined = pd.merge(w_df, f_df, on="date", how="left").sort_values("date").reset_index(drop=True)

        # Rolling & lag telemetry computed directly on chronological series
        combined["precip_3d_sum_mm"] = combined["precipitation_sum"].rolling(3, min_periods=1).sum()
        combined["precip_7d_sum_mm"] = combined["precipitation_sum"].rolling(7, min_periods=1).sum()
        combined["precip_14d_sum_mm"] = combined["precipitation_sum"].rolling(14, min_periods=1).sum()
        combined["temp_max_3d_mean_c"] = combined["temperature_2m_max"].rolling(3, min_periods=1).mean()
        combined["pressure_drop_24h_hpa"] = combined["pressure_msl_mean_hpa"] - combined["pressure_msl_mean_hpa"].shift(1)
        combined["river_discharge_3d_mean_m3s"] = combined["river_discharge_m3s"].rolling(3, min_periods=1).mean()
        combined["river_discharge_change_1d_m3s"] = combined["river_discharge_m3s"].diff(1)

        # Compute recent 30d median river discharge from full flood window as fallback local normalization
        f_past = f_df.loc[f_df["date"] <= today_utc, "river_discharge_m3s"].dropna() if not f_df.empty else pd.Series(dtype=float)
        recent_median_q = float(f_past.median()) if len(f_past) > 0 else 0.0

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
            "recent_30d_median_discharge_m3s": round(recent_median_q, 4),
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
        display_name = location_name or f"Coordinate ({latitude:.2f}, {longitude:.2f})"
        ts_iso = retrieved_at.isoformat()

        result = LiveWeatherResponse(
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
                    freshness_note="Past 30 days modeled river discharge + 7-day GloFAS hydrological forecast.",
                    attribution="River discharge by Copernicus EMS GloFAS via Open-Meteo Flood API (CC BY 4.0).",
                ),
            ],
        )

        with self._lock:
            self._cache[cache_key] = result
        return result
