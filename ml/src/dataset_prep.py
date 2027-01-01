"""Pilot and full-scale dataset preparation pipeline for Global Disaster Risk Assessment.

Fetches, caches, validates, and transforms historical weather, hydrological,
and ground-station observations into leakage-free supervised ML datasets for
three modules:
1. Flood Risk Assessment (hydrological + physical rainfall threshold proxy labels)
2. Heavy Rainfall Risk Assessment (strictly lagged next-24h extreme rain)
3. Heatwave Risk Assessment (climate-appropriate experimental persistence labels)

Modes:
- pilot: 5 representative locations, 2023-2024 (preserved in ml/data/{raw,processed}/pilot)
- full:  39 provisionally suitable global locations -> audited & finalized to 32-35 sites,
         2010-2025 with chronological splits (2010-2021 train_baseline, 2022-2023 val,
         2024-2025 test) and 6 excluded geographic holdout locations.

Attribution & Licensing:
- Weather & Flood data by Open-Meteo.com (https://open-meteo.com/),
  Copernicus C3S (ERA5) and Copernicus CEMS (GloFAS), CC BY 4.0 (non-commercial).
- Ground station observations from NOAA GHCN-Daily (noaa-ghcn-pds), CC0-1.0.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths, Endpoints & Temporal Split Constants
# ---------------------------------------------------------------------------
ML_DIR = Path(__file__).resolve().parents[1]
RAW_PILOT_DIR = ML_DIR / "data" / "raw" / "pilot"
PROCESSED_PILOT_DIR = ML_DIR / "data" / "processed" / "pilot"
RAW_FULL_DIR = ML_DIR / "data" / "raw" / "full"
PROCESSED_FULL_DIR = ML_DIR / "data" / "processed" / "full"

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FLOOD_URL = "https://flood-api.open-meteo.com/v1/flood"
NOAA_GHCN_STATION_BASE_URL = "https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station"

# Pilot window (preserved for existing cache compatibility)
PILOT_START_DATE = "2023-01-01"
PILOT_END_DATE = "2024-12-31"
PILOT_TRAIN_END_DATE = "2023-12-31"
FETCH_START_DATE = "2022-12-18"
FETCH_END_DATE = "2025-01-03"

# Full chronological split boundaries (2010-2025) + rolling/target buffers
FULL_BASELINE_START_DATE = "2010-01-01"
FULL_TRAIN_END_DATE = "2021-12-31"
FULL_VAL_START_DATE = "2022-01-01"
FULL_VAL_END_DATE = "2023-12-31"
FULL_TEST_START_DATE = "2024-01-01"
FULL_TEST_END_DATE = "2025-12-31"
FULL_FETCH_START_DATE = "2009-12-18"
FULL_FETCH_END_DATE = "2026-01-03"

FULL_DATE_CHUNKS: list[tuple[str, str, str]] = [
    ("chunk_01_2009_2013", "2009-12-18", "2013-12-31"),
    ("chunk_02_2014_2017", "2014-01-01", "2017-12-31"),
    ("chunk_03_2018_2021", "2018-01-01", "2021-12-31"),
    ("chunk_04_2022_2026", "2022-01-01", "2026-01-03"),
]

# Calibrated physical & meteorological thresholds
FLOOD_MIN_PRECIP_3D_MM = 5.0
FLOOD_MIN_SOIL_MOISTURE = 0.10
HEAVY_RAIN_MIN_THRESHOLD_MM = 15.0
HEATWAVE_TMAX_FLOOR_C = 28.0
HEATWAVE_TMIN_FLOOR_C = 12.0
HEATWAVE_MIN_CONSECUTIVE_DAYS = 3

# Full-period GloFAS river-discharge selection thresholds
FULL_MIN_DISCHARGE_NON_NULL_RATIO = 0.99
FULL_MIN_DISCHARGE_STD_M3S = 0.40
FULL_MIN_DISCHARGE_P95_M3S = 1.00
FULL_MIN_UNIQUE_DISCHARGE_VALUES = 50
FULL_MIN_NONZERO_DISCHARGE_DAYS_PCT = 95.0

WEATHER_DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "apparent_temperature_max",
    "precipitation_sum",
    "rain_sum",
    "precipitation_hours",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
]

WEATHER_HOURLY_VARS = [
    "relative_humidity_2m",
    "pressure_msl",
    "surface_pressure",
    "soil_moisture_0_to_7cm",
]

FLOOD_DAILY_VARS = [
    "river_discharge",
    "river_discharge_mean",
    "river_discharge_median",
    "river_discharge_max",
    "river_discharge_min",
]


@dataclass(frozen=True)
class LocationSpec:
    """Metadata for a monitored location across pilot or full collection."""

    location_id: str
    name: str
    country: str
    region: str
    climate_zone: str
    latitude: float
    longitude: float
    ghcn_station_id: str | None = None
    geo_holdout: bool = False
    flagged_for_full_series_review: bool = False


# Keep PilotLocation alias for compatibility
PilotLocation = LocationSpec

PILOT_LOCATIONS: list[LocationSpec] = [
    LocationSpec(
        location_id="Patna_IN",
        name="Patna",
        country="India",
        region="South Asia",
        climate_zone="Subtropical Monsoon River Basin",
        latitude=25.5941,
        longitude=85.1376,
        ghcn_station_id="IN004102500",
    ),
    LocationSpec(
        location_id="Dhaka_BD",
        name="Dhaka",
        country="Bangladesh",
        region="South Asia",
        climate_zone="Tropical Delta Monsoon",
        latitude=23.8103,
        longitude=90.4125,
        ghcn_station_id="BGM00041923",
    ),
    LocationSpec(
        location_id="NewYork_US",
        name="New York",
        country="USA",
        region="North America",
        climate_zone="Humid Subtropical / Temperate Coastal",
        latitude=40.7812,
        longitude=-73.9665,
        ghcn_station_id="USW00094728",
    ),
    LocationSpec(
        location_id="London_UK",
        name="London",
        country="United Kingdom",
        region="Europe",
        climate_zone="Maritime Temperate Basin",
        latitude=51.5074,
        longitude=-0.1278,
        ghcn_station_id="UKM00003772",
    ),
    LocationSpec(
        location_id="Phoenix_US",
        name="Phoenix",
        country="USA",
        region="North America",
        climate_zone="Hot Arid Desert",
        latitude=33.4484,
        longitude=-112.0740,
        ghcn_station_id="USW00023183",
    ),
]

# All 39 provisionally suitable global locations from Phase 2B coordinate validation.
# 6 provisional geographic holdouts: Brazzaville_CG, London_UK, NewYork_US, Patna_IN, Bangkok_TH, Manaus_BR
# 3 flagged full-series review locations: Nairobi_KE, Niamey_NE, Kampala_UG
FULL_CANDIDATE_LOCATIONS: list[LocationSpec] = [
    # --- South Asia (5) ---
    LocationSpec("Patna_IN", "Patna", "India", "South Asia", "Subtropical Monsoon River Basin", 25.5941, 85.1376, "IN004102500", geo_holdout=True),
    LocationSpec("Dhaka_BD", "Dhaka", "Bangladesh", "South Asia", "Tropical Delta Monsoon", 23.8103, 90.4125, "BGM00041923"),
    LocationSpec("Guwahati_IN", "Guwahati", "India", "South Asia", "Subtropical Brahmaputra Monsoon", 26.1445, 91.7362),
    LocationSpec("Kolkata_IN", "Kolkata", "India", "South Asia", "Tropical Wet-Dry Delta", 22.5726, 88.3639),
    LocationSpec("Lahore_PK", "Lahore", "Pakistan", "South Asia", "Semi-Arid Indus Basin", 31.5204, 74.3587),
    # --- Southeast Asia (5) ---
    LocationSpec("Bangkok_TH", "Bangkok", "Thailand", "Southeast Asia", "Tropical Savanna Chao Phraya Delta", 13.7563, 100.5018, "TH000048455", geo_holdout=True),
    LocationSpec("Hanoi_VN", "Hanoi", "Vietnam", "Southeast Asia", "Humid Subtropical Red River Basin", 21.0285, 105.8542),
    LocationSpec("HoChiMinh_VN", "Ho Chi Minh City", "Vietnam", "Southeast Asia", "Tropical Monsoon Mekong Fringe", 10.8231, 106.6297),
    LocationSpec("Manila_PH", "Manila", "Philippines", "Southeast Asia", "Tropical Monsoon Typhoon Corridor", 14.5995, 120.9842),
    LocationSpec("Jakarta_ID", "Jakarta", "Indonesia", "Southeast Asia", "Equatorial Tropical Monsoon", -6.2088, 106.8456),
    # --- East Asia (3) ---
    LocationSpec("Tokyo_JP", "Tokyo", "Japan", "East Asia", "Humid Subtropical Coastal", 35.6762, 139.6503, "JA000047662"),
    LocationSpec("Seoul_KR", "Seoul", "South Korea", "East Asia", "Humid Continental Monsoon", 37.5665, 126.9780, "KSM00047108"),
    LocationSpec("Wuhan_CN", "Wuhan", "China", "East Asia", "Humid Subtropical Yangtze Basin", 30.5928, 114.3055),
    # --- Africa (8; 3 flagged for full-series review) ---
    LocationSpec("Khartoum_SD", "Khartoum", "Sudan", "Africa", "Hot Arid Nile Confluence", 15.5007, 32.5599),
    LocationSpec("Niamey_NE", "Niamey", "Niger", "Africa", "Hot Semi-Arid Sahel Niger Basin", 13.5116, 2.1254, flagged_for_full_series_review=True),
    LocationSpec("Nairobi_KE", "Nairobi", "Kenya", "Africa", "Subtropical Highland", -1.2921, 36.8219, "KEM00063741", flagged_for_full_series_review=True),
    LocationSpec("Bamako_ML", "Bamako", "Mali", "Africa", "Tropical Savanna Upper Niger", 12.6392, -8.0029),
    LocationSpec("AddisAbaba_ET", "Addis Ababa", "Ethiopia", "Africa", "Subtropical Highland", 9.0054, 38.7636),
    LocationSpec("Brazzaville_CG", "Brazzaville", "Republic of the Congo", "Africa", "Tropical Savanna Congo Basin", -4.2634, 15.2429, geo_holdout=True),
    LocationSpec("Durban_ZA", "Durban", "South Africa", "Africa", "Humid Subtropical Coastal", -29.8587, 31.0218),
    LocationSpec("Kampala_UG", "Kampala", "Uganda", "Africa", "Tropical Rainforest Lake Basin", 0.3476, 32.5825, flagged_for_full_series_review=True),
    # --- Europe (6) ---
    LocationSpec("London_UK", "London", "United Kingdom", "Europe", "Maritime Temperate Basin", 51.5074, -0.1278, "UKM00003772", geo_holdout=True),
    LocationSpec("Paris_FR", "Paris", "France", "Europe", "Oceanic Temperate Seine Basin", 48.8566, 2.3522, "FRM00007156"),
    LocationSpec("Frankfurt_DE", "Frankfurt", "Germany", "Europe", "Temperate Rhine-Main Basin", 50.1109, 8.6821),
    LocationSpec("Seville_ES", "Seville", "Spain", "Europe", "Mediterranean Hot-Summer Heat Zone", 37.3891, -5.9845, "SPE00120512"),
    LocationSpec("Rome_IT", "Rome", "Italy", "Europe", "Mediterranean Tiber Basin", 41.9028, 12.4964),
    LocationSpec("Budapest_HU", "Budapest", "Hungary", "Europe", "Humid Continental Danube Basin", 47.4979, 19.0402),
    # --- North America (6) ---
    LocationSpec("NewYork_US", "New York", "USA", "North America", "Humid Subtropical / Temperate Coastal", 40.7812, -73.9665, "USW00094728", geo_holdout=True),
    LocationSpec("Phoenix_US", "Phoenix", "USA", "North America", "Hot Arid Desert", 33.4484, -112.0740, "USW00023183"),
    LocationSpec("Houston_US", "Houston", "USA", "North America", "Humid Subtropical Gulf Flood Zone", 29.7604, -95.3698, "USW00012918"),
    LocationSpec("StLouis_US", "St. Louis", "USA", "North America", "Humid Continental Mississippi Basin", 38.6270, -90.1994),
    LocationSpec("Montreal_CA", "Montreal", "Canada", "North America", "Humid Continental St. Lawrence", 45.5017, -73.5673),
    LocationSpec("MexicoCity_MX", "Mexico City", "Mexico", "North America", "Subtropical Highland Basin", 19.4326, -99.1332),
    # --- South America (4) ---
    LocationSpec("Manaus_BR", "Manaus", "Brazil", "South America", "Equatorial Amazon Basin", -3.1190, -60.0217, "BRM00082331", geo_holdout=True),
    LocationSpec("SaoPaulo_BR", "Sao Paulo", "Brazil", "South America", "Humid Subtropical Highland", -23.5505, -46.6333),
    LocationSpec("Rosario_AR", "Rosario", "Argentina", "South America", "Humid Subtropical Parana Basin", -32.9442, -60.6505, "ARM00087480"),
    LocationSpec("Bogota_CO", "Bogota", "Colombia", "South America", "Tropical Highland", 4.7110, -74.0721),
    # --- Oceania (2) ---
    LocationSpec("Brisbane_AU", "Brisbane", "Australia", "Oceania", "Humid Subtropical River Basin", -27.4705, 153.0260, "ASN00040913"),
    LocationSpec("Melbourne_AU", "Melbourne", "Australia", "Oceania", "Temperate Oceanic Yarra Basin", -37.8136, 144.9631),
]


# ---------------------------------------------------------------------------
# HTTP Fetching, Rate-Limit Handling & Local Raw Caching
# ---------------------------------------------------------------------------
def _fetch_with_retries(
    client: httpx.Client,
    url: str,
    params: dict[str, Any] | None = None,
    max_retries: int = 4,
) -> tuple[httpx.Response, int]:
    """Perform a GET request with exponential backoff and Retry-After handling."""
    last_exc: Exception | None = None
    retries_used = 0
    for attempt in range(max_retries):
        try:
            response = client.get(url, params=params)
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")
                retry_secs = float(retry_after) if (retry_after and retry_after.isdigit()) else None
                # Do not sleep through multi-hour daily quota resets; surface immediately for resume
                if retry_secs is not None and retry_secs > 120:
                    response.raise_for_status()
                if attempt < max_retries - 1:
                    wait_s = min(60.0, retry_secs) if retry_secs is not None else 12.0 * (attempt + 1)
                    retries_used += 1
                    time.sleep(wait_s)
                    continue
            if response.status_code in {500, 502, 503, 504} and attempt < max_retries - 1:
                retries_used += 1
                time.sleep(2.0 * (attempt + 1))
                continue
            response.raise_for_status()
            return response, retries_used
        except httpx.HTTPStatusError as exc:
            last_exc = exc
            # Never retry non-transient 4xx client errors (400, 401, 403, 404, etc.)
            if exc.response.status_code < 500 and exc.response.status_code != 429:
                raise
            if attempt < max_retries - 1:
                retries_used += 1
                time.sleep(2.5 * (attempt + 1))
                continue
            raise
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                retries_used += 1
                time.sleep(2.5 * (attempt + 1))
                continue
            raise
    assert last_exc is not None
    raise last_exc


def fetch_json_cached(
    client: httpx.Client,
    url: str,
    params: dict[str, Any],
    cache_path: Path,
    refresh: bool = False,
    polite_delay_s: float = 0.45,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load JSON payload from local raw cache or fetch from remote endpoint."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not refresh:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        return payload, {
            "url": url,
            "params": params,
            "status_code": 200,
            "retries_used": 0,
            "from_cache": True,
            "cache_file": str(cache_path.relative_to(ML_DIR)),
            "file_bytes": cache_path.stat().st_size,
            "retrieved_at_utc": datetime.fromtimestamp(
                cache_path.stat().st_mtime, tz=timezone.utc
            ).isoformat(),
        }

    response, retries_used = _fetch_with_retries(client, url, params=params)
    payload = response.json()
    if isinstance(payload, dict) and payload.get("error"):
        raise ValueError(f"API returned error payload for {url}: {payload}")

    tmp_path = cache_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(cache_path)
    time.sleep(polite_delay_s)
    return payload, {
        "url": str(response.url),
        "params": params,
        "status_code": response.status_code,
        "retries_used": retries_used,
        "from_cache": False,
        "cache_file": str(cache_path.relative_to(ML_DIR)),
        "file_bytes": cache_path.stat().st_size,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def fetch_text_cached(
    client: httpx.Client,
    url: str,
    cache_path: Path,
    refresh: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Download CSV text file into raw cache if not already present."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not refresh:
        return cache_path, {
            "url": url,
            "status_code": 200,
            "retries_used": 0,
            "from_cache": True,
            "cache_file": str(cache_path.relative_to(ML_DIR)),
            "file_bytes": cache_path.stat().st_size,
            "retrieved_at_utc": datetime.fromtimestamp(
                cache_path.stat().st_mtime, tz=timezone.utc
            ).isoformat(),
        }

    response, retries_used = _fetch_with_retries(client, url)
    tmp_path = cache_path.with_suffix(".tmp")
    tmp_path.write_bytes(response.content)
    tmp_path.replace(cache_path)
    time.sleep(0.25)
    return cache_path, {
        "url": str(response.url),
        "status_code": response.status_code,
        "retries_used": retries_used,
        "from_cache": False,
        "cache_file": str(cache_path.relative_to(ML_DIR)),
        "file_bytes": cache_path.stat().st_size,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def merge_open_meteo_chunk_payloads(chunk_payloads: list[dict[str, Any]]) -> dict[str, Any]:
    """Concatenate chronological Open-Meteo chunk payloads into a single payload dict."""
    if not chunk_payloads:
        raise ValueError("Cannot merge empty chunk_payloads list.")
    base = dict(chunk_payloads[0])

    if "daily" in base and isinstance(base["daily"], dict):
        merged_daily: dict[str, list[Any]] = {k: [] for k in base["daily"].keys()}
        for cp in chunk_payloads:
            for k in merged_daily:
                merged_daily[k].extend(cp["daily"][k])
        base["daily"] = merged_daily

    if "hourly" in base and isinstance(base["hourly"], dict):
        merged_hourly: dict[str, list[Any]] = {k: [] for k in base["hourly"].keys()}
        for cp in chunk_payloads:
            for k in merged_hourly:
                merged_hourly[k].extend(cp["hourly"][k])
        base["hourly"] = merged_hourly

    return base


# ---------------------------------------------------------------------------
# Parsing & Raw Quality / Continuity Audits
# ---------------------------------------------------------------------------
def parse_open_meteo_weather(
    location: LocationSpec,
    payload: dict[str, Any],
    expected_start: str = FETCH_START_DATE,
    expected_end: str = FETCH_END_DATE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse Open-Meteo Archive JSON and audit raw nulls, zeros, duplicates, and continuity."""
    daily_df = pd.DataFrame(payload.get("daily", {}))
    hourly_df = pd.DataFrame(payload.get("hourly", {}))

    raw_daily_nulls = {c: int(daily_df[c].isna().sum()) for c in daily_df.columns if c != "time"}
    raw_hourly_nulls = {c: int(hourly_df[c].isna().sum()) for c in hourly_df.columns if c != "time"}
    daily_dup_dates = int(daily_df["time"].duplicated().sum())
    hourly_dup_timestamps = int(hourly_df["time"].duplicated().sum())

    invalid_tmax_lt_tmin = int(
        (daily_df["temperature_2m_max"] < daily_df["temperature_2m_min"]).sum()
    )
    invalid_neg_precip = int((daily_df["precipitation_sum"] < 0).sum())
    physical_zero_precip_days = int((daily_df["precipitation_sum"] == 0).sum())
    physical_zero_soil_hours = int((hourly_df["soil_moisture_0_to_7cm"] == 0).sum())

    daily_df["date"] = pd.to_datetime(daily_df["time"])
    daily_df = daily_df.drop(columns=["time"])
    if daily_dup_dates > 0:
        daily_df = daily_df.drop_duplicates(subset=["date"], keep="first")

    hourly_df["timestamp"] = pd.to_datetime(hourly_df["time"])
    if hourly_dup_timestamps > 0:
        hourly_df = hourly_df.drop_duplicates(subset=["timestamp"], keep="first")
    hourly_df["date"] = hourly_df["timestamp"].dt.floor("D")

    expected_dates = pd.date_range(expected_start, expected_end, freq="D")
    missing_calendar_dates = int(len(set(expected_dates) - set(daily_df["date"])))

    # Require >= 18 valid hours per day before aggregating; never impute missing hours with zero
    hourly_agg = hourly_df.groupby("date", as_index=False).agg(
        rh_mean_pct=("relative_humidity_2m", "mean"),
        rh_min_pct=("relative_humidity_2m", "min"),
        rh_valid_hours=("relative_humidity_2m", "count"),
        pressure_msl_mean_hpa=("pressure_msl", "mean"),
        pressure_msl_min_hpa=("pressure_msl", "min"),
        pressure_valid_hours=("pressure_msl", "count"),
        surface_pressure_mean_hpa=("surface_pressure", "mean"),
        soil_moisture_0_7cm_mean=("soil_moisture_0_to_7cm", "mean"),
        soil_moisture_0_7cm_max=("soil_moisture_0_to_7cm", "max"),
        soil_valid_hours=("soil_moisture_0_to_7cm", "count"),
    )

    insufficient_rh = hourly_agg["rh_valid_hours"] < 18
    hourly_agg.loc[insufficient_rh, ["rh_mean_pct", "rh_min_pct"]] = np.nan

    insufficient_pressure = hourly_agg["pressure_valid_hours"] < 18
    hourly_agg.loc[
        insufficient_pressure,
        ["pressure_msl_mean_hpa", "pressure_msl_min_hpa", "surface_pressure_mean_hpa"],
    ] = np.nan

    insufficient_soil = hourly_agg["soil_valid_hours"] < 18
    hourly_agg.loc[
        insufficient_soil, ["soil_moisture_0_7cm_mean", "soil_moisture_0_7cm_max"]
    ] = np.nan

    merged = pd.merge(daily_df, hourly_agg, on="date", how="left")
    merged["location_id"] = location.location_id
    merged["location_name"] = location.name
    merged["country"] = location.country
    merged["region"] = location.region
    merged["climate_zone"] = location.climate_zone
    merged["req_latitude"] = location.latitude
    merged["req_longitude"] = location.longitude
    merged["api_latitude"] = payload.get("latitude")
    merged["api_longitude"] = payload.get("longitude")
    merged["elevation_m"] = payload.get("elevation")

    soil_series = merged["soil_moisture_0_7cm_mean"].dropna()
    nonzero_soil_ratio = float((soil_series > 0).mean()) if len(soil_series) > 0 else 0.0
    land_mask_valid = nonzero_soil_ratio > 0.05

    validation = {
        "location_id": location.location_id,
        "region": location.region,
        "api_latitude": payload.get("latitude"),
        "api_longitude": payload.get("longitude"),
        "elevation_m": payload.get("elevation"),
        "daily_units": payload.get("daily_units", {}),
        "hourly_units": payload.get("hourly_units", {}),
        "expected_days": int(len(expected_dates)),
        "total_fetched_days": int(len(merged)),
        "missing_calendar_dates": missing_calendar_dates,
        "total_fetched_hours": int(len(hourly_df)),
        "raw_daily_null_counts": raw_daily_nulls,
        "raw_hourly_null_counts": raw_hourly_nulls,
        "daily_duplicate_dates": daily_dup_dates,
        "hourly_duplicate_timestamps": hourly_dup_timestamps,
        "invalid_tmax_lt_tmin_count": invalid_tmax_lt_tmin,
        "invalid_negative_precip_count": invalid_neg_precip,
        "hourly_days_masked_below_18h": {
            "rh": int(insufficient_rh.sum()),
            "pressure": int(insufficient_pressure.sum()),
            "soil_moisture": int(insufficient_soil.sum()),
        },
        "physical_zero_counts": {
            "daily_precipitation_zero_days": physical_zero_precip_days,
            "hourly_soil_moisture_zero_hours": physical_zero_soil_hours,
        },
        "nonzero_soil_moisture_ratio": round(nonzero_soil_ratio, 4),
        "land_mask_valid": land_mask_valid,
        "silent_zero_imputation_applied": False,
    }
    return merged.sort_values("date").reset_index(drop=True), validation


def parse_open_meteo_flood(
    location: LocationSpec,
    payload: dict[str, Any],
    expected_start: str = FETCH_START_DATE,
    expected_end: str = FETCH_END_DATE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse Open-Meteo Flood (GloFAS) JSON and audit full-period discharge variability."""
    raw_df = pd.DataFrame(payload.get("daily", {}))
    raw_flood_nulls = {c: int(raw_df[c].isna().sum()) for c in raw_df.columns if c != "time"}
    dup_dates = int(raw_df["time"].duplicated().sum())
    neg_discharge_count = int((raw_df["river_discharge"] < 0).sum())
    zero_discharge_count = int((raw_df["river_discharge"] == 0).sum())

    daily_df = raw_df.copy()
    daily_df["date"] = pd.to_datetime(daily_df["time"])
    daily_df = daily_df.drop(columns=["time"]).rename(
        columns={
            "river_discharge": "river_discharge_m3s",
            "river_discharge_mean": "river_discharge_mean_m3s",
            "river_discharge_median": "river_discharge_median_m3s",
            "river_discharge_max": "river_discharge_max_m3s",
            "river_discharge_min": "river_discharge_min_m3s",
        }
    )
    if dup_dates > 0:
        daily_df = daily_df.drop_duplicates(subset=["date"], keep="first")
    daily_df["location_id"] = location.location_id

    expected_dates = pd.date_range(expected_start, expected_end, freq="D")
    missing_calendar_dates = int(len(set(expected_dates) - set(daily_df["date"])))

    discharge = daily_df["river_discharge_m3s"]
    non_null_ratio = float(discharge.notna().mean()) if len(discharge) > 0 else 0.0
    non_null_vals = discharge.dropna()
    discharge_std = float(non_null_vals.std()) if len(non_null_vals) > 1 else 0.0
    discharge_iqr = (
        float(non_null_vals.quantile(0.75) - non_null_vals.quantile(0.25))
        if len(non_null_vals) > 0
        else 0.0
    )
    nonzero_pct = (
        float((non_null_vals > 0).mean() * 100.0) if len(non_null_vals) > 0 else 0.0
    )
    unique_vals = int(non_null_vals.nunique())
    valid_river_cell = non_null_ratio >= 0.95 and discharge_std > 0.0

    validation = {
        "location_id": location.location_id,
        "region": location.region,
        "flood_api_latitude": payload.get("latitude"),
        "flood_api_longitude": payload.get("longitude"),
        "daily_units": payload.get("daily_units", {}),
        "expected_days": int(len(expected_dates)),
        "total_fetched_days": int(len(daily_df)),
        "missing_calendar_dates": missing_calendar_dates,
        "raw_flood_null_counts": raw_flood_nulls,
        "duplicate_dates": dup_dates,
        "invalid_negative_discharge_count": neg_discharge_count,
        "physical_zero_discharge_days": zero_discharge_count,
        "nonzero_discharge_days_pct": round(nonzero_pct, 3),
        "unique_discharge_values_count": unique_vals,
        "non_null_discharge_ratio": round(non_null_ratio, 4),
        "discharge_min_m3s": round(float(non_null_vals.min()), 4) if len(non_null_vals) else None,
        "discharge_median_m3s": round(float(non_null_vals.median()), 4) if len(non_null_vals) else None,
        "discharge_p95_m3s": round(float(non_null_vals.quantile(0.95)), 4) if len(non_null_vals) else None,
        "discharge_max_m3s": round(float(non_null_vals.max()), 4) if len(non_null_vals) else None,
        "discharge_iqr_m3s": round(discharge_iqr, 4),
        "discharge_std_m3s": round(discharge_std, 4),
        "valid_river_discharge_cell": valid_river_cell,
        "silent_zero_imputation_applied": False,
    }
    return daily_df.sort_values("date").reset_index(drop=True), validation


def parse_ghcn_station_pilot(
    location: LocationSpec,
    csv_path: Path,
    start_date: str = PILOT_START_DATE,
    end_date: str = PILOT_END_DATE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load NOAA GHCN-Daily by_station CSV, audit missing/QA flags, and scale units."""
    df = pd.read_csv(
        csv_path,
        dtype={
            "ID": str,
            "DATE": str,
            "ELEMENT": str,
            "DATA_VALUE": "float64",
            "M_FLAG": str,
            "Q_FLAG": str,
            "S_FLAG": str,
            "OBS_TIME": str,
        },
        keep_default_na=True,
    )
    total_raw_rows = int(len(df))

    df = df[
        (df["DATE"] >= start_date.replace("-", ""))
        & (df["DATE"] <= end_date.replace("-", ""))
        & (df["ELEMENT"].isin(["PRCP", "TMAX", "TMIN"]))
    ].copy()
    window_raw_rows = int(len(df))

    duplicate_id_date_el = int(df.duplicated(subset=["ID", "DATE", "ELEMENT"]).sum())
    sentinel_neg9999_count = int((df["DATA_VALUE"] == -9999).sum())
    raw_nan_count = int(df["DATA_VALUE"].isna().sum())
    trace_m_flag_count = int((df["M_FLAG"] == "T").sum())

    df.loc[df["DATA_VALUE"] == -9999, "DATA_VALUE"] = np.nan
    qa_failed_rows = int(df["Q_FLAG"].notna().sum())
    df = df[df["Q_FLAG"].isna()].copy()
    if duplicate_id_date_el > 0:
        df = df.drop_duplicates(subset=["ID", "DATE", "ELEMENT"], keep="first")

    df["metric_value"] = df["DATA_VALUE"] / 10.0
    element_valid_counts = (
        df.dropna(subset=["metric_value"]).groupby("ELEMENT").size().to_dict()
    )

    pivoted = df.pivot_table(
        index="DATE", columns="ELEMENT", values="metric_value", aggfunc="first"
    ).reset_index()
    if len(pivoted) == 0:
        pivoted = pd.DataFrame(columns=["date", "ghcn_prcp_mm", "ghcn_tmax_c", "ghcn_tmin_c"])
    else:
        pivoted["date"] = pd.to_datetime(pivoted["DATE"], format="%Y%m%d")
        pivoted = pivoted.drop(columns=["DATE"]).rename(
            columns={
                "PRCP": "ghcn_prcp_mm",
                "TMAX": "ghcn_tmax_c",
                "TMIN": "ghcn_tmin_c",
            }
        )
    pivoted["location_id"] = location.location_id
    pivoted["ghcn_station_id"] = location.ghcn_station_id

    for col in ["ghcn_prcp_mm", "ghcn_tmax_c", "ghcn_tmin_c"]:
        if col not in pivoted.columns:
            pivoted[col] = np.nan

    summary = {
        "location_id": location.location_id,
        "ghcn_station_id": location.ghcn_station_id,
        "station_total_rows": total_raw_rows,
        "window_element_rows": window_raw_rows,
        "duplicate_id_date_element": duplicate_id_date_el,
        "sentinel_neg9999_count": sentinel_neg9999_count,
        "raw_nan_count": raw_nan_count,
        "qa_failed_rows_removed": qa_failed_rows,
        "trace_m_flag_count": trace_m_flag_count,
        "valid_element_counts": {k: int(v) for k, v in element_valid_counts.items()},
        "unique_dates_present": int(len(pivoted)),
        "silent_zero_imputation_applied": False,
    }
    return pivoted.sort_values("date").reset_index(drop=True), summary


# ---------------------------------------------------------------------------
# Chronological Split & Shared Helper Utilities
# ---------------------------------------------------------------------------
def resolve_chronological_splits(
    dates: pd.Series,
    output_start: str = PILOT_START_DATE,
    output_end: str = PILOT_END_DATE,
) -> tuple[pd.Series, str]:
    """Assign leakage-free chronological splits and select historical baseline mode."""
    dt = pd.to_datetime(dates)
    in_window = dt[(dt >= pd.Timestamp(output_start)) & (dt <= pd.Timestamp(output_end))]
    pre_2022_years = in_window[in_window <= pd.Timestamp(FULL_TRAIN_END_DATE)].dt.year.nunique()

    if pre_2022_years >= 3:
        splits = np.where(
            dt <= pd.Timestamp(FULL_TRAIN_END_DATE),
            "train_baseline",
            np.where(dt <= pd.Timestamp(FULL_VAL_END_DATE), "val", "test"),
        )
        return pd.Series(splits, index=dates.index), "multi_year_2010_2021"

    splits = np.where(
        dt <= pd.Timestamp(PILOT_TRAIN_END_DATE),
        "train_baseline",
        "eval_holdout",
    )
    return pd.Series(splits, index=dates.index), "single_year_2023_pilot_fallback"


def _prepare_output_window(
    df: pd.DataFrame,
    date_col: str,
    output_start: str,
    output_end: str,
    geo_holdout_ids: set[str] | None = None,
) -> tuple[pd.DataFrame, str]:
    """Slice DataFrame to output window and attach chronological and optional geo splits."""
    out = df[
        (df[date_col] >= pd.Timestamp(output_start))
        & (df[date_col] <= pd.Timestamp(output_end))
    ].reset_index(drop=True)
    splits, baseline_mode = resolve_chronological_splits(
        out[date_col], output_start=output_start, output_end=output_end
    )
    out["split"] = splits
    month = out[date_col].dt.month
    out["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * month / 12.0)

    if geo_holdout_ids is not None:
        is_geo_ho = out["location_id"].isin(geo_holdout_ids)
        out["geo_split"] = np.where(is_geo_ho, "geo_holdout", "geo_train")
        out["is_geographic_holdout"] = is_geo_ho
        out["training_eligible"] = (
            (~is_geo_ho)
            & (out["split"] == "train_baseline")
            & (~out["target_crosses_split_boundary"])
        )
        out["model_selection_eligible"] = (
            (~is_geo_ho)
            & (out["split"] == "val")
            & (~out["target_crosses_split_boundary"])
        )
    return out, baseline_mode


def _summarize_label_by_location_year(
    df: pd.DataFrame, date_col: str, label_col: str
) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute per-location and per-year row counts, positive counts, and positive rates."""
    tmp = df[["location_id", date_col, label_col]].copy()
    tmp["year"] = pd.to_datetime(tmp[date_col]).dt.year.astype(str)
    summary: dict[str, dict[str, dict[str, Any]]] = {}
    for (loc_id, yr), grp in tmp.groupby(["location_id", "year"], sort=True):
        valid = grp[label_col].dropna()
        pos = int(valid.sum())
        cnt = int(len(valid))
        summary.setdefault(loc_id, {})[yr] = {
            "rows": cnt,
            "positives": pos,
            "positive_rate_pct": round((pos / cnt) * 100.0, 3) if cnt > 0 else 0.0,
        }
    return summary


def _summarize_label_by_split(
    df: pd.DataFrame, label_col: str, include_geo: bool = False
) -> dict[str, Any]:
    """Summarize row counts and positive rates across temporal and geographic splits."""
    res: dict[str, Any] = {"by_temporal_split": {}}
    for sp, grp in df.groupby("split", sort=True):
        valid = grp[label_col].dropna()
        pos = int(valid.sum())
        cnt = int(len(valid))
        res["by_temporal_split"][sp] = {
            "rows": cnt,
            "positives": pos,
            "positive_rate_pct": round((pos / cnt) * 100.0, 3) if cnt > 0 else 0.0,
        }
    if include_geo and "geo_split" in df.columns:
        res["by_geo_and_temporal_split"] = {}
        for (gsp, sp), grp in df.groupby(["geo_split", "split"], sort=True):
            valid = grp[label_col].dropna()
            pos = int(valid.sum())
            cnt = int(len(valid))
            res["by_geo_and_temporal_split"][f"{gsp}__{sp}"] = {
                "rows": cnt,
                "positives": pos,
                "positive_rate_pct": round((pos / cnt) * 100.0, 3) if cnt > 0 else 0.0,
            }
    return res


# ---------------------------------------------------------------------------
# Module Dataset Builders (Calibrated & Leakage-Free)
# ---------------------------------------------------------------------------
def build_flood_dataset(
    combined_df: pd.DataFrame,
    output_start: str = PILOT_START_DATE,
    output_end: str = PILOT_END_DATE,
    geo_holdout_ids: set[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build Flood Risk Assessment dataset with calibrated physical rainfall/soil floors."""
    frames: list[pd.DataFrame] = []
    thresholds_meta: dict[str, Any] = {}

    global_splits, baseline_mode = resolve_chronological_splits(
        combined_df["date"], output_start=output_start, output_end=output_end
    )
    combined_df = combined_df.copy()
    combined_df["_split_ref"] = global_splits

    for loc_id, grp in combined_df.groupby("location_id", sort=False):
        g = grp.sort_values("date").copy()

        g["precip_1d_mm"] = g["precipitation_sum"]
        g["precip_3d_sum_mm"] = g["precipitation_sum"].rolling(3, min_periods=3).sum()
        g["precip_7d_sum_mm"] = g["precipitation_sum"].rolling(7, min_periods=7).sum()
        g["precip_14d_sum_mm"] = g["precipitation_sum"].rolling(14, min_periods=14).sum()
        g["river_discharge_3d_mean_m3s"] = (
            g["river_discharge_m3s"].rolling(3, min_periods=3).mean()
        )
        g["river_discharge_change_1d_m3s"] = g["river_discharge_m3s"].diff(1)

        train_mask = (
            (g["date"] >= pd.Timestamp(output_start))
            & (g["date"] <= pd.Timestamp(output_end))
            & (g["_split_ref"] == "train_baseline")
        )
        train_discharge = g.loc[train_mask, "river_discharge_m3s"].dropna()
        train_precip_3d = g.loc[train_mask, "precip_3d_sum_mm"].dropna()
        train_soil = g.loc[train_mask, "soil_moisture_0_7cm_mean"].dropna()

        median_q = float(train_discharge.median())
        q90_q = float(train_discharge.quantile(0.90))
        q95_q = float(train_discharge.quantile(0.95))
        q75_precip3d_raw = float(train_precip_3d.quantile(0.75))
        q70_soil_raw = float(train_soil.quantile(0.70))

        precip_3d_thresh = max(FLOOD_MIN_PRECIP_3D_MM, q75_precip3d_raw)
        soil_thresh = max(FLOOD_MIN_SOIL_MOISTURE, q70_soil_raw)

        safe_median_q = median_q if median_q > 0 else 1e-6
        g["river_discharge_anomaly_ratio"] = g["river_discharge_m3s"] / safe_median_q

        future_max_discharge = pd.concat(
            [
                g["river_discharge_m3s"].shift(-1),
                g["river_discharge_m3s"].shift(-2),
                g["river_discharge_m3s"].shift(-3),
            ],
            axis=1,
        ).max(axis=1)

        g["future_72h_max_discharge_m3s"] = future_max_discharge
        has_future = (
            future_max_discharge.notna()
            & g["precip_3d_sum_mm"].notna()
            & g["soil_moisture_0_7cm_mean"].notna()
        )
        cond_extreme_q = (future_max_discharge >= q95_q) & (
            (g["precip_3d_sum_mm"] >= precip_3d_thresh)
            | (g["soil_moisture_0_7cm_mean"] >= soil_thresh)
        )
        cond_compound = (
            (future_max_discharge >= q90_q)
            & (g["precip_3d_sum_mm"] >= precip_3d_thresh)
            & (g["soil_moisture_0_7cm_mean"] >= soil_thresh)
        )
        g["proxy_flood_risk_72h_label"] = np.where(
            has_future, (cond_extreme_q | cond_compound).astype(float), np.nan
        )
        g["target_crosses_split_boundary"] = (
            (g["_split_ref"] != g["_split_ref"].shift(-1))
            | (g["_split_ref"] != g["_split_ref"].shift(-2))
            | (g["_split_ref"] != g["_split_ref"].shift(-3))
        ).fillna(False)
        g["proxy_label_note"] = "threshold_proxy_not_verified_flood_event"

        thresholds_meta[loc_id] = {
            "train_discharge_median_m3s": round(median_q, 4),
            "train_discharge_p90_m3s": round(q90_q, 4),
            "train_discharge_p95_m3s": round(q95_q, 4),
            "train_precip_3d_p75_raw_mm": round(q75_precip3d_raw, 4),
            "applied_precip_3d_thresh_mm": round(precip_3d_thresh, 4),
            "train_soil_moisture_p70_raw_m3_m3": round(q70_soil_raw, 4),
            "applied_soil_moisture_thresh_m3_m3": round(soil_thresh, 4),
        }
        frames.append(g)

    combined_out = pd.concat(frames, ignore_index=True)
    out, _ = _prepare_output_window(
        combined_out, "date", output_start, output_end, geo_holdout_ids=geo_holdout_ids
    )

    cols = [
        "date",
        "split",
    ]
    if geo_holdout_ids is not None:
        cols.extend(["geo_split", "is_geographic_holdout", "training_eligible", "model_selection_eligible", "region"])
    cols.extend([
        "location_id",
        "location_name",
        "country",
        "climate_zone",
        "api_latitude",
        "api_longitude",
        "elevation_m",
        "precip_1d_mm",
        "precip_3d_sum_mm",
        "precip_7d_sum_mm",
        "precip_14d_sum_mm",
        "precipitation_hours",
        "soil_moisture_0_7cm_mean",
        "soil_moisture_0_7cm_max",
        "rh_mean_pct",
        "pressure_msl_mean_hpa",
        "river_discharge_m3s",
        "river_discharge_max_m3s",
        "river_discharge_3d_mean_m3s",
        "river_discharge_change_1d_m3s",
        "river_discharge_anomaly_ratio",
        "month_sin",
        "month_cos",
        "future_72h_max_discharge_m3s",
        "proxy_flood_risk_72h_label",
        "target_crosses_split_boundary",
        "proxy_label_note",
    ])
    out_df = out[cols]
    return out_df, {
        "baseline_mode": baseline_mode,
        "definition": (
            "Hydrological proxy flood-risk label (NOT verified flood events): 1 if max GloFAS "
            "river discharge in t+1..t+3 >= train p95 AND (precip_3d >= max(5.0 mm, train p75) "
            "OR soil_moisture >= max(0.10 m3/m3, train p70)), OR >= train p90 with both wet gates met."
        ),
        "physical_floors": {
            "min_precip_3d_mm": FLOOD_MIN_PRECIP_3D_MM,
            "min_soil_moisture_m3_m3": FLOOD_MIN_SOIL_MOISTURE,
        },
        "is_verified_historical_flood_record": False,
        "per_location_train_thresholds": thresholds_meta,
        "split_summary": _summarize_label_by_split(
            out_df, "proxy_flood_risk_72h_label", include_geo=(geo_holdout_ids is not None)
        ),
        "by_location_year": _summarize_label_by_location_year(
            out_df, "date", "proxy_flood_risk_72h_label"
        ),
    }


def build_heavy_rainfall_dataset(
    weather_df: pd.DataFrame,
    output_start: str = PILOT_START_DATE,
    output_end: str = PILOT_END_DATE,
    geo_holdout_ids: set[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build Heavy Rainfall dataset with strictly lagged predictors predicting next-24h rain."""
    frames: list[pd.DataFrame] = []
    thresholds_meta: dict[str, Any] = {}

    global_splits, baseline_mode = resolve_chronological_splits(
        weather_df["date"], output_start=output_start, output_end=output_end
    )
    weather_df = weather_df.copy()
    weather_df["_split_ref"] = global_splits

    for loc_id, grp in weather_df.groupby("location_id", sort=False):
        g = grp.sort_values("date").copy()

        g["obs_date"] = g["date"]
        g["target_date"] = g["date"] + pd.Timedelta(days=1)
        g["temp_max_c_lag0"] = g["temperature_2m_max"]
        g["temp_min_c_lag0"] = g["temperature_2m_min"]
        g["rh_mean_pct_lag0"] = g["rh_mean_pct"]
        g["rh_min_pct_lag0"] = g["rh_min_pct"]
        g["pressure_msl_mean_hpa_lag0"] = g["pressure_msl_mean_hpa"]
        g["pressure_msl_min_hpa_lag0"] = g["pressure_msl_min_hpa"]
        g["pressure_drop_24h_hpa"] = (
            g["pressure_msl_mean_hpa"] - g["pressure_msl_mean_hpa"].shift(1)
        )
        g["wind_speed_max_kmh_lag0"] = g["wind_speed_10m_max"]
        g["wind_gusts_max_kmh_lag0"] = g["wind_gusts_10m_max"]
        g["precip_1d_mm_lag0"] = g["precipitation_sum"]
        g["precip_3d_sum_mm_lag0"] = g["precipitation_sum"].rolling(3, min_periods=3).sum()
        g["precip_hours_lag0"] = g["precipitation_hours"]
        g["soil_moisture_0_7cm_mean_lag0"] = g["soil_moisture_0_7cm_mean"]
        g["precip_next_24h_mm"] = g["precipitation_sum"].shift(-1)

        train_mask = (
            (g["date"] >= pd.Timestamp(output_start))
            & (g["date"] <= pd.Timestamp(output_end))
            & (g["_split_ref"] == "train_baseline")
        )
        train_wet = g.loc[
            train_mask & (g["precipitation_sum"] >= 1.0), "precipitation_sum"
        ].dropna()
        wet_p95 = float(train_wet.quantile(0.95)) if len(train_wet) >= 5 else 20.0
        threshold_mm = max(HEAVY_RAIN_MIN_THRESHOLD_MM, wet_p95)

        g["regional_heavy_rain_threshold_mm"] = round(threshold_mm, 2)
        g["target_crosses_split_boundary"] = (
            g["_split_ref"] != g["_split_ref"].shift(-1)
        ).fillna(False)
        g["heavy_rainfall_next_24h_label"] = np.where(
            g["precip_next_24h_mm"].notna(),
            (g["precip_next_24h_mm"] >= threshold_mm).astype(float),
            np.nan,
        )

        thresholds_meta[loc_id] = {
            "train_wet_days_count": int(len(train_wet)),
            "train_wet_day_p95_mm": round(wet_p95, 2),
            "applied_threshold_mm": round(threshold_mm, 2),
        }
        frames.append(g)

    combined_out = pd.concat(frames, ignore_index=True)
    out, _ = _prepare_output_window(
        combined_out, "obs_date", output_start, output_end, geo_holdout_ids=geo_holdout_ids
    )

    cols = [
        "obs_date",
        "target_date",
        "split",
    ]
    if geo_holdout_ids is not None:
        cols.extend(["geo_split", "is_geographic_holdout", "training_eligible", "model_selection_eligible", "region"])
    cols.extend([
        "location_id",
        "location_name",
        "country",
        "climate_zone",
        "api_latitude",
        "api_longitude",
        "elevation_m",
        "temp_max_c_lag0",
        "temp_min_c_lag0",
        "rh_mean_pct_lag0",
        "rh_min_pct_lag0",
        "pressure_msl_mean_hpa_lag0",
        "pressure_msl_min_hpa_lag0",
        "pressure_drop_24h_hpa",
        "wind_speed_max_kmh_lag0",
        "wind_gusts_max_kmh_lag0",
        "precip_1d_mm_lag0",
        "precip_3d_sum_mm_lag0",
        "precip_hours_lag0",
        "soil_moisture_0_7cm_mean_lag0",
        "month_sin",
        "month_cos",
        "regional_heavy_rain_threshold_mm",
        "precip_next_24h_mm",
        "heavy_rainfall_next_24h_label",
        "target_crosses_split_boundary",
    ])
    out_df = out[cols]
    return out_df, {
        "baseline_mode": baseline_mode,
        "definition": (
            "Next-24h extreme precipitation risk (day t+1) predicted from strictly "
            "<= day t meteorological predictors. Threshold = max(15.0 mm, train-period "
            "95th percentile of wet days >= 1.0 mm) per location."
        ),
        "per_location_train_thresholds": thresholds_meta,
        "split_summary": _summarize_label_by_split(
            out_df, "heavy_rainfall_next_24h_label", include_geo=(geo_holdout_ids is not None)
        ),
        "by_location_year": _summarize_label_by_location_year(
            out_df, "obs_date", "heavy_rainfall_next_24h_label"
        ),
    }


def build_heatwave_dataset(
    weather_df: pd.DataFrame,
    output_start: str = PILOT_START_DATE,
    output_end: str = PILOT_END_DATE,
    geo_holdout_ids: set[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build Heatwave Risk dataset using train-only seasonal baselines and climate-appropriate thresholds."""
    frames: list[pd.DataFrame] = []
    thresholds_meta: dict[str, Any] = {}

    global_splits, baseline_mode = resolve_chronological_splits(
        weather_df["date"], output_start=output_start, output_end=output_end
    )
    weather_df = weather_df.copy()
    weather_df["_split_ref"] = global_splits

    for loc_id, grp in weather_df.groupby("location_id", sort=False):
        g = grp.sort_values("date").copy()
        g["doy"] = g["date"].dt.dayofyear

        train_slice = g[
            (g["date"] >= pd.Timestamp(output_start))
            & (g["date"] <= pd.Timestamp(output_end))
            & (g["_split_ref"] == "train_baseline")
        ][["doy", "temperature_2m_max", "temperature_2m_min"]].dropna()

        doy_p90_tmax: dict[int, float] = {}
        doy_mean_tmax: dict[int, float] = {}
        doy_p50_tmin: dict[int, float] = {}
        for day in range(1, 367):
            diff = np.abs(train_slice["doy"].to_numpy() - day)
            circular_diff = np.minimum(diff, 366 - diff)
            window_rows = train_slice.loc[circular_diff <= 15]
            doy_p90_tmax[day] = float(window_rows["temperature_2m_max"].quantile(0.90))
            doy_mean_tmax[day] = float(window_rows["temperature_2m_max"].mean())
            doy_p50_tmin[day] = float(window_rows["temperature_2m_min"].quantile(0.50))

        g["train_doy_p90_tmax_c"] = g["doy"].map(doy_p90_tmax)
        g["train_doy_mean_tmax_c"] = g["doy"].map(doy_mean_tmax)
        g["train_doy_p50_tmin_c"] = g["doy"].map(doy_p50_tmin)

        g["heat_tmax_threshold_c"] = np.maximum(g["train_doy_p90_tmax_c"], HEATWAVE_TMAX_FLOOR_C)
        g["heat_tmin_threshold_c"] = np.maximum(g["train_doy_p50_tmin_c"], HEATWAVE_TMIN_FLOOR_C)
        hot_day = (g["temperature_2m_max"] >= g["heat_tmax_threshold_c"]) & (
            g["temperature_2m_min"] >= g["heat_tmin_threshold_c"]
        )

        run_groups = (hot_day != hot_day.shift(1)).cumsum()
        run_lengths = hot_day.groupby(run_groups).transform("sum")
        is_hw_day = hot_day & (run_lengths >= HEATWAVE_MIN_CONSECUTIVE_DAYS)

        g["obs_date"] = g["date"]
        g["target_date"] = g["date"] + pd.Timedelta(days=1)
        g["temp_max_c"] = g["temperature_2m_max"]
        g["temp_min_c"] = g["temperature_2m_min"]
        g["apparent_temp_max_c"] = g["apparent_temperature_max"]
        g["temp_max_3d_mean_c"] = g["temperature_2m_max"].rolling(3, min_periods=3).mean()
        g["temp_max_anomaly_vs_train_c"] = g["temperature_2m_max"] - g["train_doy_mean_tmax_c"]
        g["precip_7d_sum_mm"] = g["precipitation_sum"].rolling(7, min_periods=7).sum()
        g["hot_day_flag_obs"] = hot_day.astype(int)

        hot_streak = []
        streak = 0
        for flag in hot_day.tolist():
            streak = streak + 1 if flag else 0
            hot_streak.append(streak)
        g["consecutive_hot_days_to_date"] = hot_streak

        g["is_experimental_heatwave_day_target"] = is_hw_day.shift(-1).astype("float64")
        g["next_24h_tmax_c"] = g["temperature_2m_max"].shift(-1)
        g["target_crosses_split_boundary"] = (
            g["_split_ref"] != g["_split_ref"].shift(-1)
        ).fillna(False)
        g["label_note"] = "experimental_meteorological_label_not_official_warning"

        thresholds_meta[loc_id] = {
            "train_tmax_min_p90_c": round(float(min(doy_p90_tmax.values())), 2),
            "train_tmax_max_p90_c": round(float(max(doy_p90_tmax.values())), 2),
            "train_tmin_min_p50_c": round(float(min(doy_p50_tmin.values())), 2),
            "train_tmin_max_p50_c": round(float(max(doy_p50_tmin.values())), 2),
            "applied_absolute_tmax_floor_c": HEATWAVE_TMAX_FLOOR_C,
            "applied_absolute_tmin_floor_c": HEATWAVE_TMIN_FLOOR_C,
            "min_consecutive_days": HEATWAVE_MIN_CONSECUTIVE_DAYS,
        }
        frames.append(g)

    combined_out = pd.concat(frames, ignore_index=True)
    out, _ = _prepare_output_window(
        combined_out, "obs_date", output_start, output_end, geo_holdout_ids=geo_holdout_ids
    )

    cols = [
        "obs_date",
        "target_date",
        "split",
    ]
    if geo_holdout_ids is not None:
        cols.extend(["geo_split", "is_geographic_holdout", "training_eligible", "model_selection_eligible", "region"])
    cols.extend([
        "location_id",
        "location_name",
        "country",
        "climate_zone",
        "api_latitude",
        "api_longitude",
        "elevation_m",
        "temp_max_c",
        "temp_min_c",
        "apparent_temp_max_c",
        "temp_max_3d_mean_c",
        "temp_max_anomaly_vs_train_c",
        "rh_mean_pct",
        "rh_min_pct",
        "wind_speed_10m_max",
        "pressure_msl_mean_hpa",
        "precip_7d_sum_mm",
        "hot_day_flag_obs",
        "consecutive_hot_days_to_date",
        "heat_tmax_threshold_c",
        "heat_tmin_threshold_c",
        "month_sin",
        "month_cos",
        "next_24h_tmax_c",
        "is_experimental_heatwave_day_target",
        "target_crosses_split_boundary",
        "label_note",
    ])
    out_df = out[cols]
    return out_df, {
        "baseline_mode": baseline_mode,
        "definition": (
            "Experimental meteorological heatwave label (NOT official civil warning): "
            "day t+1 falls in a run of >= 3 consecutive days where Tmax >= max(train-only "
            "+/-15d DOY p90, 28.0°C) AND Tmin >= max(train-only +/-15d DOY p50, 12.0°C)."
        ),
        "per_location_train_thresholds": thresholds_meta,
        "split_summary": _summarize_label_by_split(
            out_df, "is_experimental_heatwave_day_target", include_geo=(geo_holdout_ids is not None)
        ),
        "by_location_year": _summarize_label_by_location_year(
            out_df, "obs_date", "is_experimental_heatwave_day_target"
        ),
    }


def build_ghcn_comparison(
    weather_df: pd.DataFrame,
    ghcn_df: pd.DataFrame,
    output_start: str = PILOT_START_DATE,
    output_end: str = PILOT_END_DATE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare Open-Meteo ERA5 daily values against NOAA GHCN-Daily station observations."""
    station_locs = set(ghcn_df["location_id"].unique()) if len(ghcn_df) > 0 else set()
    weather_sub = weather_df[
        (weather_df["date"] >= pd.Timestamp(output_start))
        & (weather_df["date"] <= pd.Timestamp(output_end))
        & (weather_df["location_id"].isin(station_locs))
    ][
        [
            "date",
            "location_id",
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
        ]
    ].copy()

    merged = pd.merge(weather_sub, ghcn_df, on=["date", "location_id"], how="left")
    summary: dict[str, Any] = {}
    for loc_id, grp in merged.groupby("location_id", sort=False):
        tmax_pair = grp[["temperature_2m_max", "ghcn_tmax_c"]].dropna()
        tmin_pair = grp[["temperature_2m_min", "ghcn_tmin_c"]].dropna()
        prcp_pair = grp[["precipitation_sum", "ghcn_prcp_mm"]].dropna()
        summary[loc_id] = {
            "matched_days_total": int(len(grp)),
            "valid_tmax_pairs": int(len(tmax_pair)),
            "valid_tmin_pairs": int(len(tmin_pair)),
            "valid_prcp_pairs": int(len(prcp_pair)),
            "tmax_mae_c": (
                round(
                    float(np.abs(tmax_pair["temperature_2m_max"] - tmax_pair["ghcn_tmax_c"]).mean()),
                    3,
                )
                if len(tmax_pair) > 0
                else None
            ),
            "tmin_mae_c": (
                round(
                    float(np.abs(tmin_pair["temperature_2m_min"] - tmin_pair["ghcn_tmin_c"]).mean()),
                    3,
                )
                if len(tmin_pair) > 0
                else None
            ),
            "prcp_mae_mm": (
                round(
                    float(np.abs(prcp_pair["precipitation_sum"] - prcp_pair["ghcn_prcp_mm"]).mean()),
                    3,
                )
                if len(prcp_pair) > 0
                else None
            ),
        }
    return merged, summary


def summarize_missingness(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Compute exact null counts and missing-value percentages per column."""
    n = len(df)
    report: dict[str, dict[str, Any]] = {}
    for col in df.columns:
        null_cnt = int(df[col].isna().sum())
        pct = round((null_cnt / n) * 100.0, 4) if n > 0 else 0.0
        report[col] = {"null_count": null_cnt, "missing_pct": pct}
    return report


# ---------------------------------------------------------------------------
# Temporal & Geographic Leakage Verification
# ---------------------------------------------------------------------------
def run_leakage_checks(
    all_weather: pd.DataFrame,
    combined_df: pd.DataFrame,
    flood_ds: pd.DataFrame,
    flood_meta: dict[str, Any],
    rain_ds: pd.DataFrame,
    rain_meta: dict[str, Any],
    heat_ds: pd.DataFrame,
    heat_meta: dict[str, Any],
    output_start: str = PILOT_START_DATE,
    output_end: str = PILOT_END_DATE,
    geo_holdout_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Verify strict chronological order, holdout invariance, and geo-holdout isolation."""
    checks: dict[str, Any] = {}

    for name, df, dcol in [
        ("flood", flood_ds, "date"),
        ("heavy_rainfall", rain_ds, "obs_date"),
        ("heatwave", heat_ds, "obs_date"),
    ]:
        train_dates = pd.to_datetime(df.loc[df["split"] == "train_baseline", dcol])
        if "val" in set(df["split"]) and "test" in set(df["split"]):
            val_dates = pd.to_datetime(df.loc[df["split"] == "val", dcol])
            test_dates = pd.to_datetime(df.loc[df["split"] == "test", dcol])
            checks[f"{name}_chronological_split_valid"] = bool(
                len(train_dates) > 0
                and len(val_dates) > 0
                and len(test_dates) > 0
                and train_dates.max() < val_dates.min()
                and val_dates.max() < test_dates.min()
            )
        else:
            holdout_dates = pd.to_datetime(df.loc[df["split"] != "train_baseline", dcol])
            checks[f"{name}_chronological_split_valid"] = bool(
                len(train_dates) > 0
                and len(holdout_dates) > 0
                and train_dates.max() < holdout_dates.min()
            )

    checks["heavy_rainfall_target_is_next_day"] = bool(
        ((pd.to_datetime(rain_ds["target_date"]) - pd.to_datetime(rain_ds["obs_date"])) == pd.Timedelta(days=1)).all()
    )
    checks["heatwave_target_is_next_day"] = bool(
        ((pd.to_datetime(heat_ds["target_date"]) - pd.to_datetime(heat_ds["obs_date"])) == pd.Timedelta(days=1)).all()
    )

    perturbed_weather = all_weather.copy()
    splits_w, _ = resolve_chronological_splits(
        perturbed_weather["date"], output_start=output_start, output_end=output_end
    )
    non_train_w = perturbed_weather["date"] > perturbed_weather.loc[splits_w == "train_baseline", "date"].max()
    for col in ["temperature_2m_max", "temperature_2m_min", "precipitation_sum", "soil_moisture_0_7cm_mean"]:
        perturbed_weather.loc[non_train_w, col] = perturbed_weather.loc[non_train_w, col] + 500.0

    perturbed_combined = combined_df.copy()
    splits_c, _ = resolve_chronological_splits(
        perturbed_combined["date"], output_start=output_start, output_end=output_end
    )
    non_train_c = perturbed_combined["date"] > perturbed_combined.loc[splits_c == "train_baseline", "date"].max()
    for col in ["river_discharge_m3s", "precipitation_sum", "soil_moisture_0_7cm_mean"]:
        perturbed_combined.loc[non_train_c, col] = perturbed_combined.loc[non_train_c, col] + 500.0

    _, p_flood_meta = build_flood_dataset(
        perturbed_combined, output_start=output_start, output_end=output_end, geo_holdout_ids=geo_holdout_ids
    )
    _, p_rain_meta = build_heavy_rainfall_dataset(
        perturbed_weather, output_start=output_start, output_end=output_end, geo_holdout_ids=geo_holdout_ids
    )
    p_heat_ds, p_heat_meta = build_heatwave_dataset(
        perturbed_weather, output_start=output_start, output_end=output_end, geo_holdout_ids=geo_holdout_ids
    )

    checks["flood_thresholds_invariant_to_holdout"] = (
        flood_meta["per_location_train_thresholds"] == p_flood_meta["per_location_train_thresholds"]
    )
    checks["heavy_rainfall_thresholds_invariant_to_holdout"] = (
        rain_meta["per_location_train_thresholds"] == p_rain_meta["per_location_train_thresholds"]
    )
    checks["heatwave_thresholds_invariant_to_holdout"] = (
        heat_meta["per_location_train_thresholds"] == p_heat_meta["per_location_train_thresholds"]
    )

    train_streak_orig = heat_ds.loc[heat_ds["split"] == "train_baseline", "consecutive_hot_days_to_date"].reset_index(drop=True)
    train_streak_pert = p_heat_ds.loc[p_heat_ds["split"] == "train_baseline", "consecutive_hot_days_to_date"].reset_index(drop=True)
    checks["heatwave_antecedent_streak_invariant_to_holdout"] = bool(train_streak_orig.equals(train_streak_pert))

    if geo_holdout_ids is not None:
        for name, df in [("flood", flood_ds), ("heavy_rainfall", rain_ds), ("heatwave", heat_ds)]:
            ho_train_eligible = int(df.loc[df["geo_split"] == "geo_holdout", "training_eligible"].sum())
            ho_val_eligible = int(df.loc[df["geo_split"] == "geo_holdout", "model_selection_eligible"].sum())
            checks[f"{name}_geo_holdout_excluded_from_train_and_val"] = (ho_train_eligible == 0 and ho_val_eligible == 0)

        geo_train_weather = all_weather[~all_weather["location_id"].isin(geo_holdout_ids)].copy()
        geo_train_comb = combined_df[~combined_df["location_id"].isin(geo_holdout_ids)].copy()
        gt_flood, _ = build_flood_dataset(geo_train_comb, output_start=output_start, output_end=output_end, geo_holdout_ids=geo_holdout_ids)
        gt_rain, _ = build_heavy_rainfall_dataset(geo_train_weather, output_start=output_start, output_end=output_end, geo_holdout_ids=geo_holdout_ids)
        gt_heat, _ = build_heatwave_dataset(geo_train_weather, output_start=output_start, output_end=output_end, geo_holdout_ids=geo_holdout_ids)

        checks["geo_train_invariant_without_geo_holdout"] = bool(
            gt_flood.equals(flood_ds[flood_ds["geo_split"] == "geo_train"].reset_index(drop=True))
            and gt_rain.equals(rain_ds[rain_ds["geo_split"] == "geo_train"].reset_index(drop=True))
            and gt_heat.equals(heat_ds[heat_ds["geo_split"] == "geo_train"].reset_index(drop=True))
        )

    checks["all_leakage_checks_passed"] = all(checks.values())
    return checks


# ---------------------------------------------------------------------------
# Pilot Pipeline Orchestrator (Preserved Intact)
# ---------------------------------------------------------------------------
def run_pilot(refresh: bool = False) -> dict[str, Any]:
    """Execute the Phase 2A calibrated pilot dataset preparation and quality audit."""
    RAW_PILOT_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_PILOT_DIR.mkdir(parents=True, exist_ok=True)

    api_requests_log: list[dict[str, Any]] = []
    weather_validations: list[dict[str, Any]] = []
    flood_validations: list[dict[str, Any]] = []
    ghcn_summaries: list[dict[str, Any]] = []

    weather_frames: list[pd.DataFrame] = []
    flood_frames: list[pd.DataFrame] = []
    ghcn_frames: list[pd.DataFrame] = []

    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        for loc in PILOT_LOCATIONS:
            w_params = {
                "latitude": loc.latitude,
                "longitude": loc.longitude,
                "start_date": FETCH_START_DATE,
                "end_date": FETCH_END_DATE,
                "daily": ",".join(WEATHER_DAILY_VARS),
                "hourly": ",".join(WEATHER_HOURLY_VARS),
                "timezone": "UTC",
            }
            w_payload, w_req_meta = fetch_json_cached(
                client,
                OPEN_METEO_ARCHIVE_URL,
                w_params,
                RAW_PILOT_DIR / "open_meteo_weather" / f"{loc.location_id}.json",
                refresh=refresh,
                polite_delay_s=0.35,
            )
            api_requests_log.append({"source": "open_meteo_weather", "location_id": loc.location_id, **w_req_meta})
            w_df, w_val = parse_open_meteo_weather(loc, w_payload)
            weather_frames.append(w_df)
            weather_validations.append(w_val)

            f_params = {
                "latitude": loc.latitude,
                "longitude": loc.longitude,
                "start_date": FETCH_START_DATE,
                "end_date": FETCH_END_DATE,
                "daily": ",".join(FLOOD_DAILY_VARS),
            }
            f_payload, f_req_meta = fetch_json_cached(
                client,
                OPEN_METEO_FLOOD_URL,
                f_params,
                RAW_PILOT_DIR / "open_meteo_flood" / f"{loc.location_id}.json",
                refresh=refresh,
                polite_delay_s=0.35,
            )
            api_requests_log.append({"source": "open_meteo_flood", "location_id": loc.location_id, **f_req_meta})
            f_df, f_val = parse_open_meteo_flood(loc, f_payload)
            flood_frames.append(f_df)
            flood_validations.append(f_val)

            assert loc.ghcn_station_id is not None
            ghcn_url = f"{NOAA_GHCN_STATION_BASE_URL}/{loc.ghcn_station_id}.csv"
            ghcn_path, g_req_meta = fetch_text_cached(
                client,
                ghcn_url,
                RAW_PILOT_DIR / "ghcn_by_station" / f"{loc.ghcn_station_id}.csv",
                refresh=refresh,
            )
            api_requests_log.append({"source": "noaa_ghcn_daily", "location_id": loc.location_id, **g_req_meta})
            g_df, g_sum = parse_ghcn_station_pilot(loc, ghcn_path)
            ghcn_frames.append(g_df)
            ghcn_summaries.append(g_sum)

    all_weather = pd.concat(weather_frames, ignore_index=True)
    all_flood = pd.concat(flood_frames, ignore_index=True)
    all_ghcn = pd.concat(ghcn_frames, ignore_index=True)
    combined = pd.merge(all_weather, all_flood, on=["location_id", "date"], how="inner")

    flood_ds, flood_label_meta = build_flood_dataset(combined)
    rain_ds, rain_label_meta = build_heavy_rainfall_dataset(all_weather)
    heat_ds, heat_label_meta = build_heatwave_dataset(all_weather)
    ghcn_cmp_ds, ghcn_cmp_summary = build_ghcn_comparison(all_weather, all_ghcn)

    leakage_checks = run_leakage_checks(
        all_weather, combined, flood_ds, flood_label_meta, rain_ds, rain_label_meta, heat_ds, heat_label_meta
    )
    if not leakage_checks["all_leakage_checks_passed"]:
        raise RuntimeError(f"Temporal leakage check failed: {leakage_checks}")

    flood_csv = PROCESSED_PILOT_DIR / "flood_risk_pilot.csv"
    rain_csv = PROCESSED_PILOT_DIR / "heavy_rainfall_pilot.csv"
    heat_csv = PROCESSED_PILOT_DIR / "heatwave_risk_pilot.csv"
    ghcn_csv = PROCESSED_PILOT_DIR / "ghcn_reanalysis_comparison_pilot.csv"

    flood_ds.to_csv(flood_csv, index=False)
    rain_ds.to_csv(rain_csv, index=False)
    heat_ds.to_csv(heat_csv, index=False)
    ghcn_cmp_ds.to_csv(ghcn_csv, index=False)

    manifest_path = RAW_PILOT_DIR / "raw_manifest.json"
    if refresh or not manifest_path.exists():
        raw_manifest = {
            "pipeline_stage": "phase_2a_pilot_raw",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "pilot_locations": [asdict(loc) for loc in PILOT_LOCATIONS],
            "fetch_date_range": {"start": FETCH_START_DATE, "end": FETCH_END_DATE},
            "pilot_output_range": {"start": PILOT_START_DATE, "end": PILOT_END_DATE},
            "attribution": {
                "open_meteo": "Weather & Flood data by Open-Meteo.com (https://open-meteo.com/), Copernicus C3S ERA5 & CEMS GloFAS, CC BY 4.0.",
                "noaa_ghcn_daily": "NOAA Global Historical Climatology Network Daily (noaa-ghcn-pds), CC0-1.0.",
            },
            "api_requests": api_requests_log,
        }
        manifest_path.write_text(json.dumps(raw_manifest, indent=2), encoding="utf-8")

    raw_files = [p for p in RAW_PILOT_DIR.rglob("*") if p.is_file()]
    processed_files = [p for p in PROCESSED_PILOT_DIR.rglob("*") if p.is_file() and p.suffix == ".csv"]
    raw_total_bytes = sum(p.stat().st_size for p in raw_files)
    processed_total_bytes = sum(p.stat().st_size for p in processed_files)

    validation_report = {
        "pipeline_stage": "phase_2a_pilot_calibrated",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "temporal_split_policy": {
            "full_dataset_standard": {
                "train_baseline": f"{FULL_BASELINE_START_DATE}..{FULL_TRAIN_END_DATE}",
                "val": f"{FULL_VAL_START_DATE}..{FULL_VAL_END_DATE}",
                "test": f"{FULL_TEST_START_DATE}..{FULL_TEST_END_DATE}",
            },
            "active_pilot_window": {
                "pilot_start_date": PILOT_START_DATE,
                "pilot_end_date": PILOT_END_DATE,
                "train_baseline_end": PILOT_TRAIN_END_DATE,
                "fetch_buffer_start": FETCH_START_DATE,
                "fetch_buffer_end": FETCH_END_DATE,
                "baseline_mode": flood_label_meta["baseline_mode"],
            },
        },
        "temporal_leakage_checks": leakage_checks,
        "geographic_and_source_validation": {
            "weather_land_checks_and_raw_audit": weather_validations,
            "flood_river_cell_checks_and_raw_audit": flood_validations,
            "ghcn_station_ingest_and_raw_audit": ghcn_summaries,
            "ghcn_vs_open_meteo_comparison": ghcn_cmp_summary,
        },
        "datasets": {
            "flood_risk_pilot": {
                "file": str(flood_csv.relative_to(ML_DIR)),
                "file_bytes": flood_csv.stat().st_size,
                "rows": int(len(flood_ds)),
                "columns": list(flood_ds.columns),
                "positive_label_count": int(flood_ds["proxy_flood_risk_72h_label"].sum()),
                "positive_rate_pct": round(float(flood_ds["proxy_flood_risk_72h_label"].mean() * 100.0), 3),
                "missingness": summarize_missingness(flood_ds),
                "label_methodology": flood_label_meta,
            },
            "heavy_rainfall_pilot": {
                "file": str(rain_csv.relative_to(ML_DIR)),
                "file_bytes": rain_csv.stat().st_size,
                "rows": int(len(rain_ds)),
                "columns": list(rain_ds.columns),
                "positive_label_count": int(rain_ds["heavy_rainfall_next_24h_label"].sum()),
                "positive_rate_pct": round(float(rain_ds["heavy_rainfall_next_24h_label"].mean() * 100.0), 3),
                "missingness": summarize_missingness(rain_ds),
                "label_methodology": rain_label_meta,
            },
            "heatwave_risk_pilot": {
                "file": str(heat_csv.relative_to(ML_DIR)),
                "file_bytes": heat_csv.stat().st_size,
                "rows": int(len(heat_ds)),
                "columns": list(heat_ds.columns),
                "positive_label_count": int(heat_ds["is_experimental_heatwave_day_target"].sum()),
                "positive_rate_pct": round(float(heat_ds["is_experimental_heatwave_day_target"].mean() * 100.0), 3),
                "missingness": summarize_missingness(heat_ds),
                "label_methodology": heat_label_meta,
            },
            "ghcn_reanalysis_comparison_pilot": {
                "file": str(ghcn_csv.relative_to(ML_DIR)),
                "file_bytes": ghcn_csv.stat().st_size,
                "rows": int(len(ghcn_cmp_ds)),
                "missingness": summarize_missingness(ghcn_cmp_ds),
            },
        },
        "storage_summary": {
            "raw_pilot_files_count": len(raw_files),
            "raw_pilot_total_bytes": raw_total_bytes,
            "raw_pilot_total_mb": round(raw_total_bytes / (1024 * 1024), 3),
            "processed_pilot_csv_bytes": processed_total_bytes,
            "processed_pilot_csv_mb": round(processed_total_bytes / (1024 * 1024), 3),
        },
    }

    report_path = PROCESSED_PILOT_DIR / "pilot_validation_report.json"
    report_path.write_text(json.dumps(validation_report, indent=2), encoding="utf-8")
    return validation_report


# ---------------------------------------------------------------------------
# Phase 2B Full-Scale Chunked Collection & Selection Pipeline
# ---------------------------------------------------------------------------
def _load_full_checkpoint() -> dict[str, Any]:
    """Load full-collection checkpoint file if it exists."""
    cp_path = RAW_FULL_DIR / "full_collection_checkpoint.json"
    if cp_path.exists():
        return json.loads(cp_path.read_text(encoding="utf-8"))
    return {
        "updated_at_utc": None,
        "requests": {},
        "failures": [],
    }


def _save_full_checkpoint(cp: dict[str, Any]) -> None:
    """Atomically save full-collection checkpoint JSON."""
    cp_path = RAW_FULL_DIR / "full_collection_checkpoint.json"
    cp_path.parent.mkdir(parents=True, exist_ok=True)
    cp["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    tmp_path = cp_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(cp, indent=2), encoding="utf-8")
    tmp_path.replace(cp_path)


def _clear_failure(cp: dict[str, Any], key: str) -> None:
    """Remove resolved failure entries for a chunk key once successfully cached."""
    cp["failures"] = [f for f in cp.get("failures", []) if f.get("key") != key]


def collect_full_raw_batch(
    batch_size: int = 10,
    batch_index: int | None = None,
    refresh: bool = False,
    sources: set[str] | None = None,
) -> dict[str, Any]:
    """Collect chunked Open-Meteo Weather, Flood, and GHCN-Daily raw data resumable by batch."""
    RAW_FULL_DIR.mkdir(parents=True, exist_ok=True)
    cp = _load_full_checkpoint()
    active_sources = sources if sources is not None else {"weather", "flood", "ghcn"}

    if batch_index is None:
        locations = FULL_CANDIDATE_LOCATIONS
    else:
        start_i = batch_index * batch_size
        end_i = start_i + batch_size
        locations = FULL_CANDIDATE_LOCATIONS[start_i:end_i]

    if not locations:
        raise ValueError(f"Empty batch: batch_index={batch_index}, batch_size={batch_size}")

    batch_failures: list[dict[str, Any]] = []
    batch_requests = 0
    cache_hits = 0
    live_fetches = 0

    with httpx.Client(timeout=35.0, follow_redirects=True) as client:
        for loc in locations:
            for chunk_id, c_start, c_end in FULL_DATE_CHUNKS:
                # 1. Weather chunk
                if "weather" in active_sources:
                    w_key = f"weather:{loc.location_id}:{chunk_id}"
                    w_path = RAW_FULL_DIR / "open_meteo_weather" / loc.location_id / f"{chunk_id}.json"
                    w_params = {
                        "latitude": loc.latitude,
                        "longitude": loc.longitude,
                        "start_date": c_start,
                        "end_date": c_end,
                        "daily": ",".join(WEATHER_DAILY_VARS),
                        "hourly": ",".join(WEATHER_HOURLY_VARS),
                        "timezone": "UTC",
                    }
                    batch_requests += 1
                    try:
                        _, meta = fetch_json_cached(
                            client, OPEN_METEO_ARCHIVE_URL, w_params, w_path, refresh=refresh, polite_delay_s=0.45
                        )
                        cp["requests"][w_key] = {"source": "open_meteo_weather", "location_id": loc.location_id, "chunk_id": chunk_id, **meta}
                        _clear_failure(cp, w_key)
                        if meta["from_cache"]:
                            cache_hits += 1
                        else:
                            live_fetches += 1
                    except Exception as exc:
                        err_rec = {
                            "key": w_key,
                            "source": "open_meteo_weather",
                            "location_id": loc.location_id,
                            "chunk_id": chunk_id,
                            "error": f"{type(exc).__name__}: {str(exc)[:250]}",
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        }
                        batch_failures.append(err_rec)
                        cp["failures"].append(err_rec)
                    _save_full_checkpoint(cp)

                # 2. Flood chunk
                if "flood" in active_sources:
                    f_key = f"flood:{loc.location_id}:{chunk_id}"
                    f_path = RAW_FULL_DIR / "open_meteo_flood" / loc.location_id / f"{chunk_id}.json"
                    f_params = {
                        "latitude": loc.latitude,
                        "longitude": loc.longitude,
                        "start_date": c_start,
                        "end_date": c_end,
                        "daily": ",".join(FLOOD_DAILY_VARS),
                    }
                    batch_requests += 1
                    try:
                        _, meta = fetch_json_cached(
                            client, OPEN_METEO_FLOOD_URL, f_params, f_path, refresh=refresh, polite_delay_s=0.35
                        )
                        cp["requests"][f_key] = {"source": "open_meteo_flood", "location_id": loc.location_id, "chunk_id": chunk_id, **meta}
                        _clear_failure(cp, f_key)
                        if meta["from_cache"]:
                            cache_hits += 1
                        else:
                            live_fetches += 1
                    except Exception as exc:
                        err_rec = {
                            "key": f_key,
                            "source": "open_meteo_flood",
                            "location_id": loc.location_id,
                            "chunk_id": chunk_id,
                            "error": f"{type(exc).__name__}: {str(exc)[:250]}",
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        }
                        batch_failures.append(err_rec)
                        cp["failures"].append(err_rec)
                    _save_full_checkpoint(cp)

            # 3. Selective NOAA GHCN-Daily station CSV
            if "ghcn" in active_sources and loc.ghcn_station_id:
                g_key = f"ghcn:{loc.location_id}:{loc.ghcn_station_id}"
                g_path = RAW_FULL_DIR / "ghcn_by_station" / f"{loc.ghcn_station_id}.csv"
                g_url = f"{NOAA_GHCN_STATION_BASE_URL}/{loc.ghcn_station_id}.csv"
                batch_requests += 1
                try:
                    _, meta = fetch_text_cached(client, g_url, g_path, refresh=refresh)
                    cp["requests"][g_key] = {"source": "noaa_ghcn_daily", "location_id": loc.location_id, "ghcn_station_id": loc.ghcn_station_id, **meta}
                    _clear_failure(cp, g_key)
                    if meta["from_cache"]:
                        cache_hits += 1
                    else:
                        live_fetches += 1
                except Exception as exc:
                    err_rec = {
                        "key": g_key,
                        "source": "noaa_ghcn_daily",
                        "location_id": loc.location_id,
                        "ghcn_station_id": loc.ghcn_station_id,
                        "error": f"{type(exc).__name__}: {str(exc)[:250]}",
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    batch_failures.append(err_rec)
                    cp["failures"].append(err_rec)
                _save_full_checkpoint(cp)

    return {
        "batch_index": batch_index,
        "batch_size": batch_size,
        "locations_in_batch": [l.location_id for l in locations],
        "batch_requests": batch_requests,
        "cache_hits": cache_hits,
        "live_fetches": live_fetches,
        "batch_failures": batch_failures,
        "total_cached_entries": len(cp["requests"]),
    }


def evaluate_and_select_full_locations(
    weather_validations: list[dict[str, Any]],
    flood_validations: list[dict[str, Any]],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Audit full 16-year continuity, land mask, and GloFAS discharge variability for all 39 candidates."""
    w_map = {x["location_id"]: x for x in weather_validations}
    f_map = {x["location_id"]: x for x in flood_validations}

    decisions: list[dict[str, Any]] = []
    selected_ids: list[str] = []

    for loc in FULL_CANDIDATE_LOCATIONS:
        w = w_map[loc.location_id]
        f = f_map[loc.location_id]

        continuity_ok = (
            w["missing_calendar_dates"] == 0
            and f["missing_calendar_dates"] == 0
            and w["daily_duplicate_dates"] == 0
            and f["duplicate_dates"] == 0
        )
        raw_nulls_zero = (
            sum(w["raw_daily_null_counts"].values()) == 0
            and sum(w["raw_hourly_null_counts"].values()) == 0
            and sum(f["raw_flood_null_counts"].values()) == 0
        )
        land_ok = bool(w["land_mask_valid"])
        discharge_coverage_ok = f["non_null_discharge_ratio"] >= FULL_MIN_DISCHARGE_NON_NULL_RATIO
        discharge_var_ok = (
            f["discharge_std_m3s"] >= FULL_MIN_DISCHARGE_STD_M3S
            and (f["discharge_p95_m3s"] or 0.0) >= FULL_MIN_DISCHARGE_P95_M3S
            and f["unique_discharge_values_count"] >= FULL_MIN_UNIQUE_DISCHARGE_VALUES
            and f["nonzero_discharge_days_pct"] >= FULL_MIN_NONZERO_DISCHARGE_DAYS_PCT
        )

        exclusion_reasons: list[str] = []
        if not continuity_ok:
            exclusion_reasons.append("Missing or duplicate calendar dates in 2010-2025 span")
        if not land_ok:
            exclusion_reasons.append("Invalid land soil-moisture mask")
        if not discharge_coverage_ok:
            exclusion_reasons.append(
                f"GloFAS non-null ratio {f['non_null_discharge_ratio']} < {FULL_MIN_DISCHARGE_NON_NULL_RATIO}"
            )
        if not discharge_var_ok:
            exclusion_reasons.append(
                f"Low 16-year GloFAS variability/flow (std={f['discharge_std_m3s']}, "
                f"p95={f['discharge_p95_m3s']}, unique={f['unique_discharge_values_count']}, "
                f"nonzero_pct={f['nonzero_discharge_days_pct']})"
            )

        selected = len(exclusion_reasons) == 0
        if selected:
            selected_ids.append(loc.location_id)

        decisions.append(
            {
                "location_id": loc.location_id,
                "name": loc.name,
                "country": loc.country,
                "region": loc.region,
                "geo_holdout": loc.geo_holdout,
                "flagged_for_full_series_review": loc.flagged_for_full_series_review,
                "continuity_ok": continuity_ok,
                "raw_nulls_zero": raw_nulls_zero,
                "land_mask_valid": land_ok,
                "non_null_discharge_ratio": f["non_null_discharge_ratio"],
                "discharge_min_m3s": f["discharge_min_m3s"],
                "discharge_median_m3s": f["discharge_median_m3s"],
                "discharge_p95_m3s": f["discharge_p95_m3s"],
                "discharge_max_m3s": f["discharge_max_m3s"],
                "discharge_iqr_m3s": f["discharge_iqr_m3s"],
                "discharge_std_m3s": f["discharge_std_m3s"],
                "nonzero_discharge_days_pct": f["nonzero_discharge_days_pct"],
                "unique_discharge_values_count": f["unique_discharge_values_count"],
                "selected_for_final_dataset": selected,
                "exclusion_reasons": exclusion_reasons,
            }
        )

    return selected_ids, decisions


def process_full_cached() -> dict[str, Any]:
    """Audit all 39 cached locations, finalize 32-35 sites, build CSVs, and write Phase 2B reports."""
    PROCESSED_FULL_DIR.mkdir(parents=True, exist_ok=True)
    cp = _load_full_checkpoint()

    weather_frames: list[pd.DataFrame] = []
    flood_frames: list[pd.DataFrame] = []
    ghcn_frames: list[pd.DataFrame] = []
    weather_validations: list[dict[str, Any]] = []
    flood_validations: list[dict[str, Any]] = []
    ghcn_summaries: list[dict[str, Any]] = []

    for loc in FULL_CANDIDATE_LOCATIONS:
        w_chunks: list[dict[str, Any]] = []
        f_chunks: list[dict[str, Any]] = []
        for chunk_id, _, _ in FULL_DATE_CHUNKS:
            w_file = RAW_FULL_DIR / "open_meteo_weather" / loc.location_id / f"{chunk_id}.json"
            f_file = RAW_FULL_DIR / "open_meteo_flood" / loc.location_id / f"{chunk_id}.json"
            if not w_file.exists() or not f_file.exists():
                raise FileNotFoundError(
                    f"Missing raw chunk for {loc.location_id}/{chunk_id}. Run --stage collect first."
                )
            w_chunks.append(json.loads(w_file.read_text(encoding="utf-8")))
            f_chunks.append(json.loads(f_file.read_text(encoding="utf-8")))

        w_merged_payload = merge_open_meteo_chunk_payloads(w_chunks)
        f_merged_payload = merge_open_meteo_chunk_payloads(f_chunks)

        w_df, w_val = parse_open_meteo_weather(
            loc, w_merged_payload, expected_start=FULL_FETCH_START_DATE, expected_end=FULL_FETCH_END_DATE
        )
        f_df, f_val = parse_open_meteo_flood(
            loc, f_merged_payload, expected_start=FULL_FETCH_START_DATE, expected_end=FULL_FETCH_END_DATE
        )
        weather_frames.append(w_df)
        flood_frames.append(f_df)
        weather_validations.append(w_val)
        flood_validations.append(f_val)

        if loc.ghcn_station_id:
            g_file = RAW_FULL_DIR / "ghcn_by_station" / f"{loc.ghcn_station_id}.csv"
            if g_file.exists():
                g_df, g_sum = parse_ghcn_station_pilot(
                    loc, g_file, start_date=FULL_BASELINE_START_DATE, end_date=FULL_TEST_END_DATE
                )
                ghcn_frames.append(g_df)
                ghcn_summaries.append(g_sum)

    # Audit all 39 locations and select final valid set
    selected_ids, selection_decisions = evaluate_and_select_full_locations(
        weather_validations, flood_validations
    )
    selected_set = set(selected_ids)
    selected_locs = [loc for loc in FULL_CANDIDATE_LOCATIONS if loc.location_id in selected_set]
    geo_holdout_ids = {loc.location_id for loc in selected_locs if loc.geo_holdout}

    all_weather = pd.concat(
        [df for df in weather_frames if not df.empty and df["location_id"].iloc[0] in selected_set],
        ignore_index=True,
    )
    all_flood = pd.concat(
        [df for df in flood_frames if not df.empty and df["location_id"].iloc[0] in selected_set],
        ignore_index=True,
    )
    selected_ghcn_frames = [
        df for df in ghcn_frames if not df.empty and df["location_id"].iloc[0] in selected_set
    ]
    all_ghcn = pd.concat(selected_ghcn_frames, ignore_index=True) if selected_ghcn_frames else pd.DataFrame(columns=["date", "location_id", "ghcn_station_id", "ghcn_prcp_mm", "ghcn_tmax_c", "ghcn_tmin_c"])
    combined = pd.merge(all_weather, all_flood, on=["location_id", "date"], how="inner")

    flood_ds, flood_meta = build_flood_dataset(
        combined, output_start=FULL_BASELINE_START_DATE, output_end=FULL_TEST_END_DATE, geo_holdout_ids=geo_holdout_ids
    )
    rain_ds, rain_meta = build_heavy_rainfall_dataset(
        all_weather, output_start=FULL_BASELINE_START_DATE, output_end=FULL_TEST_END_DATE, geo_holdout_ids=geo_holdout_ids
    )
    heat_ds, heat_meta = build_heatwave_dataset(
        all_weather, output_start=FULL_BASELINE_START_DATE, output_end=FULL_TEST_END_DATE, geo_holdout_ids=geo_holdout_ids
    )
    ghcn_cmp_ds, ghcn_cmp_summary = build_ghcn_comparison(
        all_weather, all_ghcn, output_start=FULL_BASELINE_START_DATE, output_end=FULL_TEST_END_DATE
    )

    leakage_checks = run_leakage_checks(
        all_weather,
        combined,
        flood_ds,
        flood_meta,
        rain_ds,
        rain_meta,
        heat_ds,
        heat_meta,
        output_start=FULL_BASELINE_START_DATE,
        output_end=FULL_TEST_END_DATE,
        geo_holdout_ids=geo_holdout_ids,
    )
    if not leakage_checks["all_leakage_checks_passed"]:
        raise RuntimeError(f"Full dataset leakage check failed: {leakage_checks}")

    # Export processed CSVs
    flood_csv = PROCESSED_FULL_DIR / "flood_risk_full.csv"
    rain_csv = PROCESSED_FULL_DIR / "heavy_rainfall_full.csv"
    heat_csv = PROCESSED_FULL_DIR / "heatwave_risk_full.csv"
    ghcn_csv = PROCESSED_FULL_DIR / "ghcn_reanalysis_comparison_full.csv"

    flood_ds.to_csv(flood_csv, index=False)
    rain_ds.to_csv(rain_csv, index=False)
    heat_ds.to_csv(heat_csv, index=False)
    ghcn_cmp_ds.to_csv(ghcn_csv, index=False)

    # 1. Full collection manifest (raw)
    raw_files = [p for p in RAW_FULL_DIR.rglob("*") if p.is_file()]
    raw_total_bytes = sum(p.stat().st_size for p in raw_files)
    full_collection_manifest = {
        "pipeline_stage": "phase_2b_full_raw_collection",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_locations_count": len(FULL_CANDIDATE_LOCATIONS),
        "candidate_locations": [asdict(loc) for loc in FULL_CANDIDATE_LOCATIONS],
        "fetch_date_range": {"start": FULL_FETCH_START_DATE, "end": FULL_FETCH_END_DATE},
        "output_date_range": {"start": FULL_BASELINE_START_DATE, "end": FULL_TEST_END_DATE},
        "date_chunks": [{"chunk_id": cid, "start": s, "end": e} for cid, s, e in FULL_DATE_CHUNKS],
        "attribution": {
            "open_meteo": "Weather & Flood data by Open-Meteo.com (https://open-meteo.com/), Copernicus C3S ERA5 & CEMS GloFAS, CC BY 4.0.",
            "noaa_ghcn_daily": "NOAA Global Historical Climatology Network Daily (noaa-ghcn-pds), CC0-1.0.",
        },
        "raw_storage_summary": {
            "raw_full_files_count": len(raw_files),
            "raw_full_total_bytes": raw_total_bytes,
            "raw_full_total_mb": round(raw_total_bytes / (1024 * 1024), 3),
        },
        "recorded_failures": cp.get("failures", []),
        "total_request_records": len(cp.get("requests", {})),
        "requests": cp.get("requests", {}),
    }
    (RAW_FULL_DIR / "full_collection_manifest.json").write_text(
        json.dumps(full_collection_manifest, indent=2), encoding="utf-8"
    )

    # 2. Per-location coverage report
    per_loc_coverage = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_window": {"start": FULL_BASELINE_START_DATE, "end": FULL_TEST_END_DATE},
        "fetch_window": {"start": FULL_FETCH_START_DATE, "end": FULL_FETCH_END_DATE},
        "locations_evaluated": len(FULL_CANDIDATE_LOCATIONS),
        "weather_coverage": weather_validations,
        "flood_coverage": flood_validations,
        "ghcn_station_coverage": ghcn_summaries,
        "ghcn_vs_open_meteo_comparison": ghcn_cmp_summary,
    }
    (PROCESSED_FULL_DIR / "per_location_coverage_report.json").write_text(
        json.dumps(per_loc_coverage, indent=2), encoding="utf-8"
    )

    # 3. Missing-data & continuity report
    missing_and_continuity = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "silent_zero_imputation_applied": False,
        "synthetic_observations_generated": False,
        "raw_open_meteo_audit": {
            "total_weather_raw_daily_nulls": sum(sum(w["raw_daily_null_counts"].values()) for w in weather_validations),
            "total_weather_raw_hourly_nulls": sum(sum(w["raw_hourly_null_counts"].values()) for w in weather_validations),
            "total_flood_raw_nulls": sum(sum(f["raw_flood_null_counts"].values()) for f in flood_validations),
            "total_missing_calendar_dates_weather": sum(w["missing_calendar_dates"] for w in weather_validations),
            "total_missing_calendar_dates_flood": sum(f["missing_calendar_dates"] for f in flood_validations),
            "total_duplicate_dates_weather": sum(w["daily_duplicate_dates"] for w in weather_validations),
            "total_duplicate_dates_flood": sum(f["duplicate_dates"] for f in flood_validations),
            "total_invalid_tmax_lt_tmin": sum(w["invalid_tmax_lt_tmin_count"] for w in weather_validations),
            "total_invalid_neg_precip": sum(w["invalid_negative_precip_count"] for w in weather_validations),
            "total_invalid_neg_discharge": sum(f["invalid_negative_discharge_count"] for f in flood_validations),
        },
        "processed_dataset_missingness": {
            "flood_risk_full": summarize_missingness(flood_ds),
            "heavy_rainfall_full": summarize_missingness(rain_ds),
            "heatwave_risk_full": summarize_missingness(heat_ds),
            "ghcn_reanalysis_comparison_full": summarize_missingness(ghcn_cmp_ds),
        },
    }
    (PROCESSED_FULL_DIR / "missing_data_and_continuity_report.json").write_text(
        json.dumps(missing_and_continuity, indent=2), encoding="utf-8"
    )

    # 4. Final location selection report
    excluded = [d for d in selection_decisions if not d["selected_for_final_dataset"]]
    flagged_review = [d for d in selection_decisions if d["flagged_for_full_series_review"]]
    region_counts: dict[str, int] = {}
    for loc in selected_locs:
        region_counts[loc.region] = region_counts.get(loc.region, 0) + 1

    final_selection_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_criteria": {
            "continuity_required": True,
            "land_mask_valid_required": True,
            "min_discharge_non_null_ratio": FULL_MIN_DISCHARGE_NON_NULL_RATIO,
            "min_discharge_std_m3s": FULL_MIN_DISCHARGE_STD_M3S,
            "min_discharge_p95_m3s": FULL_MIN_DISCHARGE_P95_M3S,
            "min_unique_discharge_values": FULL_MIN_UNIQUE_DISCHARGE_VALUES,
            "min_nonzero_discharge_days_pct": FULL_MIN_NONZERO_DISCHARGE_DAYS_PCT,
        },
        "counts": {
            "initial_candidates": len(FULL_CANDIDATE_LOCATIONS),
            "final_selected_count": len(selected_locs),
            "excluded_count": len(excluded),
            "geo_train_count": len(selected_locs) - len(geo_holdout_ids),
            "geo_holdout_count": len(geo_holdout_ids),
            "final_selected_by_region": region_counts,
        },
        "flagged_locations_full_series_review": flagged_review,
        "excluded_locations": excluded,
        "selected_location_ids": selected_ids,
        "all_candidate_decisions": selection_decisions,
    }
    (PROCESSED_FULL_DIR / "final_location_selection_report.json").write_text(
        json.dumps(final_selection_report, indent=2), encoding="utf-8"
    )

    # 5. Geographic holdout manifest
    geo_holdout_manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": (
            "Geographic holdout locations are completely excluded from training (training_eligible=False) "
            "and model selection/validation (model_selection_eligible=False). They are reserved strictly "
            "for unseen-location spatial generalization evaluation."
        ),
        "geographic_holdout_ids": sorted(geo_holdout_ids),
        "holdout_locations": [asdict(loc) for loc in selected_locs if loc.location_id in geo_holdout_ids],
        "isolation_checks": {
            k: v for k, v in leakage_checks.items() if "geo" in k or k == "all_leakage_checks_passed"
        },
        "dataset_row_counts": {
            name: {
                "geo_holdout_rows": int((df["geo_split"] == "geo_holdout").sum()),
                "geo_train_rows": int((df["geo_split"] == "geo_train").sum()),
                "training_eligible_rows": int(df["training_eligible"].sum()),
                "model_selection_eligible_rows": int(df["model_selection_eligible"].sum()),
            }
            for name, df in [
                ("flood_risk_full", flood_ds),
                ("heavy_rainfall_full", rain_ds),
                ("heatwave_risk_full", heat_ds),
            ]
        },
    }
    (PROCESSED_FULL_DIR / "geographic_holdout_manifest.json").write_text(
        json.dumps(geo_holdout_manifest, indent=2), encoding="utf-8"
    )

    # 6. Full validation report (master summary)
    processed_csvs = [flood_csv, rain_csv, heat_csv, ghcn_csv]
    processed_total_bytes = sum(p.stat().st_size for p in processed_csvs)

    full_validation_report = {
        "pipeline_stage": "phase_2b_full_processed",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "chronological_splits": {
            "train_baseline": f"{FULL_BASELINE_START_DATE}..{FULL_TRAIN_END_DATE}",
            "val": f"{FULL_VAL_START_DATE}..{FULL_VAL_END_DATE}",
            "test": f"{FULL_TEST_START_DATE}..{FULL_TEST_END_DATE}",
        },
        "location_selection_summary": final_selection_report["counts"],
        "temporal_and_geo_leakage_checks": leakage_checks,
        "datasets": {
            "flood_risk_full": {
                "file": str(flood_csv.relative_to(ML_DIR)),
                "file_bytes": flood_csv.stat().st_size,
                "rows": int(len(flood_ds)),
                "columns": list(flood_ds.columns),
                "positive_label_count": int(flood_ds["proxy_flood_risk_72h_label"].sum()),
                "positive_rate_pct": round(float(flood_ds["proxy_flood_risk_72h_label"].mean() * 100.0), 3),
                "label_methodology": flood_meta,
            },
            "heavy_rainfall_full": {
                "file": str(rain_csv.relative_to(ML_DIR)),
                "file_bytes": rain_csv.stat().st_size,
                "rows": int(len(rain_ds)),
                "columns": list(rain_ds.columns),
                "positive_label_count": int(rain_ds["heavy_rainfall_next_24h_label"].sum()),
                "positive_rate_pct": round(float(rain_ds["heavy_rainfall_next_24h_label"].mean() * 100.0), 3),
                "label_methodology": rain_meta,
            },
            "heatwave_risk_full": {
                "file": str(heat_csv.relative_to(ML_DIR)),
                "file_bytes": heat_csv.stat().st_size,
                "rows": int(len(heat_ds)),
                "columns": list(heat_ds.columns),
                "positive_label_count": int(heat_ds["is_experimental_heatwave_day_target"].sum()),
                "positive_rate_pct": round(float(heat_ds["is_experimental_heatwave_day_target"].mean() * 100.0), 3),
                "label_methodology": heat_meta,
            },
            "ghcn_reanalysis_comparison_full": {
                "file": str(ghcn_csv.relative_to(ML_DIR)),
                "file_bytes": ghcn_csv.stat().st_size,
                "rows": int(len(ghcn_cmp_ds)),
                "station_count": len(ghcn_summaries),
                "ghcn_vs_open_meteo_comparison": ghcn_cmp_summary,
            },
        },
        "storage_summary": {
            "raw_full_files_count": len(raw_files),
            "raw_full_total_bytes": raw_total_bytes,
            "raw_full_total_mb": round(raw_total_bytes / (1024 * 1024), 3),
            "processed_full_csv_bytes": processed_total_bytes,
            "processed_full_csv_mb": round(processed_total_bytes / (1024 * 1024), 3),
        },
    }
    (PROCESSED_FULL_DIR / "full_validation_report.json").write_text(
        json.dumps(full_validation_report, indent=2), encoding="utf-8"
    )
    return full_validation_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run dataset preparation for pilot (Phase 2A) or full-scale (Phase 2B)."
    )
    parser.add_argument(
        "--mode",
        choices=["pilot", "full"],
        default="pilot",
        help="Collection mode: 'pilot' (5 cities, 2023-2024) or 'full' (39->32-35 cities, 2010-2025).",
    )
    parser.add_argument(
        "--stage",
        choices=["collect", "process", "all"],
        default="all",
        help="For full mode: 'collect' fetches raw chunks, 'process' builds datasets/reports from cache.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Number of locations per batch in full collect mode.",
    )
    parser.add_argument(
        "--batch-index",
        type=int,
        default=None,
        help="Zero-based batch index for resumable full collection (omit to collect all).",
    )
    parser.add_argument(
        "--sources",
        type=str,
        default="weather,flood,ghcn",
        help="Comma-separated sources to collect in full mode (weather,flood,ghcn).",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Bypass local raw cache and re-fetch API responses.",
    )
    args = parser.parse_args()

    if args.mode == "pilot":
        report = run_pilot(refresh=args.refresh)
        print(
            json.dumps(
                {
                    "status": "pilot_completed",
                    "temporal_leakage_checks": report["temporal_leakage_checks"],
                    "storage_summary": report["storage_summary"],
                    "datasets": {
                        name: {
                            "rows": info["rows"],
                            "file_bytes": info["file_bytes"],
                            "positive_label_count": info.get("positive_label_count"),
                            "positive_rate_pct": info.get("positive_rate_pct"),
                        }
                        for name, info in report["datasets"].items()
                    },
                },
                indent=2,
            )
        )
        return

    if args.stage in {"collect", "all"}:
        sources_set = {s.strip().lower() for s in args.sources.split(",") if s.strip()}
        collect_res = collect_full_raw_batch(
            batch_size=args.batch_size,
            batch_index=args.batch_index,
            refresh=args.refresh,
            sources=sources_set,
        )
        print(json.dumps({"stage": "collect", **collect_res}, indent=2))
        if args.stage == "collect":
            return

    if args.stage in {"process", "all"}:
        full_rep = process_full_cached()
        print(
            json.dumps(
                {
                    "stage": "process",
                    "location_selection_summary": full_rep["location_selection_summary"],
                    "temporal_and_geo_leakage_checks": full_rep["temporal_and_geo_leakage_checks"],
                    "storage_summary": full_rep["storage_summary"],
                    "datasets": {
                        name: {
                            "rows": info["rows"],
                            "file_bytes": info["file_bytes"],
                            "positive_label_count": info.get("positive_label_count"),
                            "positive_rate_pct": info.get("positive_rate_pct"),
                        }
                        for name, info in full_rep["datasets"].items()
                    },
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
