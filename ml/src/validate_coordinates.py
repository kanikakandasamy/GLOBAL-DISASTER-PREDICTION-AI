"""Checkpointed coordinate validation script for Phase 2B candidate selection.

Validates Open-Meteo Flood API (2010 and 2024 river-discharge samples) and
Open-Meteo Historical Weather API (2010 land/soil-moisture sample) across
candidate global coordinates.

Features:
- Imports previously verified results from task-245.log if no checkpoint exists yet,
  avoiding unnecessary repeat API calls.
- Saves incremental atomic checkpoints after every completed coordinate so any
  interruption or quota limit preserves completed work.
- Records HTTP failures, null discharge values, zero/flat discharge, and
  missing/zero ocean soil-moisture values cleanly.
- Produces a machine-readable JSON report and a readable Markdown summary.
"""

from __future__ import annotations

import ast
import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

ML_DIR = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = ML_DIR / "data" / "raw" / "coord_validation_checkpoint.json"
REPORT_JSON_PATH = ML_DIR / "data" / "processed" / "candidate_coordinate_validation_report.json"
SUMMARY_MD_PATH = ML_DIR / "data" / "processed" / "candidate_coordinate_validation_summary.md"
TASK_245_LOG_PATH = Path(
    r"C:\Users\kanik\.gemini\antigravity\brain\c93fa8e9-c29b-4e2e-b588-ac29424a75c0\.system_generated\tasks\task-245.log"
)

FLOOD_URL = "https://flood-api.open-meteo.com/v1/flood"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


@dataclass(frozen=True)
class CandidateCoord:
    location_id: str
    region: str
    latitude: float
    longitude: float


CANDIDATE_COORDINATES: list[CandidateCoord] = [
    # Original 36 candidates (tested in task-245)
    CandidateCoord("Patna_IN", "South Asia", 25.5941, 85.1376),
    CandidateCoord("Dhaka_BD", "South Asia", 23.8103, 90.4125),
    CandidateCoord("Guwahati_IN", "South Asia", 26.1445, 91.7362),
    CandidateCoord("Kolkata_IN", "South Asia", 22.5726, 88.3639),
    CandidateCoord("Lahore_PK", "South Asia", 31.5204, 74.3587),
    CandidateCoord("Bangkok_TH", "Southeast Asia", 13.7563, 100.5018),
    CandidateCoord("Hanoi_VN", "Southeast Asia", 21.0285, 105.8542),
    CandidateCoord("HoChiMinh_VN", "Southeast Asia", 10.8231, 106.6297),
    CandidateCoord("Manila_PH", "Southeast Asia", 14.5995, 120.9842),
    CandidateCoord("Jakarta_ID", "Southeast Asia", -6.2088, 106.8456),
    CandidateCoord("Tokyo_JP", "East Asia", 35.6762, 139.6503),
    CandidateCoord("Seoul_KR", "East Asia", 37.5665, 126.9780),
    CandidateCoord("Wuhan_CN", "East Asia", 30.5928, 114.3055),
    CandidateCoord("Khartoum_SD", "Africa", 15.5007, 32.5599),
    CandidateCoord("Niamey_NE", "Africa", 13.5116, 2.1254),
    CandidateCoord("Kinshasa_CD", "Africa", -4.4419, 15.2663),
    CandidateCoord("Nairobi_KE", "Africa", -1.2921, 36.8219),
    CandidateCoord("Johannesburg_ZA", "Africa", -26.2041, 28.0473),
    CandidateCoord("London_UK", "Europe", 51.5074, -0.1278),
    CandidateCoord("Paris_FR", "Europe", 48.8566, 2.3522),
    CandidateCoord("Frankfurt_DE", "Europe", 50.1109, 8.6821),
    CandidateCoord("Seville_ES", "Europe", 37.3891, -5.9845),
    CandidateCoord("Rome_IT", "Europe", 41.9028, 12.4964),
    CandidateCoord("Budapest_HU", "Europe", 47.4979, 19.0402),
    CandidateCoord("NewYork_US", "North America", 40.7812, -73.9665),
    CandidateCoord("Phoenix_US", "North America", 33.4484, -112.0740),
    CandidateCoord("Houston_US", "North America", 29.7604, -95.3698),
    CandidateCoord("StLouis_US", "North America", 38.6270, -90.1994),
    CandidateCoord("Montreal_CA", "North America", 45.5017, -73.5673),
    CandidateCoord("MexicoCity_MX", "North America", 19.4326, -99.1332),
    CandidateCoord("Manaus_BR", "South America", -3.1190, -60.0217),
    CandidateCoord("SaoPaulo_BR", "South America", -23.5505, -46.6333),
    CandidateCoord("Rosario_AR", "South America", -32.9442, -60.6505),
    CandidateCoord("Bogota_CO", "South America", 4.7110, -74.0721),
    CandidateCoord("Brisbane_AU", "Oceania", -27.4705, 153.0260),
    CandidateCoord("Melbourne_AU", "Oceania", -37.8136, 144.9631),
    # Unfinished African replacement candidates
    CandidateCoord("Bamako_ML", "Africa", 12.6392, -8.0029),
    CandidateCoord("Maputo_MZ", "Africa", -25.9692, 32.5732),
    CandidateCoord("AddisAbaba_ET", "Africa", 9.0054, 38.7636),
    CandidateCoord("Brazzaville_CG", "Africa", -4.2634, 15.2429),
    CandidateCoord("Durban_ZA", "Africa", -29.8587, 31.0218),
    CandidateCoord("Kampala_UG", "Africa", 0.3476, 32.5825),
]


def _evaluate_record(
    coord: CandidateCoord,
    q2010: list[float | None],
    q2024: list[float | None],
    soil2010: list[float | None],
    http_statuses: dict[str, int | None],
    errors: list[str],
    source_origin: str,
) -> dict[str, Any]:
    """Evaluate suitability and missing/zero diagnostics for one candidate coordinate."""
    q2010_valid = [v for v in q2010 if v is not None]
    q2024_valid = [v for v in q2024 if v is not None]
    soil_valid = [v for v in soil2010 if v is not None]

    q2010_nulls = len(q2010) - len(q2010_valid)
    q2024_nulls = len(q2024) - len(q2024_valid)
    soil_nulls = len(soil2010) - len(soil_valid)

    max_q2010 = max(q2010_valid) if q2010_valid else None
    max_q2024 = max(q2024_valid) if q2024_valid else None
    max_soil = max(soil_valid) if soil_valid else None

    unsuitable_reasons: list[str] = []
    notes: list[str] = []

    if errors:
        unsuitable_reasons.append(f"HTTP/API error: {'; '.join(errors)}")
    if not q2010 or q2010_nulls > 0:
        unsuitable_reasons.append(f"Null or missing 2010 river discharge (nulls={q2010_nulls})")
    if not q2024 or q2024_nulls > 0:
        unsuitable_reasons.append(f"Null or missing 2024 river discharge (nulls={q2024_nulls})")
    if (max_q2010 is not None and max_q2010 <= 0.0) and (max_q2024 is not None and max_q2024 <= 0.0):
        unsuitable_reasons.append("Dead/flat-zero river discharge cell (0.0 m3/s in 2010 and 2024)")
    elif (max_q2010 is not None and max_q2010 <= 0.0) or (max_q2024 is not None and max_q2024 <= 0.0):
        unsuitable_reasons.append("Zero river discharge across an entire sample window")

    if not soil2010 or soil_nulls > 0:
        unsuitable_reasons.append(f"Null or missing 2010 soil moisture (nulls={soil_nulls})")
    elif max_soil is not None and max_soil <= 0.0:
        unsuitable_reasons.append("Non-land/ocean or zero soil-moisture cell (0.0 m3/m3)")

    if not unsuitable_reasons and max_q2010 is not None and max_q2024 is not None:
        if max(max_q2010, max_q2024) < 0.25:
            notes.append("Low-flow headwater/dry-season sample (<0.25 m3/s in July)")
        if len(set(q2010_valid)) == 1 or len(set(q2024_valid)) == 1:
            notes.append("Constant discharge within 5-day July sample window")

    suitable = len(unsuitable_reasons) == 0
    return {
        **asdict(coord),
        "source_origin": source_origin,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "http_statuses": http_statuses,
        "errors": errors,
        "flood_2010_july_sample": q2010,
        "flood_2024_july_sample": q2024,
        "weather_2010_soil_sample": soil2010,
        "null_counts": {
            "flood_2010": q2010_nulls,
            "flood_2024": q2024_nulls,
            "soil_2010": soil_nulls,
        },
        "suitable": suitable,
        "unsuitable_reasons": unsuitable_reasons,
        "notes": notes,
    }


def load_existing_checkpoint() -> dict[str, dict[str, Any]]:
    """Load checkpoint JSON if present; otherwise seed verified results from task-245.log."""
    if CHECKPOINT_PATH.exists():
        data = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
        return data.get("results_by_id", {})

    seeded: dict[str, dict[str, Any]] = {}
    if not TASK_245_LOG_PATH.exists():
        return seeded

    coord_map = {c.location_id: c for c in CANDIDATE_COORDINATES}
    pattern = re.compile(
        r"^(\S+)\s+\|\s+2010_q=(\[.*?\])\s+\|\s+2024_q=(\[.*?\])\s+\|\s+soil=(\[.*?\])\s*$"
    )
    for line in TASK_245_LOG_PATH.read_text(encoding="utf-8").splitlines():
        m = pattern.match(line.strip())
        if not m:
            continue
        loc_id, q10_raw, q24_raw, soil_raw = m.groups()
        coord = coord_map.get(loc_id)
        if coord is None:
            continue
        q2010 = ast.literal_eval(q10_raw)
        q2024 = ast.literal_eval(q24_raw)
        soil2010 = ast.literal_eval(soil_raw)
        seeded[loc_id] = _evaluate_record(
            coord=coord,
            q2010=q2010,
            q2024=q2024,
            soil2010=soil2010,
            http_statuses={"flood_2010": 200, "flood_2024": 200, "weather_2010": 200},
            errors=[],
            source_origin="seeded_from_task_245_log",
        )
    return seeded


def save_checkpoint(results_by_id: dict[str, dict[str, Any]]) -> None:
    """Atomically write checkpoint JSON to disk."""
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "completed_count": len(results_by_id),
        "results_by_id": results_by_id,
    }
    tmp_path = CHECKPOINT_PATH.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(CHECKPOINT_PATH)


def _get_json_with_retry(
    client: httpx.Client, url: str, params: dict[str, Any], max_retries: int = 3
) -> tuple[int | None, dict[str, Any] | None, str | None]:
    """Execute GET request with retry on transient errors, returning (status, json, error)."""
    for attempt in range(max_retries):
        try:
            resp = client.get(url, params=params)
            if resp.status_code in {429, 500, 502, 503, 504} and attempt < max_retries - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
            if resp.status_code != 200:
                return resp.status_code, None, f"HTTP {resp.status_code}: {resp.text[:160]}"
            data = resp.json()
            if isinstance(data, dict) and data.get("error"):
                return resp.status_code, None, f"API error: {data.get('reason', data)}"
            return resp.status_code, data, None
        except Exception as exc:
            if attempt < max_retries - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
            return None, None, f"{type(exc).__name__}: {str(exc)[:160]}"
    return None, None, "Max retries exceeded"


def probe_single_coordinate(client: httpx.Client, coord: CandidateCoord) -> dict[str, Any]:
    """Probe one candidate coordinate against Flood 2010, Flood 2024, and Weather 2010."""
    errors: list[str] = []
    statuses: dict[str, int | None] = {}

    s1, d1, e1 = _get_json_with_retry(
        client,
        FLOOD_URL,
        {
            "latitude": coord.latitude,
            "longitude": coord.longitude,
            "start_date": "2010-07-01",
            "end_date": "2010-07-05",
            "daily": "river_discharge",
        },
    )
    statuses["flood_2010"] = s1
    if e1:
        errors.append(f"flood_2010 -> {e1}")

    s2, d2, e2 = _get_json_with_retry(
        client,
        FLOOD_URL,
        {
            "latitude": coord.latitude,
            "longitude": coord.longitude,
            "start_date": "2024-07-01",
            "end_date": "2024-07-05",
            "daily": "river_discharge",
        },
    )
    statuses["flood_2024"] = s2
    if e2:
        errors.append(f"flood_2024 -> {e2}")

    s3, d3, e3 = _get_json_with_retry(
        client,
        ARCHIVE_URL,
        {
            "latitude": coord.latitude,
            "longitude": coord.longitude,
            "start_date": "2010-07-01",
            "end_date": "2010-07-02",
            "hourly": "soil_moisture_0_to_7cm",
        },
    )
    statuses["weather_2010"] = s3
    if e3:
        errors.append(f"weather_2010 -> {e3}")

    q2010 = (d1 or {}).get("daily", {}).get("river_discharge", [])
    q2024 = (d2 or {}).get("daily", {}).get("river_discharge", [])
    soil2010 = (d3 or {}).get("hourly", {}).get("soil_moisture_0_to_7cm", [])[:3]

    time.sleep(0.25)
    return _evaluate_record(
        coord=coord,
        q2010=q2010,
        q2024=q2024,
        soil2010=soil2010,
        http_statuses=statuses,
        errors=errors,
        source_origin="live_resumed_probe",
    )


def write_reports(results_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Generate final machine-readable JSON report and readable Markdown summary."""
    ordered = [results_by_id[c.location_id] for c in CANDIDATE_COORDINATES if c.location_id in results_by_id]
    suitable = [r for r in ordered if r["suitable"]]
    unsuitable = [r for r in ordered if not r["suitable"]]
    http_failures = [r for r in ordered if r["errors"]]
    null_discharge = [
        r for r in ordered if r["null_counts"]["flood_2010"] > 0 or r["null_counts"]["flood_2024"] > 0
    ]
    missing_soil = [
        r
        for r in ordered
        if r["null_counts"]["soil_2010"] > 0
        or (r["weather_2010_soil_sample"] and max(v or 0.0 for v in r["weather_2010_soil_sample"]) <= 0.0)
    ]

    region_counts: dict[str, int] = {}
    for r in suitable:
        region_counts[r["region"]] = region_counts.get(r["region"], 0) + 1

    report = {
        "stage": "phase_2b_candidate_coordinate_validation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "total_candidates": len(CANDIDATE_COORDINATES),
            "completed_count": len(ordered),
            "unfinished_count": len(CANDIDATE_COORDINATES) - len(ordered),
            "seeded_from_previous_run": sum(
                1 for r in ordered if r["source_origin"] == "seeded_from_task_245_log"
            ),
            "newly_probed_in_resumed_run": sum(
                1 for r in ordered if r["source_origin"] == "live_resumed_probe"
            ),
            "suitable_count": len(suitable),
            "unsuitable_count": len(unsuitable),
            "http_failure_count": len(http_failures),
            "null_discharge_count": len(null_discharge),
            "missing_or_zero_soil_count": len(missing_soil),
            "suitable_by_region": region_counts,
        },
        "suitable_location_ids": [r["location_id"] for r in suitable],
        "unsuitable_locations": [
            {
                "location_id": r["location_id"],
                "region": r["region"],
                "latitude": r["latitude"],
                "longitude": r["longitude"],
                "reasons": r["unsuitable_reasons"],
                "http_statuses": r["http_statuses"],
            }
            for r in unsuitable
        ],
        "results": ordered,
    }

    REPORT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Build readable Markdown summary
    lines = [
        "# Phase 2B Candidate Coordinate Validation Summary",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Total Candidates Evaluated:** `{report['summary']['completed_count']} / {report['summary']['total_candidates']}`",
        f"- **Seeded from `task-245.log` (not re-queried):** `{report['summary']['seeded_from_previous_run']}`",
        f"- **Newly Probed (resumed unfinished coordinates):** `{report['summary']['newly_probed_in_resumed_run']}`",
        f"- **Suitable Coordinates:** `{report['summary']['suitable_count']}`",
        f"- **Unsuitable Coordinates:** `{report['summary']['unsuitable_count']}`",
        f"- **HTTP Failures:** `{report['summary']['http_failure_count']}`",
        "",
        "## Regional Breakdown (Suitable)",
        "",
    ]
    for region, count in sorted(region_counts.items()):
        lines.append(f"- **{region}:** {count}")

    lines.extend(["", "## Unsuitable / Failed Coordinates", ""])
    if not unsuitable:
        lines.append("- None")
    else:
        for u in unsuitable:
            lines.append(
                f"- **`{u['location_id']}`** ({u['region']}, `{u['latitude']}, {u['longitude']}`): "
                + "; ".join(u["unsuitable_reasons"])
            )

    lines.extend(
        [
            "",
            "## All Candidate Validation Results",
            "",
            "| Location ID | Region | Lat, Lon | Source | 2010 Discharge Sample (m³/s) | 2024 Discharge Sample (m³/s) | 2010 Soil Sample (m³/m³) | Status / Notes |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for r in ordered:
        status = "Suitable" if r["suitable"] else "Unsuitable"
        extra = "; ".join(r["unsuitable_reasons"] or r["notes"])
        status_col = f"{status} ({extra})" if extra else status
        lines.append(
            f"| `{r['location_id']}` | {r['region']} | `{r['latitude']}, {r['longitude']}` | "
            f"`{r['source_origin']}` | `{r['flood_2010_july_sample']}` | "
            f"`{r['flood_2024_july_sample']}` | `{r['weather_2010_soil_sample']}` | {status_col} |"
        )

    SUMMARY_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    results_by_id = load_existing_checkpoint()
    save_checkpoint(results_by_id)

    unfinished = [
        c
        for c in CANDIDATE_COORDINATES
        if c.location_id not in results_by_id or bool(results_by_id[c.location_id].get("errors"))
    ]
    print(
        f"Loaded {len(results_by_id)} completed coordinates; "
        f"{len(unfinished)} unfinished coordinates remaining."
    )

    if unfinished:
        with httpx.Client(timeout=20.0) as client:
            for coord in unfinished:
                rec = probe_single_coordinate(client, coord)
                results_by_id[coord.location_id] = rec
                save_checkpoint(results_by_id)
                print(
                    f"Probed {coord.location_id}: suitable={rec['suitable']}, "
                    f"statuses={rec['http_statuses']}, errors={rec['errors']}"
                )

    report = write_reports(results_by_id)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
