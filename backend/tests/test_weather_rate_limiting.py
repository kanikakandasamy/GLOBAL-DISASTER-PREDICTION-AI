from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
from threading import Lock
import time

from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy.orm import sessionmaker

from app.api.deps import get_cyclone_service, get_ml_service, get_weather_service
from app.core.config import Settings
from app.db.session import Base, build_engine
from app.main import create_application
from app.services.alert_service import seed_monitored_locations
from app.services.catalog import DEFAULT_MONITORED_LOCATIONS
from app.services.cyclone_service import LiveCycloneService
from app.services.ml_service import MLPredictorService
from app.services.weather_service import ExternalAPIError, LiveWeatherService


def _build_forecast_item(lat: float, lon: float) -> dict:
    dates = [f"2026-12-{day:02d}" for day in range(18, 32)] + [f"2027-01-{day:02d}" for day in range(1, 5)]
    hours = [f"{d}T{h:02d}:00" for d in dates for h in range(24)]
    return {
        "latitude": lat,
        "longitude": lon,
        "elevation": 55.0,
        "timezone": "UTC",
        "daily": {
            "time": dates,
            "temperature_2m_max": [30.0 + (i % 4) for i in range(len(dates))],
            "temperature_2m_min": [19.0 + (i % 3) for i in range(len(dates))],
            "apparent_temperature_max": [32.0 + (i % 4) for i in range(len(dates))],
            "precipitation_sum": [28.0 if i >= len(dates) - 4 else 1.5 for i in range(len(dates))],
            "precipitation_hours": [6.0 for _ in dates],
            "wind_speed_10m_max": [24.0 for _ in dates],
            "wind_gusts_10m_max": [45.0 for _ in dates],
        },
        "hourly": {
            "time": hours,
            "relative_humidity_2m": [82.0 for _ in hours],
            "pressure_msl": [1006.0 for _ in hours],
            "soil_moisture_0_to_1cm": [0.36 for _ in hours],
            "soil_moisture_1_to_3cm": [0.38 for _ in hours],
            "soil_moisture_3_to_9cm": [0.40 for _ in hours],
        },
    }


def _build_flood_item(lat: float, lon: float) -> dict:
    flood_dates = [f"2026-12-{day:02d}" for day in range(10, 32)] + ["2027-01-01", "2027-01-02", "2027-01-03", "2027-01-04"]
    return {
        "latitude": lat,
        "longitude": lon,
        "daily": {
            "time": flood_dates,
            "river_discharge": [14.0 if i >= len(flood_dates) - 5 else 6.0 for i in range(len(flood_dates))],
            "river_discharge_max": [18.0 for _ in flood_dates],
        },
    }


def _make_batch_capable_transport(counts: dict[str, int] | None = None, delay_s: float = 0.0) -> httpx.MockTransport:
    lock = Lock()

    def _handler(request: httpx.Request) -> httpx.Response:
        if delay_s > 0:
            time.sleep(delay_s)
        url = str(request.url)
        lats = [float(x) for x in request.url.params.get("latitude", "0").split(",")]
        lons = [float(x) for x in request.url.params.get("longitude", "0").split(",")]
        if "/forecast" in url:
            with lock:
                if counts is not None:
                    counts["forecast"] = counts.get("forecast", 0) + 1
            items = [_build_forecast_item(lat, lon) for lat, lon in zip(lats, lons)]
            return httpx.Response(200, json=items if len(items) > 1 else items[0])
        if "/flood" in url:
            with lock:
                if counts is not None:
                    counts["flood"] = counts.get("flood", 0) + 1
            items = [_build_flood_item(lat, lon) for lat, lon in zip(lats, lons)]
            return httpx.Response(200, json=items if len(items) > 1 else items[0])
        return httpx.Response(404)

    return httpx.MockTransport(_handler)


def _make_test_app_client(tmp_path: Path, weather_service: LiveWeatherService):
    import app.db.session as db_session

    db_file = tmp_path / "rate_test.db"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    test_engine = build_engine(db_url)
    TestSessionLocal = sessionmaker(bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False)
    orig_engine, orig_session = db_session.engine, db_session.SessionLocal
    db_session.engine = test_engine
    db_session.SessionLocal = TestSessionLocal
    Base.metadata.create_all(bind=test_engine)
    with TestSessionLocal() as db:
        seed_monitored_locations(db, DEFAULT_MONITORED_LOCATIONS)

    settings = Settings(
        DATABASE_URL=db_url,
        ML_ARTIFACTS_DIR=str(Path(__file__).resolve().parents[1] / "app" / "ml_artifacts"),
    )
    app = create_application()
    cyclone_svc = LiveCycloneService(
        settings=settings,
        client=httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"events": []} if "eonet" in str(req.url) else {}))),
    )
    ml_svc = MLPredictorService(settings=settings)

    def _override_db():
        with TestSessionLocal() as db:
            yield db

    app.dependency_overrides[db_session.get_db] = _override_db
    app.dependency_overrides[get_weather_service] = lambda: weather_service
    app.dependency_overrides[get_cyclone_service] = lambda: cyclone_svc
    app.dependency_overrides[get_ml_service] = lambda: ml_svc

    return app, db_session, orig_engine, orig_session


def test_spatial_cache_and_repeat_assessment_dedup():
    counts: dict[str, int] = {}
    settings = Settings(
        DATABASE_URL="",
        OPEN_METEO_MIN_REQUEST_INTERVAL_SECONDS=0.0,
        OPEN_METEO_CACHE_COORD_DECIMALS=2,
        CACHE_TTL_SECONDS=600,
    )
    svc = LiveWeatherService(settings=settings, client=httpx.Client(transport=_make_batch_capable_transport(counts)))

    first = svc.fetch_live_weather_and_flood(25.5941, 85.1376, location_name="Patna, India", location_id="Patna_IN")
    assert first.cache_hit is False
    assert counts == {"forecast": 1, "flood": 1}

    # Slightly shifted coordinates inside the same ~1.1 km cache cell hit the shared cache cleanly
    second = svc.fetch_live_weather_and_flood(25.591, 85.139, location_name="Near Patna", location_id=None)
    assert second.cache_hit is True
    assert second.location_name == "Near Patna"
    assert second.location_id is None
    assert first.location_name == "Patna, India"
    assert counts == {"forecast": 1, "flood": 1}


def test_concurrent_single_flight_deduplication():
    counts: dict[str, int] = {}
    settings = Settings(
        DATABASE_URL="",
        OPEN_METEO_MIN_REQUEST_INTERVAL_SECONDS=0.0,
        OPEN_METEO_CACHE_COORD_DECIMALS=2,
        CACHE_TTL_SECONDS=600,
    )
    svc = LiveWeatherService(
        settings=settings,
        client=httpx.Client(transport=_make_batch_capable_transport(counts, delay_s=0.04)),
    )

    def _worker(_i: int):
        return svc.fetch_live_weather_and_flood(25.5941, 85.1376, location_name="Patna, India", location_id="Patna_IN")

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_worker, range(6)))

    assert len(results) == 6
    assert counts == {"forecast": 1, "flood": 1}
    assert sum(1 for r in results if not r.cache_hit) == 1
    assert sum(1 for r in results if r.cache_hit) == 5


def test_http_429_respects_retry_after_and_succeeds(tmp_path: Path):
    calls = {"forecast": 0, "flood": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/forecast" in url:
            calls["forecast"] += 1
            if calls["forecast"] == 1:
                return httpx.Response(429, headers={"Retry-After": "0.05"}, json={"error": True, "reason": "Rate limit exceeded"})
            return httpx.Response(200, json=_build_forecast_item(25.5941, 85.1376))
        if "/flood" in url:
            calls["flood"] += 1
            return httpx.Response(200, json=_build_flood_item(25.5941, 85.1376))
        return httpx.Response(404)

    settings = Settings(
        DATABASE_URL="",
        OPEN_METEO_MIN_REQUEST_INTERVAL_SECONDS=0.0,
        OPEN_METEO_MAX_RETRIES=2,
        OPEN_METEO_RETRY_BACKOFF_SECONDS=0.01,
        OPEN_METEO_MAX_RETRY_WAIT_SECONDS=2.0,
    )
    svc = LiveWeatherService(settings=settings, client=httpx.Client(transport=httpx.MockTransport(_handler)))
    app, db_session, orig_engine, orig_session = _make_test_app_client(tmp_path, svc)
    try:
        with TestClient(app) as client:
            t0 = time.monotonic()
            resp = client.post("/api/v1/predictions/assess", json={"location_id": "Patna_IN", "save_history": False})
            elapsed = time.monotonic() - t0
            assert resp.status_code == 200
            assert calls["forecast"] == 2
            assert calls["flood"] == 1
            assert elapsed >= 0.04
    finally:
        db_session.engine = orig_engine
        db_session.SessionLocal = orig_session


def test_http_429_long_retry_after_triggers_cooldown_without_retry_spam(tmp_path: Path):
    calls = {"forecast": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["forecast"] += 1
        return httpx.Response(429, headers={"Retry-After": "120"}, text="Too Many Requests")

    settings = Settings(
        DATABASE_URL="",
        OPEN_METEO_MIN_REQUEST_INTERVAL_SECONDS=0.0,
        OPEN_METEO_MAX_RETRIES=3,
        OPEN_METEO_MAX_RETRY_WAIT_SECONDS=1.0,
        OPEN_METEO_MAX_COOLDOWN_SECONDS=300.0,
    )
    svc = LiveWeatherService(settings=settings, client=httpx.Client(transport=httpx.MockTransport(_handler)))
    app, db_session, orig_engine, orig_session = _make_test_app_client(tmp_path, svc)
    try:
        with TestClient(app) as client:
            first = client.post("/api/v1/predictions/assess", json={"location_id": "Patna_IN", "save_history": False})
            assert first.status_code == 429
            assert first.headers.get("retry-after") == "120"
            assert calls["forecast"] == 1  # Failed fast without burning retries

            # Subsequent call must be stopped by cooldown guard without touching Open-Meteo
            second = client.post("/api/v1/predictions/assess", json={"location_id": "Dhaka_BD", "save_history": False})
            assert second.status_code == 429
            assert calls["forecast"] == 1

            # Same for /weather/live endpoint
            w_res = client.get("/api/v1/weather/live?location_id=London_UK")
            assert w_res.status_code == 429
            assert calls["forecast"] == 1
    finally:
        db_session.engine = orig_engine
        db_session.SessionLocal = orig_session


def test_batch_assessment_multi_coordinate_and_partial_station_failure(tmp_path: Path):
    counts: dict[str, int] = {}
    settings = Settings(
        DATABASE_URL="",
        OPEN_METEO_MIN_REQUEST_INTERVAL_SECONDS=0.0,
        OPEN_METEO_BATCH_SIZE=10,
        OPEN_METEO_MAX_RETRIES=0,
    )
    full_svc = LiveWeatherService(settings=settings, client=httpx.Client(transport=_make_batch_capable_transport(counts)))
    app, db_session, orig_engine, orig_session = _make_test_app_client(tmp_path, full_svc)
    try:
        with TestClient(app) as client:
            # 1) Full 35-station scan should use only 4 forecast + 4 flood multi-coordinate requests instead of 70!
            batch1 = client.post("/api/v1/predictions/assess-batch", json={"save_history": False})
            assert batch1.status_code == 200
            b1 = batch1.json()
            assert b1["total_requested"] == 35
            assert b1["succeeded_count"] == 35
            assert b1["failed_count"] == 0
            assert counts == {"forecast": 4, "flood": 4}

            # 2) Immediate re-scan serves all 35 stations strictly from cache with zero upstream calls
            batch2 = client.post("/api/v1/predictions/assess-batch", json={"save_history": False})
            assert batch2.status_code == 200
            b2 = batch2.json()
            assert b2["succeeded_count"] == 35
            assert b2["cache_hits_count"] == 35
            assert counts == {"forecast": 4, "flood": 4}

            # 3) Partial failure isolation: chunk 1 succeeds, chunk 2 hits 429, plus invalid location_id
            partial_calls = {"forecast": 0}

            def _partial_429_handler(request: httpx.Request) -> httpx.Response:
                url = str(request.url)
                lats = [float(x) for x in request.url.params.get("latitude", "0").split(",")]
                lons = [float(x) for x in request.url.params.get("longitude", "0").split(",")]
                if "/forecast" in url:
                    partial_calls["forecast"] += 1
                    if partial_calls["forecast"] == 1:
                        items = [_build_forecast_item(lat, lon) for lat, lon in zip(lats, lons)]
                        return httpx.Response(200, json=items if len(items) > 1 else items[0])
                    return httpx.Response(429, headers={"Retry-After": "90"}, text="Too Many Requests")
                if "/flood" in url:
                    items = [_build_flood_item(lat, lon) for lat, lon in zip(lats, lons)]
                    return httpx.Response(200, json=items if len(items) > 1 else items[0])
                return httpx.Response(404)

            partial_settings = Settings(
                DATABASE_URL="",
                OPEN_METEO_MIN_REQUEST_INTERVAL_SECONDS=0.0,
                OPEN_METEO_BATCH_SIZE=2,
                OPEN_METEO_MAX_RETRIES=0,
                OPEN_METEO_MAX_RETRY_WAIT_SECONDS=1.0,
            )
            partial_svc = LiveWeatherService(
                settings=partial_settings,
                client=httpx.Client(transport=httpx.MockTransport(_partial_429_handler)),
            )
            app.dependency_overrides[get_weather_service] = lambda: partial_svc

            p_res = client.post(
                "/api/v1/predictions/assess-batch",
                json={"location_ids": ["Patna_IN", "Dhaka_BD", "London_UK", "UnknownCity_XX"], "save_history": True},
            )
            assert p_res.status_code == 200
            pdata = p_res.json()
            assert pdata["total_requested"] == 4
            assert pdata["succeeded_count"] == 2
            assert pdata["failed_count"] == 2
            assert pdata["rate_limited"] is True
            assert [r["location_id"] for r in pdata["results"]] == ["Patna_IN", "Dhaka_BD"]
            failed_ids = {f["location_id"]: f["status_code"] for f in pdata["failures"]}
            assert failed_ids == {"London_UK": 429, "UnknownCity_XX": 404}
    finally:
        db_session.engine = orig_engine
        db_session.SessionLocal = orig_session


def test_partial_flood_outage_degrades_without_fabricating_data(tmp_path: Path):
    def _flood_down_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/forecast" in url:
            return httpx.Response(200, json=_build_forecast_item(25.5941, 85.1376))
        if "/flood" in url:
            return httpx.Response(429, headers={"Retry-After": "90"}, text="Flood API rate limit")
        return httpx.Response(404)

    settings = Settings(
        DATABASE_URL="",
        OPEN_METEO_MIN_REQUEST_INTERVAL_SECONDS=0.0,
        OPEN_METEO_MAX_RETRIES=0,
        OPEN_METEO_MAX_RETRY_WAIT_SECONDS=1.0,
    )
    svc = LiveWeatherService(settings=settings, client=httpx.Client(transport=httpx.MockTransport(_flood_down_handler)))
    app, db_session, orig_engine, orig_session = _make_test_app_client(tmp_path, svc)
    try:
        with TestClient(app) as client:
            resp = client.post("/api/v1/predictions/assess", json={"location_id": "Patna_IN", "save_history": False})
            assert resp.status_code == 200
            body = resp.json()
            assert body["latest_telemetry"]["river_discharge_m3s"] is None
            assert body["latest_telemetry"]["river_discharge_anomaly_ratio"] is None
            assert body["latest_telemetry"]["flood_telemetry_available"] is False
            assert "not fabricated" in body["flood"]["label_definition_note"].lower()
            assert any("not fabricated" in d.lower() for d in body["scientific_disclosures"])
            for driver in body["flood"]["top_drivers"]:
                assert math.isfinite(driver["value"])
            # Degraded partial responses must not pollute long-lived cache
            assert len(svc._cache) == 0
    finally:
        db_session.engine = orig_engine
        db_session.SessionLocal = orig_session


def test_batch_unexpected_per_station_parse_error_isolated_and_resolves_waiters(tmp_path: Path):
    import threading

    dhaka_entered = threading.Event()
    proceed_batch = threading.Event()

    def _malformed_middle_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        lats = [float(x) for x in request.url.params.get("latitude", "0").split(",")]
        lons = [float(x) for x in request.url.params.get("longitude", "0").split(",")]
        if "/forecast" in url:
            if len(lats) > 1:
                dhaka_entered.set()
                proceed_batch.wait(timeout=2.0)
            items = []
            for pos, (lat, lon) in enumerate(zip(lats, lons)):
                item = _build_forecast_item(lat, lon)
                # Inject mismatched array lengths (triggers ValueError in pandas DataFrame) for Dhaka (~23.81N)
                if abs(lat - 23.81) < 0.1 or (len(lats) > 1 and pos == 1):
                    item["daily"]["temperature_2m_max"] = [30.0]
                items.append(item)
            return httpx.Response(200, json=items if len(items) > 1 else items[0])
        if "/flood" in url:
            items = [_build_flood_item(lat, lon) for lat, lon in zip(lats, lons)]
            return httpx.Response(200, json=items if len(items) > 1 else items[0])
        return httpx.Response(404)

    settings = Settings(
        DATABASE_URL="",
        OPEN_METEO_MIN_REQUEST_INTERVAL_SECONDS=0.0,
        OPEN_METEO_BATCH_SIZE=10,
        OPEN_METEO_MAX_RETRIES=0,
    )
    svc = LiveWeatherService(settings=settings, client=httpx.Client(transport=httpx.MockTransport(_malformed_middle_handler)))

    targets = [
        {"location_id": "Patna_IN", "location_name": "Patna, India", "latitude": 25.5941, "longitude": 85.1376},
        {"location_id": "Dhaka_BD", "location_name": "Dhaka, Bangladesh", "latitude": 23.8103, "longitude": 90.4125},
        {"location_id": "London_UK", "location_name": "London, UK", "latitude": 51.5072, "longitude": -0.1276},
    ]

    with ThreadPoolExecutor(max_workers=2) as pool:
        batch_future = pool.submit(svc.fetch_batch_weather_and_flood, targets)
        assert dhaka_entered.wait(timeout=2.0)
        # Concurrent waiter on Dhaka joins the batch's in-flight slot before the malformed payload finishes
        waiter_future = pool.submit(
            svc.fetch_live_weather_and_flood,
            23.8103,
            90.4125,
            "Dhaka, Bangladesh",
            "Dhaka_BD",
        )
        time.sleep(0.05)
        proceed_batch.set()

        outcome = batch_future.result(timeout=5.0)
        assert sorted(outcome.responses.keys()) == [0, 2]
        assert list(outcome.failures.keys()) == [1]
        assert outcome.failures[1].status_code == 502

        with pytest.raises(ExternalAPIError) as exc_info:
            waiter_future.result(timeout=5.0)
        assert exc_info.value.status_code == 502

    # End-to-end API route preserves siblings and reports isolated failure cleanly
    svc2 = LiveWeatherService(settings=settings, client=httpx.Client(transport=httpx.MockTransport(_malformed_middle_handler)))
    proceed_batch.set()
    app, db_session, orig_engine, orig_session = _make_test_app_client(tmp_path, svc2)
    try:
        with TestClient(app) as client:
            res = client.post(
                "/api/v1/predictions/assess-batch",
                json={"location_ids": ["Patna_IN", "Dhaka_BD", "London_UK"], "save_history": False},
            )
            assert res.status_code == 200
            data = res.json()
            assert data["succeeded_count"] == 2
            assert data["failed_count"] == 1
            assert [r["location_id"] for r in data["results"]] == ["Patna_IN", "London_UK"]
            assert data["failures"][0]["location_id"] == "Dhaka_BD"
            assert data["failures"][0]["status_code"] == 502
    finally:
        db_session.engine = orig_engine
        db_session.SessionLocal = orig_session


def test_cors_exposes_retry_after_header_on_429(tmp_path: Path):
    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "120"}, text="Too Many Requests")

    settings = Settings(
        DATABASE_URL="",
        OPEN_METEO_MIN_REQUEST_INTERVAL_SECONDS=0.0,
        OPEN_METEO_MAX_RETRIES=0,
        OPEN_METEO_MAX_RETRY_WAIT_SECONDS=1.0,
    )
    svc = LiveWeatherService(settings=settings, client=httpx.Client(transport=httpx.MockTransport(_handler)))
    app, db_session, orig_engine, orig_session = _make_test_app_client(tmp_path, svc)
    try:
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/predictions/assess",
                headers={"Origin": "http://localhost:5173"},
                json={"location_id": "Patna_IN", "save_history": False},
            )
            assert resp.status_code == 429
            assert resp.headers.get("retry-after") == "120"
            assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
            expose = resp.headers.get("access-control-expose-headers", "")
            assert "retry-after" in [h.strip().lower() for h in expose.split(",")]
    finally:
        db_session.engine = orig_engine
        db_session.SessionLocal = orig_session
