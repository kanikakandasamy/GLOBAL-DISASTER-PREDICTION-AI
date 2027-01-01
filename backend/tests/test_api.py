import os
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_cyclone_service, get_ml_service, get_weather_service
from app.core.config import Settings
from app.db.session import Base, build_engine
from app.main import create_application
from app.services.alert_service import seed_monitored_locations
from app.services.catalog import DEFAULT_MONITORED_LOCATIONS
from app.services.cyclone_service import LiveCycloneService
from app.services.ml_service import MLPredictorService
from app.services.weather_service import LiveWeatherService


def _mock_open_meteo_transport(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    dates = [f"2026-12-{day:02d}" for day in range(15, 32)] + [f"2027-01-{day:02d}" for day in range(1, 5)]
    if "/forecast" in url:
        hours = []
        for d in dates:
            hours.extend([f"{d}T{h:02d}:00" for h in range(24)])
        return httpx.Response(
            200,
            json={
                "latitude": 25.6,
                "longitude": 85.1,
                "elevation": 55.0,
                "timezone": "UTC",
                "daily": {
                    "time": dates,
                    "temperature_2m_max": [29.0 + (i % 4) for i in range(len(dates))],
                    "temperature_2m_min": [18.0 + (i % 3) for i in range(len(dates))],
                    "apparent_temperature_max": [31.0 + (i % 4) for i in range(len(dates))],
                    "precipitation_sum": [35.0 if i >= len(dates) - 8 else 1.0 for i in range(len(dates))],
                    "precipitation_hours": [8.0 for _ in dates],
                    "wind_speed_10m_max": [32.0 for _ in dates],
                    "wind_gusts_10m_max": [62.0 for _ in dates],
                },
                "hourly": {
                    "time": hours,
                    "relative_humidity_2m": [88.0 for _ in hours],
                    "pressure_msl": [1002.0 for _ in hours],
                    "soil_moisture_0_to_1cm": [0.42 for _ in hours],
                    "soil_moisture_1_to_3cm": [0.43 for _ in hours],
                    "soil_moisture_3_to_9cm": [0.45 for _ in hours],
                },
            },
        )
    if "/flood" in url:
        flood_dates = [f"2026-12-{day:02d}" for day in range(5, 32)] + ["2027-01-01", "2027-01-02", "2027-01-03", "2027-01-04"]
        return httpx.Response(
            200,
            json={
                "latitude": 25.58,
                "longitude": 85.12,
                "daily": {
                    "time": flood_dates,
                    "river_discharge": [18.0 if i >= len(flood_dates) - 6 else 6.0 for i in range(len(flood_dates))],
                    "river_discharge_mean": [15.0 for _ in flood_dates],
                    "river_discharge_max": [22.0 for _ in flood_dates],
                },
            },
        )
    return httpx.Response(404)


def _mock_cyclone_transport(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if "gdacs.org" in url:
        rss_xml = """<?xml version="1.0" encoding="utf-8"?>
        <rss version="2.0" xmlns:gdacs="http://www.gdacs.org" xmlns:georss="http://www.georss.org/georss">
          <channel>
            <item>
              <title>Green Tropical Cyclone ALERT - Test Cyclone</title>
              <link>https://www.gdacs.org/report.aspx?eventid=1</link>
              <guid>TC-TEST-1</guid>
              <pubDate>Fri, 01 Jan 2027 12:00:00 GMT</pubDate>
              <gdacs:eventtype>TC</gdacs:eventtype>
              <gdacs:alertlevel>Orange</gdacs:alertlevel>
              <gdacs:iscurrent>true</gdacs:iscurrent>
              <gdacs:severity>Category 2 (75 kts)</gdacs:severity>
              <georss:point>14.5 129.0</georss:point>
            </item>
          </channel>
        </rss>"""
        return httpx.Response(200, text=rss_xml)
    if "eonet.gsfc.nasa.gov" in url:
        return httpx.Response(
            200,
            json={
                "events": [
                    {
                        "id": "EONET_TEST_99",
                        "title": "Tropical Storm Alpha",
                        "closed": None,
                        "link": "https://eonet.gsfc.nasa.gov/api/v3/events/EONET_TEST_99",
                        "geometry": [
                            {
                                "date": "2027-01-01T06:00:00Z",
                                "type": "Point",
                                "coordinates": [128.5, 13.8],
                                "magnitudeValue": 55.0,
                                "magnitudeUnit": "kts",
                            }
                        ],
                    }
                ]
            },
        )
    return httpx.Response(404)


@pytest.fixture()
def api_client(tmp_path: Path):
    db_file = tmp_path / "test_disaster_ew.db"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"

    # Temporarily point database session helpers cleanly to isolated test DB
    import app.db.session as db_session
    from sqlalchemy.orm import sessionmaker

    test_engine = build_engine(db_url)
    TestSessionLocal = sessionmaker(bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False)
    orig_engine, orig_session = db_session.engine, db_session.SessionLocal
    db_session.engine = test_engine
    db_session.SessionLocal = TestSessionLocal
    Base.metadata.create_all(bind=test_engine)
    with TestSessionLocal() as db:
        seed_monitored_locations(db, DEFAULT_MONITORED_LOCATIONS)

    settings = Settings(DATABASE_URL=db_url, ML_ARTIFACTS_DIR=str(Path(__file__).resolve().parents[1] / "app" / "ml_artifacts"))
    app = create_application()

    weather_svc = LiveWeatherService(settings=settings, client=httpx.Client(transport=httpx.MockTransport(_mock_open_meteo_transport)))
    cyclone_svc = LiveCycloneService(settings=settings, client=httpx.Client(transport=httpx.MockTransport(_mock_cyclone_transport)))
    ml_svc = MLPredictorService(settings=settings)

    def _override_db():
        with TestSessionLocal() as db:
            yield db

    app.dependency_overrides[db_session.get_db] = _override_db
    app.dependency_overrides[get_weather_service] = lambda: weather_svc
    app.dependency_overrides[get_cyclone_service] = lambda: cyclone_svc
    app.dependency_overrides[get_ml_service] = lambda: ml_svc

    with TestClient(app) as client:
        yield client, ml_svc

    db_session.engine = orig_engine
    db_session.SessionLocal = orig_session


def test_health_and_locations(api_client):
    client, _ = api_client
    h = client.get("/health")
    assert h.status_code == 200
    body = h.json()
    assert body["database_connected"] is True
    assert body["status"] in {"ok", "degraded"}

    locs = client.get("/api/v1/locations")
    assert locs.status_code == 200
    data = locs.json()
    assert data["total_count"] == 35
    assert data["geo_holdout_count"] == 6


def test_live_weather_and_assessment_persistence(api_client):
    client, _ = api_client
    w = client.get("/api/v1/weather/live?location_id=Patna_IN")
    assert w.status_code == 200
    w_json = w.json()
    assert w_json["location_id"] == "Patna_IN"
    assert len(w_json["daily_series"]) > 5

    res = client.post("/api/v1/predictions/assess", json={"location_id": "Patna_IN", "save_history": True})
    assert res.status_code == 200
    pred = res.json()
    assert pred["mode"] == "live_assessment"
    assert pred["assessment_id"] is not None
    assert 0.0 <= pred["flood"]["probability"] <= 1.0
    assert 0.0 <= pred["heavy_rainfall"]["probability"] <= 1.0
    assert 0.0 <= pred["heatwave"]["probability"] <= 1.0

    hist = client.get("/api/v1/predictions/history")
    assert hist.status_code == 200
    assert hist.json()["total_records"] >= 1


def test_scenario_simulation_and_validation(api_client):
    client, _ = api_client
    bad = client.post("/api/v1/predictions/assess", json={"latitude": 120.0, "longitude": 10.0})
    assert bad.status_code == 422

    sim = client.post(
        "/api/v1/predictions/simulate",
        json={
            "location_name": "Extreme Monsoon Test",
            "precip_1d_mm": 120.0,
            "precip_3d_sum_mm": 260.0,
            "soil_moisture_0_7cm_mean": 0.48,
            "river_discharge_anomaly_ratio": 5.2,
            "save_history": True,
        },
    )
    assert sim.status_code == 200
    s_json = sim.json()
    assert s_json["mode"] == "scenario_simulation"
    assert s_json["alerts_generated_count"] == 0
    assert any("Scenario Simulation Mode" in d for d in s_json["scientific_disclosures"])


def test_cyclones_alerts_and_models_status(api_client):
    client, _ = api_client
    cyc = client.get("/api/v1/cyclones/live")
    assert cyc.status_code == 200
    c_json = cyc.json()
    assert c_json["feed_status"] == "live"
    assert c_json["active_count"] == 2
    assert c_json["gdacs_count"] == 1
    assert c_json["nasa_eonet_count"] == 1

    # Verify alert creation and lifecycle update
    assess = client.post("/api/v1/predictions/assess", json={"location_id": "Dhaka_BD", "save_history": True})
    assert assess.status_code == 200
    assert assess.json()["alerts_generated_count"] >= 1

    alerts = client.get("/api/v1/alerts?status=active")
    assert alerts.status_code == 200
    alerts_data = alerts.json()
    assert alerts_data["active_count"] >= 1
    first_alert_id = alerts_data["alerts"][0]["id"]

    patch_res = client.patch(
        f"/api/v1/alerts/{first_alert_id}",
        json={"status": "acknowledged", "acknowledged_note": "Reviewed by test suite"},
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["status"] == "acknowledged"
    assert patch_res.json()["acknowledged_note"] == "Reviewed by test suite"

    models = client.get("/api/v1/models/status")
    assert models.status_code == 200
    assert "attributions" in models.json()

    ov = client.get("/api/v1/overview")
    assert ov.status_code == 200
    assert ov.json()["monitored_locations_count"] == 35


def test_custom_coordinate_and_upstream_failure_handling(tmp_path: Path):
    import app.db.session as db_session
    from sqlalchemy.orm import sessionmaker

    db_file = tmp_path / "err_test.db"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    test_engine = build_engine(db_url)
    TestSessionLocal = sessionmaker(bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False)
    orig_engine, orig_session = db_session.engine, db_session.SessionLocal
    db_session.engine = test_engine
    db_session.SessionLocal = TestSessionLocal
    Base.metadata.create_all(bind=test_engine)

    settings = Settings(DATABASE_URL=db_url, ML_ARTIFACTS_DIR=str(tmp_path / "no_artifacts"))
    app = create_application()

    # Good custom coordinate mock
    good_svc = LiveWeatherService(settings=settings, client=httpx.Client(transport=httpx.MockTransport(_mock_open_meteo_transport)))
    bad_svc = LiveWeatherService(
        settings=settings,
        client=httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(503, text="Upstream down"))),
    )

    def _override_db():
        with TestSessionLocal() as db:
            yield db

    app.dependency_overrides[db_session.get_db] = _override_db
    app.dependency_overrides[get_weather_service] = lambda: good_svc
    app.dependency_overrides[get_ml_service] = lambda: MLPredictorService(settings=settings)

    with TestClient(app) as client:
        ok_coord = client.post(
            "/api/v1/predictions/assess",
            json={"latitude": 19.076, "longitude": 72.8777, "location_name": "Mumbai Point"},
        )
        assert ok_coord.status_code == 200
        assert ok_coord.json()["location_name"] == "Mumbai Point"
        assert ok_coord.json()["model_is_prototype"] is True

        app.dependency_overrides[get_weather_service] = lambda: bad_svc
        fail_coord = client.post(
            "/api/v1/predictions/assess",
            json={"latitude": 19.076, "longitude": 72.8777},
        )
        assert fail_coord.status_code == 502

    db_session.engine = orig_engine
    db_session.SessionLocal = orig_session


def test_ml_service_with_trained_pilot_artifacts(tmp_path: Path):
    pilot_report = Path(__file__).resolve().parents[2] / "ml" / "data" / "processed" / "pilot" / "pilot_validation_report.json"
    if not pilot_report.exists():
        pytest.skip("Gitignored pilot CSVs absent in CI checkout.")
    import sys
    ml_src = Path(__file__).resolve().parents[2] / "ml" / "src"
    if str(ml_src) not in sys.path:
        sys.path.insert(0, str(ml_src))
    from train import run_training_pipeline

    run_training_pipeline(mode="pilot", artifacts_dir=tmp_path)
    settings = Settings(DATABASE_URL="", ML_ARTIFACTS_DIR=str(tmp_path))
    svc = MLPredictorService(settings=settings)
    assert svc.models_loaded is True

    w_svc = LiveWeatherService(settings=settings, client=httpx.Client(transport=httpx.MockTransport(_mock_open_meteo_transport)))
    live_weather = w_svc.fetch_live_weather_and_flood(latitude=25.59, longitude=85.14, location_id="Patna_IN", location_name="Patna, India")
    flood, rain, heat, _ = svc.predict_live(live_weather)
    assert flood.is_prototype is False
    assert rain.is_prototype is False
    assert heat.is_prototype is False
    assert 0.0 <= flood.probability <= 1.0
    assert 0.0 <= rain.probability <= 1.0
    assert 0.0 <= heat.probability <= 1.0


def test_production_full_ml_artifacts_loaded():
    """Verify full-scale 2010-2025 trained artifacts load cleanly with real evaluation metrics."""
    artifacts_dir = Path(__file__).resolve().parents[1] / "app" / "ml_artifacts"
    if not (artifacts_dir / "flood_model.joblib").exists():
        pytest.skip("Full artifacts not generated yet.")
    settings = Settings(DATABASE_URL="", ML_ARTIFACTS_DIR=str(artifacts_dir))
    svc = MLPredictorService(settings=settings)
    assert svc.models_loaded is True
    assert svc.evaluation_report.get("training_mode") == "full"
    assert len(svc.evaluation_report.get("ghcn_cross_validation", {}).get("stations", {})) == 14
    w_svc = LiveWeatherService(settings=settings, client=httpx.Client(transport=httpx.MockTransport(_mock_open_meteo_transport)))
    live_weather = w_svc.fetch_live_weather_and_flood(latitude=25.59, longitude=85.14, location_id="Patna_IN", location_name="Patna, India")
    flood, rain, heat, _ = svc.predict_live(live_weather)
    assert flood.is_prototype is False
    assert rain.is_prototype is False
    assert heat.is_prototype is False
