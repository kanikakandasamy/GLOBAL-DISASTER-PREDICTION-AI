import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.core.config import Settings, get_settings
from app.schemas.common import FeatureDriver, RiskLevel
from app.schemas.predictions import HazardPredictionDetail, ScenarioSimulationRequest
from app.schemas.weather import LiveWeatherResponse
from app.services.catalog import haversine_km

FEATURE_UNITS_AND_LABELS: dict[str, tuple[str, str]] = {
    "elevation_m": ("Elevation", "m"),
    "precip_1d_mm": ("24h Precipitation", "mm"),
    "precip_3d_sum_mm": ("3-Day Cumulative Rain", "mm"),
    "precip_7d_sum_mm": ("7-Day Cumulative Rain", "mm"),
    "precip_14d_sum_mm": ("14-Day Cumulative Rain", "mm"),
    "precipitation_hours": ("Precipitation Duration", "h"),
    "soil_moisture_0_7cm_mean": ("Mean Soil Moisture (0-7cm)", "m³/m³"),
    "soil_moisture_0_7cm_max": ("Max Soil Moisture (0-7cm)", "m³/m³"),
    "rh_mean_pct": ("Mean Relative Humidity", "%"),
    "rh_min_pct": ("Min Relative Humidity", "%"),
    "pressure_msl_mean_hpa": ("Mean Sea-Level Pressure", "hPa"),
    "pressure_msl_min_hpa": ("Min Sea-Level Pressure", "hPa"),
    "river_discharge_m3s": ("GloFAS River Discharge", "m³/s"),
    "river_discharge_max_m3s": ("GloFAS Max Discharge", "m³/s"),
    "river_discharge_3d_mean_m3s": ("3-Day Mean Discharge", "m³/s"),
    "river_discharge_change_1d_m3s": ("24h Discharge Change", "m³/s"),
    "river_discharge_anomaly_ratio": ("Discharge Anomaly Ratio", "x median"),
    "month_sin": ("Seasonal Cycle (sin)", ""),
    "month_cos": ("Seasonal Cycle (cos)", ""),
    "temp_max_c_lag0": ("Daily Max Temperature", "°C"),
    "temp_min_c_lag0": ("Daily Min Temperature", "°C"),
    "rh_mean_pct_lag0": ("Mean Relative Humidity", "%"),
    "rh_min_pct_lag0": ("Min Relative Humidity", "%"),
    "pressure_msl_mean_hpa_lag0": ("Mean Sea-Level Pressure", "hPa"),
    "pressure_msl_min_hpa_lag0": ("Min Sea-Level Pressure", "hPa"),
    "pressure_drop_24h_hpa": ("24h Pressure Change", "hPa"),
    "wind_speed_max_kmh_lag0": ("Max Wind Speed (10m)", "km/h"),
    "wind_gusts_max_kmh_lag0": ("Max Wind Gusts (10m)", "km/h"),
    "precip_1d_mm_lag0": ("24h Precipitation", "mm"),
    "precip_3d_sum_mm_lag0": ("3-Day Cumulative Rain", "mm"),
    "precip_hours_lag0": ("Precipitation Hours", "h"),
    "soil_moisture_0_7cm_mean_lag0": ("Mean Soil Moisture (0-7cm)", "m³/m³"),
    "regional_heavy_rain_threshold_mm": ("Regional Heavy-Rain Threshold", "mm"),
    "temp_max_c": ("Daily Max Temperature", "°C"),
    "temp_min_c": ("Daily Min Temperature", "°C"),
    "apparent_temp_max_c": ("Apparent Heat Index Max", "°C"),
    "temp_max_3d_mean_c": ("3-Day Mean Tmax", "°C"),
    "temp_max_anomaly_vs_train_c": ("Tmax Anomaly vs Climatology", "°C"),
    "wind_speed_10m_max": ("Max Wind Speed (10m)", "km/h"),
    "hot_day_flag_obs": ("Hot Threshold Exceeded Today", "flag"),
    "consecutive_hot_days_to_date": ("Consecutive Hot Days", "days"),
    "heat_tmax_threshold_c": ("Local Heatwave Tmax Threshold", "°C"),
    "heat_tmin_threshold_c": ("Local Heatwave Tmin Threshold", "°C"),
}

ARTIFACT_FILENAMES = {
    "flood": "flood_model.joblib",
    "heavy_rainfall": "heavy_rainfall_model.joblib",
    "heatwave": "heatwave_model.joblib",
}


def classify_risk_level(probability: float, decision_threshold: float = 0.5) -> RiskLevel:
    """Convert calibrated hazard probability into an actionable risk tier anchored to validation threshold."""
    high_cut = max(0.05, min(0.70, float(decision_threshold)))
    crit_cut = min(0.88, max(0.35 if high_cut >= 0.18 else 0.15, high_cut * 2.2))
    mod_cut = max(0.02, high_cut * 0.5)
    if probability >= crit_cut:
        return "Critical"
    if probability >= high_cut:
        return "High"
    if probability >= mod_cut:
        return "Moderate"
    return "Low"


class MLPredictorService:
    """Loads trained Scikit-learn hazard models and performs multi-hazard risk scoring."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.artifacts_dir: Path = self.settings.ml_artifacts_path
        self.bundles: dict[str, dict[str, Any]] = {}
        self.registry: dict[str, Any] = {}
        self.evaluation_report: dict[str, Any] = {}
        self.baselines: dict[str, Any] = {}
        self.models_loaded: bool = False
        self.load_artifacts()

    def load_artifacts(self) -> None:
        """Load serialized joblib pipelines and evaluation metadata if present."""
        self.bundles.clear()
        self.registry = {}
        self.evaluation_report = {}
        self.baselines = {}

        if self.artifacts_dir.exists():
            reg_path = self.artifacts_dir / "model_registry.json"
            eval_path = self.artifacts_dir / "evaluation_report.json"
            base_path = self.artifacts_dir / "location_baselines.json"
            if reg_path.exists():
                self.registry = json.loads(reg_path.read_text(encoding="utf-8"))
            if eval_path.exists():
                self.evaluation_report = json.loads(eval_path.read_text(encoding="utf-8"))
            if base_path.exists():
                self.baselines = json.loads(base_path.read_text(encoding="utf-8"))

            for hazard, filename in ARTIFACT_FILENAMES.items():
                artifact_path = self.artifacts_dir / filename
                if artifact_path.exists():
                    self.bundles[hazard] = joblib.load(artifact_path)

        self.models_loaded = len(self.bundles) == len(ARTIFACT_FILENAMES)

    def _resolve_climatology(
        self,
        location_id: str | None,
        latitude: float,
        longitude: float,
        day_of_year: int,
        recent_30d_median_discharge: float,
    ) -> dict[str, float]:
        """Resolve historical baseline parameters from curated baselines or nearest station."""
        per_loc = self.baselines.get("locations", {})
        loc_entry = per_loc.get(location_id) if location_id else None

        if loc_entry is None and per_loc:
            # Find geographically nearest station from training-calibrated catalog
            best_dist = float("inf")
            for candidate in per_loc.values():
                if candidate.get("geo_holdout"):
                    continue
                d = haversine_km(latitude, longitude, float(candidate["latitude"]), float(candidate["longitude"]))
                if d < best_dist:
                    best_dist = d
                    loc_entry = candidate

        if loc_entry is None:
            return {
                "discharge_median_m3s": recent_30d_median_discharge if recent_30d_median_discharge > 0 else 5.0,
                "heavy_rain_threshold_mm": 35.0,
                "doy_mean_tmax_c": 26.0,
                "heat_tmax_threshold_c": 32.0,
                "heat_tmin_threshold_c": 20.0,
            }

        # Monthly DOY lookup fallback stored cleanly as 12 monthly climatology buckets
        month_idx = str(max(1, min(12, int((day_of_year - 1) // 30.5) + 1)))
        monthly = loc_entry.get("monthly_heat_climatology", {}).get(month_idx, {})
        q_med = float(loc_entry.get("train_discharge_median_m3s", 0.0))
        if location_id not in per_loc and recent_30d_median_discharge > 0:
            q_med = recent_30d_median_discharge

        return {
            "discharge_median_m3s": q_med if q_med > 0 else 1e-6,
            "heavy_rain_threshold_mm": float(loc_entry.get("heavy_rain_threshold_mm", 35.0)),
            "doy_mean_tmax_c": float(monthly.get("mean_tmax_c", loc_entry.get("train_tmax_mean_c", 26.0))),
            "heat_tmax_threshold_c": float(max(28.0, monthly.get("p90_tmax_c", loc_entry.get("train_tmax_p90_c", 32.0)))),
            "heat_tmin_threshold_c": float(max(12.0, monthly.get("p50_tmin_c", loc_entry.get("train_tmin_p50_c", 20.0)))),
        }

    def _extract_feature_maps_from_live(self, weather: LiveWeatherResponse) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, Any]]:
        """Map live Open-Meteo Forecast + Flood telemetry into exact ML model feature dictionaries."""
        obs = weather.latest_observed
        month = int(obs.get("month", 1))
        doy = int(obs.get("day_of_year", 1))
        month_sin = math.sin(2.0 * math.pi * month / 12.0)
        month_cos = math.cos(2.0 * math.pi * month / 12.0)

        flood_available = bool(weather.flood_telemetry_available and obs.get("river_discharge_m3s") is not None)
        raw_recent_med = obs.get("recent_30d_median_discharge_m3s")
        recent_med_q = float(raw_recent_med) if raw_recent_med is not None else 0.0
        clim = self._resolve_climatology(
            weather.location_id, weather.latitude, weather.longitude, doy, recent_med_q
        )

        if flood_available:
            discharge = float(obs["river_discharge_m3s"])
            discharge_max = float(obs["river_discharge_max_m3s"]) if obs.get("river_discharge_max_m3s") is not None else discharge
            discharge_3d = float(obs["river_discharge_3d_mean_m3s"]) if obs.get("river_discharge_3d_mean_m3s") is not None else discharge
            discharge_chg = float(obs["river_discharge_change_1d_m3s"]) if obs.get("river_discharge_change_1d_m3s") is not None else 0.0
            denom_q = clim["discharge_median_m3s"] if weather.location_id else (recent_med_q if recent_med_q > 0 else 1.0)
            anomaly_ratio = round(discharge / max(denom_q, 1e-6) if discharge > 0 or denom_q > 0 else 0.0, 4)
        else:
            discharge = float("nan")
            discharge_max = float("nan")
            discharge_3d = float("nan")
            discharge_chg = float("nan")
            anomaly_ratio = float("nan")

        tmax = float(obs.get("temp_max_c") or 20.0)
        tmin = float(obs.get("temp_min_c") or 12.0)
        heat_tmax_thr = clim["heat_tmax_threshold_c"]
        heat_tmin_thr = clim["heat_tmin_threshold_c"]
        hot_today = 1 if (tmax >= heat_tmax_thr and tmin >= heat_tmin_thr) else 0

        streak = 0
        for d in obs.get("recent_hot_days_series", []):
            d_tmax = d.get("tmax")
            d_tmin = d.get("tmin")
            if d_tmax is not None and d_tmin is not None and d_tmax >= heat_tmax_thr and d_tmin >= heat_tmin_thr:
                streak += 1
            else:
                streak = 0

        elev = float(obs.get("elevation_m") if obs.get("elevation_m") is not None else 50.0)
        precip_1d = float(obs.get("precip_1d_mm") or 0.0)
        precip_3d = float(obs.get("precip_3d_sum_mm") or 0.0)
        precip_7d = float(obs.get("precip_7d_sum_mm") or 0.0)
        precip_14d = float(obs.get("precip_14d_sum_mm") or 0.0)
        precip_h = float(obs.get("precipitation_hours") or 0.0)
        sm_mean = float(obs.get("soil_moisture_0_7cm_mean") or 0.20)
        sm_max = float(obs.get("soil_moisture_0_7cm_max") or sm_mean)
        rh_mean = float(obs.get("rh_mean_pct") or 65.0)
        rh_min = float(obs.get("rh_min_pct") or rh_mean * 0.75)
        p_mean = float(obs.get("pressure_msl_mean_hpa") or 1013.0)
        p_min = float(obs.get("pressure_msl_min_hpa") or p_mean - 2.0)
        p_drop = float(obs.get("pressure_drop_24h_hpa") or 0.0)
        w_max = float(obs.get("wind_speed_max_kmh") or 10.0)
        w_gust = float(obs.get("wind_gusts_max_kmh") or w_max * 1.4)

        flood_features = {
            "elevation_m": elev,
            "precip_1d_mm": precip_1d,
            "precip_3d_sum_mm": precip_3d,
            "precip_7d_sum_mm": precip_7d,
            "precip_14d_sum_mm": precip_14d,
            "precipitation_hours": precip_h,
            "soil_moisture_0_7cm_mean": sm_mean,
            "soil_moisture_0_7cm_max": sm_max,
            "rh_mean_pct": rh_mean,
            "pressure_msl_mean_hpa": p_mean,
            "river_discharge_m3s": discharge,
            "river_discharge_max_m3s": discharge_max,
            "river_discharge_3d_mean_m3s": discharge_3d,
            "river_discharge_change_1d_m3s": discharge_chg,
            "river_discharge_anomaly_ratio": anomaly_ratio,
            "month_sin": month_sin,
            "month_cos": month_cos,
        }

        rain_features = {
            "elevation_m": elev,
            "temp_max_c_lag0": tmax,
            "temp_min_c_lag0": tmin,
            "rh_mean_pct_lag0": rh_mean,
            "rh_min_pct_lag0": rh_min,
            "pressure_msl_mean_hpa_lag0": p_mean,
            "pressure_msl_min_hpa_lag0": p_min,
            "pressure_drop_24h_hpa": p_drop,
            "wind_speed_max_kmh_lag0": w_max,
            "wind_gusts_max_kmh_lag0": w_gust,
            "precip_1d_mm_lag0": precip_1d,
            "precip_3d_sum_mm_lag0": precip_3d,
            "precip_hours_lag0": precip_h,
            "soil_moisture_0_7cm_mean_lag0": sm_mean,
            "month_sin": month_sin,
            "month_cos": month_cos,
            "regional_heavy_rain_threshold_mm": clim["heavy_rain_threshold_mm"],
        }

        heat_features = {
            "elevation_m": elev,
            "temp_max_c": tmax,
            "temp_min_c": tmin,
            "apparent_temp_max_c": float(obs.get("apparent_temp_max_c") or tmax),
            "temp_max_3d_mean_c": float(obs.get("temp_max_3d_mean_c") or tmax),
            "temp_max_anomaly_vs_train_c": round(tmax - clim["doy_mean_tmax_c"], 3),
            "rh_mean_pct": rh_mean,
            "rh_min_pct": rh_min,
            "wind_speed_10m_max": w_max,
            "pressure_msl_mean_hpa": p_mean,
            "precip_7d_sum_mm": precip_7d,
            "hot_day_flag_obs": float(hot_today),
            "consecutive_hot_days_to_date": float(streak),
            "heat_tmax_threshold_c": heat_tmax_thr,
            "heat_tmin_threshold_c": heat_tmin_thr,
            "month_sin": month_sin,
            "month_cos": month_cos,
        }

        enriched = {
            **obs,
            "river_discharge_anomaly_ratio": None if math.isnan(anomaly_ratio) else round(anomaly_ratio, 3),
            "flood_telemetry_available": weather.flood_telemetry_available,
            "climatology_applied": clim,
        }
        return flood_features, rain_features, heat_features, enriched

    @staticmethod
    def _extract_feature_maps_from_scenario(req: ScenarioSimulationRequest) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        """Map scenario simulation form values into exact ML feature dictionaries."""
        month_sin = math.sin(2.0 * math.pi * req.month / 12.0)
        month_cos = math.cos(2.0 * math.pi * req.month / 12.0)

        flood_features = {
            "elevation_m": req.elevation_m,
            "precip_1d_mm": req.precip_1d_mm,
            "precip_3d_sum_mm": req.precip_3d_sum_mm,
            "precip_7d_sum_mm": req.precip_7d_sum_mm,
            "precip_14d_sum_mm": req.precip_14d_sum_mm,
            "precipitation_hours": req.precip_hours,
            "soil_moisture_0_7cm_mean": req.soil_moisture_0_7cm_mean,
            "soil_moisture_0_7cm_max": req.soil_moisture_0_7cm_max,
            "rh_mean_pct": req.rh_mean_pct,
            "pressure_msl_mean_hpa": req.pressure_msl_mean_hpa,
            "river_discharge_m3s": req.river_discharge_m3s,
            "river_discharge_max_m3s": req.river_discharge_max_m3s,
            "river_discharge_3d_mean_m3s": req.river_discharge_3d_mean_m3s,
            "river_discharge_change_1d_m3s": req.river_discharge_change_1d_m3s,
            "river_discharge_anomaly_ratio": req.river_discharge_anomaly_ratio,
            "month_sin": month_sin,
            "month_cos": month_cos,
        }
        rain_features = {
            "elevation_m": req.elevation_m,
            "temp_max_c_lag0": req.temp_max_c,
            "temp_min_c_lag0": req.temp_min_c,
            "rh_mean_pct_lag0": req.rh_mean_pct,
            "rh_min_pct_lag0": req.rh_min_pct,
            "pressure_msl_mean_hpa_lag0": req.pressure_msl_mean_hpa,
            "pressure_msl_min_hpa_lag0": req.pressure_msl_min_hpa,
            "pressure_drop_24h_hpa": req.pressure_drop_24h_hpa,
            "wind_speed_max_kmh_lag0": req.wind_speed_max_kmh,
            "wind_gusts_max_kmh_lag0": req.wind_gusts_max_kmh,
            "precip_1d_mm_lag0": req.precip_1d_mm,
            "precip_3d_sum_mm_lag0": req.precip_3d_sum_mm,
            "precip_hours_lag0": req.precip_hours,
            "soil_moisture_0_7cm_mean_lag0": req.soil_moisture_0_7cm_mean,
            "month_sin": month_sin,
            "month_cos": month_cos,
            "regional_heavy_rain_threshold_mm": req.regional_heavy_rain_threshold_mm,
        }
        heat_features = {
            "elevation_m": req.elevation_m,
            "temp_max_c": req.temp_max_c,
            "temp_min_c": req.temp_min_c,
            "apparent_temp_max_c": req.apparent_temp_max_c,
            "temp_max_3d_mean_c": req.temp_max_3d_mean_c,
            "temp_max_anomaly_vs_train_c": req.temp_max_anomaly_vs_train_c,
            "rh_mean_pct": req.rh_mean_pct,
            "rh_min_pct": req.rh_min_pct,
            "wind_speed_10m_max": req.wind_speed_max_kmh,
            "pressure_msl_mean_hpa": req.pressure_msl_mean_hpa,
            "precip_7d_sum_mm": req.precip_7d_sum_mm,
            "hot_day_flag_obs": float(req.hot_day_flag_obs),
            "consecutive_hot_days_to_date": float(req.consecutive_hot_days_to_date),
            "heat_tmax_threshold_c": req.heat_tmax_threshold_c,
            "heat_tmin_threshold_c": req.heat_tmin_threshold_c,
            "month_sin": month_sin,
            "month_cos": month_cos,
        }
        return flood_features, rain_features, heat_features

    def _predict_single_hazard(self, hazard: str, feature_map: dict[str, float]) -> HazardPredictionDetail:
        """Score a single hazard using its trained joblib pipeline or explicit prototype fallback."""
        bundle = self.bundles.get(hazard)
        if bundle is not None:
            feature_names: list[str] = bundle["feature_names"]
            row = pd.DataFrame([{col: feature_map.get(col, np.nan) for col in feature_names}])
            prob = float(np.clip(bundle["pipeline"].predict_proba(row)[0, 1], 0.0, 1.0))
            threshold = float(bundle.get("decision_threshold", 0.5))
            importances: dict[str, float] = bundle.get("feature_importances", {})
            ordered_feats = [
                (fname, imp)
                for fname, imp in sorted(
                    [(f, float(importances.get(f, 0.0))) for f in feature_names if f not in {"month_sin", "month_cos"}],
                    key=lambda x: x[1],
                    reverse=True,
                )
                if fname in feature_map and feature_map[fname] is not None and not math.isnan(float(feature_map[fname]))
            ][:4]
            top_drivers = [
                FeatureDriver(
                    feature=fname,
                    label=FEATURE_UNITS_AND_LABELS.get(fname, (fname, ""))[0],
                    value=round(float(feature_map[fname]), 3),
                    unit=FEATURE_UNITS_AND_LABELS.get(fname, (fname, ""))[1],
                    relative_importance=round(min(1.0, max(0.0, imp)), 4),
                )
                for fname, imp in ordered_feats
            ]
            return HazardPredictionDetail(
                hazard_type=hazard,
                probability=round(prob, 4),
                risk_score_pct=round(prob * 100.0, 1),
                risk_level=classify_risk_level(prob, threshold),
                decision_threshold=round(threshold, 4),
                model_name=str(bundle.get("model_name", "Scikit-learn Classifier")),
                is_prototype=False,
                horizon_label=str(bundle.get("horizon_label", "Next 24h-72h")),
                label_definition_note=str(bundle.get("label_definition_note", "")),
                top_drivers=top_drivers,
            )

        # Prototype heuristic fallback ONLY when trained .joblib artifacts are missing
        return self._prototype_score(hazard, feature_map)

    @staticmethod
    def _prototype_score(hazard: str, f: dict[str, float]) -> HazardPredictionDetail:
        """Transparent rule-based prototype fallback used only when trained artifacts are unavailable."""
        def _finite(key: str, default: float) -> float:
            val = f.get(key)
            if val is None or (isinstance(val, float) and math.isnan(val)):
                return default
            return float(val)

        if hazard == "flood":
            raw_anom = f.get("river_discharge_anomaly_ratio")
            has_discharge = raw_anom is not None and not math.isnan(float(raw_anom))
            discharge_term = 0.28 * min(1.0, float(raw_anom) / 3.0) if has_discharge else 0.0
            raw = (
                discharge_term
                + 0.28 * min(1.0, _finite("precip_3d_sum_mm", 0.0) / 90.0)
                + 0.22 * min(1.0, _finite("soil_moisture_0_7cm_mean", 0.2) / 0.45)
                + 0.22 * min(1.0, _finite("precip_14d_sum_mm", 0.0) / 200.0)
            )
            drivers: list[FeatureDriver] = []
            if has_discharge:
                drivers.append(
                    FeatureDriver(feature="river_discharge_anomaly_ratio", label="Discharge Anomaly Ratio", value=round(float(raw_anom), 2), unit="x", relative_importance=0.35)
                )
            drivers.extend([
                FeatureDriver(feature="precip_3d_sum_mm", label="3-Day Cumulative Rain", value=round(_finite("precip_3d_sum_mm", 0.0), 1), unit="mm", relative_importance=0.32),
                FeatureDriver(feature="soil_moisture_0_7cm_mean", label="Mean Soil Moisture (0-7cm)", value=round(_finite("soil_moisture_0_7cm_mean", 0.0), 3), unit="m³/m³", relative_importance=0.22),
            ])
            note = "PROTOTYPE HEURISTIC (trained flood model not loaded): threshold proxy flood risk in next 72h."
            horizon = "Next 72h (GloFAS discharge window)"
        elif hazard == "heavy_rainfall":
            p_drop_signal = max(0.0, -f.get("pressure_drop_24h_hpa", 0.0)) / 10.0
            raw = (
                0.35 * min(1.0, f.get("precip_3d_sum_mm_lag0", 0.0) / 80.0)
                + 0.30 * max(0.0, (f.get("rh_mean_pct_lag0", 60.0) - 55.0) / 45.0)
                + 0.20 * min(1.0, p_drop_signal)
                + 0.15 * min(1.0, f.get("wind_gusts_max_kmh_lag0", 0.0) / 70.0)
            )
            drivers = [
                FeatureDriver(feature="precip_3d_sum_mm_lag0", label="3-Day Cumulative Rain", value=round(f.get("precip_3d_sum_mm_lag0", 0.0), 1), unit="mm", relative_importance=0.35),
                FeatureDriver(feature="rh_mean_pct_lag0", label="Mean Relative Humidity", value=round(f.get("rh_mean_pct_lag0", 0.0), 1), unit="%", relative_importance=0.30),
                FeatureDriver(feature="pressure_drop_24h_hpa", label="24h Pressure Change", value=round(f.get("pressure_drop_24h_hpa", 0.0), 2), unit="hPa", relative_importance=0.20),
            ]
            note = "PROTOTYPE HEURISTIC (trained heavy-rainfall model not loaded): next-24h extreme rainfall indicator."
            horizon = "Next 24h"
        else:
            excess_t = max(0.0, f.get("temp_max_c", 25.0) - f.get("heat_tmax_threshold_c", 32.0))
            raw = (
                0.45 * min(1.0, excess_t / 6.0 + (0.25 if f.get("hot_day_flag_obs", 0.0) >= 1 else 0.0))
                + 0.35 * min(1.0, f.get("consecutive_hot_days_to_date", 0.0) / 4.0)
                + 0.20 * min(1.0, max(0.0, f.get("temp_max_anomaly_vs_train_c", 0.0) / 8.0))
            )
            drivers = [
                FeatureDriver(feature="temp_max_c", label="Daily Max Temperature", value=round(f.get("temp_max_c", 0.0), 1), unit="°C", relative_importance=0.45),
                FeatureDriver(feature="consecutive_hot_days_to_date", label="Consecutive Hot Days", value=round(f.get("consecutive_hot_days_to_date", 0.0), 0), unit="days", relative_importance=0.35),
                FeatureDriver(feature="temp_max_anomaly_vs_train_c", label="Tmax Anomaly vs Climatology", value=round(f.get("temp_max_anomaly_vs_train_c", 0.0), 1), unit="°C", relative_importance=0.20),
            ]
            note = "PROTOTYPE HEURISTIC (trained heatwave model not loaded): experimental multi-day heatwave indicator."
            horizon = "Next 24h (3-day persistence run)"

        prob = round(float(np.clip(raw, 0.02, 0.96)), 4)
        return HazardPredictionDetail(
            hazard_type=hazard,
            probability=prob,
            risk_score_pct=round(prob * 100.0, 1),
            risk_level=classify_risk_level(prob, 0.5),
            decision_threshold=0.5,
            model_name="Prototype Heuristic Fallback (Not Trained ML)",
            is_prototype=True,
            horizon_label=horizon,
            label_definition_note=note,
            top_drivers=drivers,
        )

    def predict_live(self, weather: LiveWeatherResponse) -> tuple[HazardPredictionDetail, HazardPredictionDetail, HazardPredictionDetail, dict[str, Any]]:
        """Run Flood, Heavy Rainfall, and Heatwave inference on live Open-Meteo telemetry."""
        flood_f, rain_f, heat_f, enriched = self._extract_feature_maps_from_live(weather)
        flood_detail = self._predict_single_hazard("flood", flood_f)
        if not weather.flood_telemetry_available:
            flood_detail = flood_detail.model_copy(
                update={
                    "label_definition_note": (
                        f"{flood_detail.label_definition_note} "
                        "Upstream GloFAS river discharge telemetry was unavailable and left null (not fabricated)."
                    ).strip()
                }
            )
        return (
            flood_detail,
            self._predict_single_hazard("heavy_rainfall", rain_f),
            self._predict_single_hazard("heatwave", heat_f),
            enriched,
        )

    def predict_scenario(self, req: ScenarioSimulationRequest) -> tuple[HazardPredictionDetail, HazardPredictionDetail, HazardPredictionDetail]:
        """Run Flood, Heavy Rainfall, and Heatwave inference on user scenario parameters."""
        flood_f, rain_f, heat_f = self._extract_feature_maps_from_scenario(req)
        return (
            self._predict_single_hazard("flood", flood_f),
            self._predict_single_hazard("heavy_rainfall", rain_f),
            self._predict_single_hazard("heatwave", heat_f),
        )
