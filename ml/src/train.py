import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ML_SRC_DIR = Path(__file__).resolve().parent
if str(ML_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(ML_SRC_DIR))

from evaluate import (
    compute_binary_classification_metrics,
    compute_calibration_bins,
    compute_normalized_feature_importance,
    split_dataset_strictly,
)
from features import HAZARD_SPECS, HazardDatasetSpec


def build_candidate_estimators(random_state: int = 42) -> dict[str, Any]:
    """Construct diverse Scikit-learn classifier candidates with imbalance handling."""
    lr = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced", random_state=random_state)),
    ])
    rf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(
            n_estimators=180,
            max_depth=12,
            min_samples_leaf=8,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        )),
    ])
    hgb = HistGradientBoostingClassifier(
        max_iter=180,
        max_depth=6,
        learning_rate=0.06,
        min_samples_leaf=20,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=random_state,
    )
    return {
        "LogisticRegression": lr,
        "RandomForestClassifier": rf,
        "HistGradientBoostingClassifier": hgb,
    }


def select_best_threshold(y_val: np.ndarray, probs_val: np.ndarray) -> float:
    """Choose F1-maximizing probability cutoff cleanly on the validation split."""
    if len(y_val) == 0 or y_val.sum() == 0:
        return 0.5
    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.05, 0.75, 71):
        preds = (probs_val >= thr).astype(int)
        score = float(f1_score(y_val, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return round(best_thr, 4)


def train_hazard_module(
    spec: HazardDatasetSpec,
    df: pd.DataFrame,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train, calibrate, select, and evaluate a single disaster hazard module without leakage."""
    splits = split_dataset_strictly(df, spec)
    train_df = splits["train"]
    val_df = splits["val"]

    if len(val_df) == 0 and len(train_df) >= 120:
        # 2-year pilot dataset has train_baseline (2023) and test (2024) without a val split:
        # use the final 25% of train_df chronologically for model selection without touching test.
        cutoff_idx = int(len(train_df) * 0.75)
        ordered_dates = train_df[spec.date_column].sort_values().unique()
        cut_date = ordered_dates[int(len(ordered_dates) * 0.75)]
        val_df = train_df[train_df[spec.date_column] >= cut_date].reset_index(drop=True)
        train_df = train_df[train_df[spec.date_column] < cut_date].reset_index(drop=True)

    if len(train_df) < 50 or len(val_df) < 20:
        raise ValueError(f"Insufficient training/validation rows for {spec.hazard_key}: {len(train_df)} / {len(val_df)}")

    feats = list(spec.feature_columns)
    X_train, y_train = train_df[feats], train_df[spec.target_column].astype(int).to_numpy()
    X_val, y_val = val_df[feats], val_df[spec.target_column].astype(int).to_numpy()

    candidates = build_candidate_estimators(random_state=42)
    candidate_leaderboard: list[dict[str, Any]] = []
    best_name = ""
    best_calibrated_model: Any = None
    best_val_pr_auc = -1.0

    for name, base_est in candidates.items():
        # Sigmoid calibration via 3-fold CV strictly inside training data (keeps val untouched for selection)
        calibrated = CalibratedClassifierCV(estimator=base_est, method="sigmoid", cv=3)
        calibrated.fit(X_train, y_train)
        val_probs = np.clip(calibrated.predict_proba(X_val)[:, 1], 0.0, 1.0)
        val_metrics = compute_binary_classification_metrics(y_val, val_probs, threshold=0.5)
        pr_score = val_metrics["pr_auc"] if val_metrics["pr_auc"] is not None else 0.0

        candidate_leaderboard.append({
            "model_name": name,
            "val_pr_auc": val_metrics["pr_auc"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_brier_score": val_metrics["brier_score"],
            "val_log_loss": val_metrics["log_loss"],
        })

        if pr_score > best_val_pr_auc:
            best_val_pr_auc = pr_score
            best_name = name
            best_calibrated_model = calibrated

    assert best_calibrated_model is not None
    final_val_probs = np.clip(best_calibrated_model.predict_proba(X_val)[:, 1], 0.0, 1.0)
    decision_threshold = select_best_threshold(y_val, final_val_probs)

    split_reports: dict[str, Any] = {}
    for split_name, sub_df in splits.items():
        if len(sub_df) == 0:
            continue
        p = np.clip(best_calibrated_model.predict_proba(sub_df[feats])[:, 1], 0.0, 1.0)
        y_s = sub_df[spec.target_column].astype(int).to_numpy()
        split_reports[split_name] = compute_binary_classification_metrics(y_s, p, threshold=decision_threshold)

    # Regional holdout breakdown when available
    geo_ho = splits["test_geo_holdout_all"]
    geo_per_city: list[dict[str, Any]] = []
    if len(geo_ho) > 0:
        for loc_id, grp in geo_ho.groupby("location_id", sort=True):
            p = np.clip(best_calibrated_model.predict_proba(grp[feats])[:, 1], 0.0, 1.0)
            y_c = grp[spec.target_column].astype(int).to_numpy()
            geo_per_city.append({
                "location_id": loc_id,
                "region": str(grp["region"].iloc[0]) if "region" in grp.columns else "",
                **compute_binary_classification_metrics(y_c, p, threshold=decision_threshold),
            })

    eval_target_df = splits["test_temporal"] if len(splits["test_temporal"]) > 0 else val_df
    eval_probs = np.clip(best_calibrated_model.predict_proba(eval_target_df[feats])[:, 1], 0.0, 1.0)
    calibration_bins = compute_calibration_bins(eval_target_df[spec.target_column].astype(int).to_numpy(), eval_probs)
    importances = compute_normalized_feature_importance(best_calibrated_model, val_df, spec)

    bundle = {
        "hazard_type": spec.hazard_key,
        "model_name": f"{best_name} (Sigmoid Calibrated)",
        "base_estimator_name": best_name,
        "pipeline": best_calibrated_model,
        "feature_names": feats,
        "decision_threshold": decision_threshold,
        "feature_importances": importances,
        "horizon_label": spec.horizon_label,
        "label_definition_note": spec.label_definition_note,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    report = {
        "selected_model": bundle["model_name"],
        "base_estimator_name": best_name,
        "decision_threshold": decision_threshold,
        "horizon_label": spec.horizon_label,
        "label_definition_note": spec.label_definition_note,
        "feature_count": len(feats),
        "feature_names": feats,
        "feature_importances": importances,
        "candidate_comparison_on_val": candidate_leaderboard,
        "split_metrics": split_reports,
        "geo_holdout_city_metrics": geo_per_city,
        "calibration_curve_bins": calibration_bins,
    }
    return bundle, report


def build_location_baselines_from_datasets(
    processed_sub_dir: Path,
    validation_report_path: Path,
    mode: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Export training-only location climatology baselines & curated catalog JSON without holdout leakage."""
    if not validation_report_path.exists():
        return {"locations": {}}, []

    val_rep = json.loads(validation_report_path.read_text(encoding="utf-8"))
    flood_thresholds = val_rep.get("datasets", {}).get(f"flood_risk_{mode}", {}).get("per_location_train_thresholds", {})
    rain_thresholds = val_rep.get("datasets", {}).get(f"heavy_rainfall_{mode}", {}).get("per_location_train_thresholds", {})

    heat_csv = processed_sub_dir / (HAZARD_SPECS["heatwave"].full_filename if mode == "full" else HAZARD_SPECS["heatwave"].pilot_filename)
    heat_df = pd.read_csv(heat_csv) if heat_csv.exists() else pd.DataFrame()
    if len(heat_df) > 0:
        heat_df["date_dt"] = pd.to_datetime(heat_df["obs_date"])
        heat_df["month"] = heat_df["date_dt"].dt.month
        heat_train = heat_df[heat_df["split"] == "train_baseline"].copy()
    else:
        heat_train = pd.DataFrame()

    # Load candidate metadata for coordinates/regions cleanly from dataset_prep
    import dataset_prep as dp
    loc_meta_map = {loc.location_id: loc for loc in (dp.FULL_CANDIDATE_LOCATIONS if mode == "full" else dp.PILOT_LOCATIONS)}

    flood_csv = processed_sub_dir / (HAZARD_SPECS["flood"].full_filename if mode == "full" else HAZARD_SPECS["flood"].pilot_filename)
    flood_df = pd.read_csv(flood_csv) if flood_csv.exists() else pd.DataFrame()
    active_ids = sorted(flood_df["location_id"].unique().tolist()) if len(flood_df) > 0 else list(flood_thresholds.keys())

    baselines: dict[str, Any] = {}
    catalog: list[dict[str, Any]] = []

    for loc_id in active_ids:
        spec = loc_meta_map.get(loc_id)
        if spec is None:
            continue
        f_thr = flood_thresholds.get(loc_id, {})
        r_thr = rain_thresholds.get(loc_id, {})
        elev_series = flood_df.loc[flood_df["location_id"] == loc_id, "elevation_m"].dropna() if len(flood_df) > 0 else pd.Series(dtype=float)
        elev = round(float(elev_series.iloc[0]), 1) if len(elev_series) > 0 else None

        monthly_heat: dict[str, dict[str, float]] = {}
        loc_heat = heat_train[heat_train["location_id"] == loc_id] if len(heat_train) > 0 else pd.DataFrame()
        if len(loc_heat) > 0:
            for m, grp in loc_heat.groupby("month"):
                monthly_heat[str(int(m))] = {
                    "mean_tmax_c": round(float(grp["temp_max_c"].mean()), 2),
                    "p90_tmax_c": round(float(grp["heat_tmax_threshold_c"].mean()), 2),
                    "p50_tmin_c": round(float(grp["heat_tmin_threshold_c"].mean()), 2),
                }

        base_summary = {
            "train_discharge_median_m3s": f_thr.get("train_discharge_median_m3s", 1.0),
            "train_discharge_p95_m3s": f_thr.get("train_discharge_p95_m3s"),
            "heavy_rain_threshold_mm": r_thr.get("applied_threshold_mm", 35.0),
            "train_tmax_mean_c": round(float(loc_heat["temp_max_c"].mean()), 2) if len(loc_heat) > 0 else 28.0,
            "train_tmax_p90_c": round(float(loc_heat["heat_tmax_threshold_c"].max()), 2) if len(loc_heat) > 0 else 34.0,
            "train_tmin_p50_c": round(float(loc_heat["heat_tmin_threshold_c"].median()), 2) if len(loc_heat) > 0 else 18.0,
        }
        baselines[loc_id] = {
            "location_id": loc_id,
            "latitude": spec.latitude,
            "longitude": spec.longitude,
            "geo_holdout": spec.geo_holdout,
            **base_summary,
            "monthly_heat_climatology": monthly_heat,
        }
        catalog.append({
            "location_id": spec.location_id,
            "name": spec.name,
            "country": spec.country,
            "region": spec.region,
            "climate_zone": spec.climate_zone,
            "latitude": spec.latitude,
            "longitude": spec.longitude,
            "elevation_m": elev,
            "ghcn_station_id": spec.ghcn_station_id,
            "geo_holdout": spec.geo_holdout,
            "baseline_summary_json": base_summary,
        })

    return {"baseline_period": "2010-2021" if mode == "full" else "2023_pilot", "locations": baselines}, catalog


def run_training_pipeline(mode: str = "full", artifacts_dir: Path | None = None) -> dict[str, Any]:
    """Run full modular ML training, evaluation, and artifact serialization."""
    ml_dir = Path(__file__).resolve().parents[1]
    processed_sub_dir = ml_dir / "data" / "processed" / ("full" if mode == "full" else "pilot")
    target_dir = artifacts_dir or (ml_dir.parent / "backend" / "app" / "ml_artifacts")
    target_dir.mkdir(parents=True, exist_ok=True)

    val_report_path = processed_sub_dir / (
        "full_validation_report.json" if mode == "full" else "pilot_validation_report.json"
    )
    if not val_report_path.exists():
        raise FileNotFoundError(f"Expected processed validation report at {val_report_path}")

    val_report = json.loads(val_report_path.read_text(encoding="utf-8"))
    now_iso = datetime.now(timezone.utc).isoformat()

    hazards_report: dict[str, Any] = {}
    registry_models: dict[str, Any] = {}

    for hazard, spec in HAZARD_SPECS.items():
        csv_name = spec.full_filename if mode == "full" else spec.pilot_filename
        csv_path = processed_sub_dir / csv_name
        df = pd.read_csv(csv_path)
        bundle, report = train_hazard_module(spec, df)
        joblib.dump(bundle, target_dir / f"{hazard}_model.joblib", compress=3)
        hazards_report[hazard] = report
        registry_models[hazard] = {
            "artifact_file": f"{hazard}_model.joblib",
            "model_name": bundle["model_name"],
            "decision_threshold": bundle["decision_threshold"],
            "feature_names": bundle["feature_names"],
        }

    baselines, catalog = build_location_baselines_from_datasets(processed_sub_dir, val_report_path, mode=mode)
    (target_dir / "location_baselines.json").write_text(json.dumps(baselines, indent=2), encoding="utf-8")
    if catalog and mode == "full":
        (target_dir / "locations_catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")

    dataset_summary = {
        "training_mode": mode,
        "chronological_splits": val_report.get("chronological_splits") or val_report.get("temporal_split_policy"),
        "location_selection_summary": val_report.get("location_selection_summary"),
        "datasets": {
            k: {
                "rows": v.get("rows"),
                "positive_label_count": v.get("positive_label_count"),
                "positive_rate_pct": v.get("positive_rate_pct"),
            }
            for k, v in val_report.get("datasets", {}).items()
        },
    }

    ghcn_key = f"ghcn_reanalysis_comparison_{mode}"
    ghcn_node = val_report.get("datasets", {}).get(ghcn_key, {})
    ghcn_summary = (
        ghcn_node.get("ghcn_vs_open_meteo_comparison")
        or ghcn_node.get("comparison_summary")
        or val_report.get("geographic_and_source_validation", {}).get("ghcn_vs_open_meteo_comparison")
        or {}
    )

    evaluation_payload = {
        "generated_at_utc": now_iso,
        "training_mode": mode,
        "dataset_summary": dataset_summary,
        "hazards": hazards_report,
        "ghcn_cross_validation": {
            "description": "Comparison between Open-Meteo ERA5 reanalysis grid values and physical NOAA GHCN-Daily gauges.",
            "stations": ghcn_summary,
        },
        "limitations_and_disclosures": [
            "Flood risk targets are GloFAS discharge percentile + rainfall/soil-moisture hydrological proxy labels, not verified flood insurance or disaster loss claims.",
            "Heatwave targets use experimental seasonal DOY p90/p50 thresholds and >=3-day runs rather than civil health heat warnings.",
            "ERA5/GloFAS grid resolution (~9-25 km) smooths localized urban convective extremes relative to point rain gauges (see GHCN MAE diagnostics).",
            "6 geographic holdout cities (Patna, Bangkok, Brazzaville, London, New York, Manaus) were strictly excluded from training and threshold selection.",
        ],
    }

    registry_payload = {
        "generated_at_utc": now_iso,
        "training_mode": mode,
        "models": registry_models,
        "dataset_summary": dataset_summary,
    }

    (target_dir / "evaluation_report.json").write_text(json.dumps(evaluation_payload, indent=2), encoding="utf-8")
    (target_dir / "model_registry.json").write_text(json.dumps(registry_payload, indent=2), encoding="utf-8")
    return evaluation_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train disaster risk ML models and export evaluation artifacts.")
    parser.add_argument("--mode", choices=["pilot", "full"], default="full")
    args = parser.parse_args()
    rep = run_training_pipeline(mode=args.mode)
    compact = {
        "training_mode": rep["training_mode"],
        "hazards": {
            k: {
                "selected_model": v["selected_model"],
                "decision_threshold": v["decision_threshold"],
                "val": v["split_metrics"].get("val"),
                "test_temporal": v["split_metrics"].get("test_temporal"),
                "test_geo_holdout_all": v["split_metrics"].get("test_geo_holdout_all"),
            }
            for k, v in rep["hazards"].items()
        },
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
