import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ML_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(ML_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(ML_SRC_DIR))

from evaluate import split_dataset_strictly
from features import HAZARD_SPECS
from train import run_training_pipeline, train_hazard_module


def test_strict_split_rejects_geo_holdout_leakage():
    spec = HAZARD_SPECS["heavy_rainfall"]
    df = pd.DataFrame({
        "obs_date": ["2015-06-01", "2022-06-01", "2024-06-01", "2024-06-02"],
        "split": ["train_baseline", "val", "test", "test"],
        "geo_split": ["geo_train", "geo_train", "geo_train", "geo_holdout"],
        "training_eligible": [True, False, False, False],
        "model_selection_eligible": [False, True, False, False],
        "location_id": ["Dhaka_BD", "Dhaka_BD", "Dhaka_BD", "Dhaka_BD"],
        "target_crosses_split_boundary": [False, False, False, False],
        spec.target_column: [0.0, 1.0, 0.0, 1.0],
    })
    with pytest.raises(AssertionError, match="Geographic holdout leaked"):
        split_dataset_strictly(df, spec)


def test_feature_lists_exclude_future_targets():
    for hazard, spec in HAZARD_SPECS.items():
        assert spec.target_column not in spec.feature_columns
        assert "future_72h_max_discharge_m3s" not in spec.feature_columns
        assert "precip_next_24h_mm" not in spec.feature_columns
        assert "next_24h_tmax_c" not in spec.feature_columns
        assert "api_latitude" not in spec.feature_columns
        assert "api_longitude" not in spec.feature_columns


def test_train_hazard_module_unit_ci():
    """CI-safe unit test exercising training, calibration, and strict splits without gitignored CSVs."""
    spec = HAZARD_SPECS["heavy_rainfall"]
    rng = np.random.default_rng(7)
    n_train, n_val, n_test = 90, 30, 30
    total = n_train + n_val + n_test
    dates = pd.date_range("2015-01-01", periods=total, freq="D").strftime("%Y-%m-%d").tolist()
    splits = ["train_baseline"] * n_train + ["val"] * n_val + ["test"] * n_test
    data = {col: rng.normal(loc=10.0, scale=2.0, size=total) for col in spec.feature_columns}
    data["obs_date"] = dates
    data["split"] = splits
    data["geo_split"] = ["geo_train"] * (total - 10) + ["geo_holdout"] * 10
    data["training_eligible"] = [s == "train_baseline" and g == "geo_train" for s, g in zip(splits, data["geo_split"])]
    data["model_selection_eligible"] = [s == "val" and g == "geo_train" for s, g in zip(splits, data["geo_split"])]
    data["location_id"] = ["Dhaka_BD"] * (total - 10) + ["Patna_IN"] * 10
    data["region"] = ["South Asia"] * total
    data["target_crosses_split_boundary"] = [False] * total
    # Deterministic signal + balanced positive class frequency across splits
    y = ((np.arange(total) % 4) == 0).astype(float)
    data[spec.target_column] = y
    df = pd.DataFrame(data)

    bundle, report = train_hazard_module(spec, df)
    assert bundle["hazard_type"] == "heavy_rainfall"
    assert "val" in report["split_metrics"]
    assert "test_temporal" in report["split_metrics"]


def test_pilot_training_smoke_and_artifact_creation(tmp_path: Path):
    pilot_report = Path(__file__).resolve().parents[1] / "data" / "processed" / "pilot" / "pilot_validation_report.json"
    if not pilot_report.exists():
        pytest.skip("Gitignored pilot CSVs absent in CI checkout.")
    rep = run_training_pipeline(mode="pilot", artifacts_dir=tmp_path)
    assert rep["training_mode"] == "pilot"
    for hazard in ["flood", "heavy_rainfall", "heatwave"]:
        assert (tmp_path / f"{hazard}_model.joblib").exists()
        assert hazard in rep["hazards"]
    assert (tmp_path / "evaluation_report.json").exists()
    assert (tmp_path / "model_registry.json").exists()
    assert (tmp_path / "location_baselines.json").exists()
    assert len(rep["ghcn_cross_validation"]["stations"]) >= 1
