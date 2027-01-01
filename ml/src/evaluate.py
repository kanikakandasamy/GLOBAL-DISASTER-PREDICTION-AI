import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from features import HAZARD_SPECS, HazardDatasetSpec


def split_dataset_strictly(
    df: pd.DataFrame,
    spec: HazardDatasetSpec,
) -> dict[str, pd.DataFrame]:
    """Partition dataset cleanly into chronological & geographic holdout subsets without leakage."""
    work = df.copy()
    work = work[work[spec.target_column].notna()].copy()
    if "target_crosses_split_boundary" in work.columns:
        work = work[~work["target_crosses_split_boundary"].astype(bool)].copy()

    has_geo = "geo_split" in work.columns
    if has_geo:
        train_df = work[
            (work["split"] == "train_baseline")
            & (work["geo_split"] == "geo_train")
            & (work["training_eligible"].astype(bool))
        ].copy()
        val_df = work[
            (work["split"] == "val")
            & (work["geo_split"] == "geo_train")
            & (work["model_selection_eligible"].astype(bool))
        ].copy()
        test_temporal_df = work[
            (work["split"] == "test") & (work["geo_split"] == "geo_train")
        ].copy()
        test_geo_all_df = work[work["geo_split"] == "geo_holdout"].copy()
        test_geo_recent_df = work[
            (work["geo_split"] == "geo_holdout") & (work["split"] == "test")
        ].copy()
    else:
        train_df = work[work["split"] == "train_baseline"].copy()
        val_df = work[work["split"] == "val"].copy()
        test_temporal_df = work[work["split"] == "test"].copy()
        test_geo_all_df = work.iloc[0:0].copy()
        test_geo_recent_df = work.iloc[0:0].copy()

    # Assertions enforcing strict zero spatial & temporal leakage
    if len(train_df) > 0 and len(test_geo_all_df) > 0:
        overlap = set(train_df["location_id"]).intersection(set(test_geo_all_df["location_id"]))
        if overlap:
            raise AssertionError(f"Geographic holdout leaked into training set: {overlap}")

    if len(train_df) > 0 and len(val_df) > 0:
        if train_df[spec.date_column].max() >= val_df[spec.date_column].min():
            raise AssertionError("Temporal leakage detected between train_baseline and val splits.")
    if len(val_df) > 0 and len(test_temporal_df) > 0:
        if val_df[spec.date_column].max() >= test_temporal_df[spec.date_column].min():
            raise AssertionError("Temporal leakage detected between val and test splits.")

    return {
        "train": train_df.reset_index(drop=True),
        "val": val_df.reset_index(drop=True),
        "test_temporal": test_temporal_df.reset_index(drop=True),
        "test_geo_holdout_all": test_geo_all_df.reset_index(drop=True),
        "test_geo_holdout_recent": test_geo_recent_df.reset_index(drop=True),
    }


def compute_binary_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute thresholded and probabilistic metrics transparently."""
    n = int(len(y_true))
    if n == 0:
        return {"rows": 0, "positive_count": 0, "note": "Empty split"}

    pos_count = int(y_true.sum())
    neg_count = n - pos_count
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    has_both_classes = len(np.unique(y_true)) > 1
    roc = round(float(roc_auc_score(y_true, y_prob)), 4) if has_both_classes else None
    pr = round(float(average_precision_score(y_true, y_prob)), 4) if pos_count > 0 else None
    brier = round(float(brier_score_loss(y_true, y_prob)), 4)
    try:
        ll = round(float(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6), labels=[0, 1])), 4)
    except ValueError:
        ll = None

    return {
        "rows": n,
        "positive_count": pos_count,
        "negative_count": neg_count,
        "positive_rate_pct": round((pos_count / n) * 100.0, 3),
        "roc_auc": roc,
        "pr_auc": pr,
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "brier_score": brier,
        "log_loss": ll,
        "decision_threshold": round(float(threshold), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def compute_calibration_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 8) -> list[dict[str, float]]:
    """Compute observed empirical frequency vs predicted probability reliability curve."""
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return []
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
    return [
        {"mean_predicted_prob": round(float(p), 4), "empirical_positive_rate": round(float(t), 4)}
        for p, t in zip(prob_pred, prob_true)
    ]


def compute_normalized_feature_importance(
    pipeline: Any,
    df_eval: pd.DataFrame,
    spec: HazardDatasetSpec,
    max_samples: int = 4000,
) -> dict[str, float]:
    """Compute permutation PR-AUC importance normalized to [0, 1] sum."""
    if len(df_eval) == 0 or df_eval[spec.target_column].nunique() < 2:
        return {c: round(1.0 / len(spec.feature_columns), 4) for c in spec.feature_columns}

    sample = df_eval.sample(n=min(len(df_eval), max_samples), random_state=42)
    X = sample[list(spec.feature_columns)]
    y = sample[spec.target_column].astype(int).to_numpy()
    perm = permutation_importance(
        pipeline, X, y, scoring="average_precision", n_repeats=5, random_state=42, n_jobs=-1
    )
    raw = np.maximum(0.0, perm.importances_mean)
    total = float(raw.sum())
    if total <= 0:
        return {c: round(1.0 / len(spec.feature_columns), 4) for c in spec.feature_columns}
    return {c: round(float(val / total), 4) for c, val in zip(spec.feature_columns, raw)}


def evaluate_saved_models(
    processed_dir: Path,
    artifacts_dir: Path,
    mode: str = "full",
) -> dict[str, Any]:
    """Re-evaluate saved .joblib bundles across temporal and geographic holdout splits."""
    suffix = "full" if mode == "full" else "pilot"
    summary: dict[str, Any] = {"mode": mode, "hazards": {}}

    for hazard, spec in HAZARD_SPECS.items():
        csv_name = spec.full_filename if mode == "full" else spec.pilot_filename
        csv_path = processed_dir / suffix / csv_name
        bundle_path = artifacts_dir / f"{hazard}_model.joblib"
        if not csv_path.exists() or not bundle_path.exists():
            continue

        bundle = joblib.load(bundle_path)
        df = pd.read_csv(csv_path)
        splits = split_dataset_strictly(df, spec)
        threshold = float(bundle["decision_threshold"])
        feats = list(bundle["feature_names"])

        split_metrics: dict[str, Any] = {}
        for split_name, sub_df in splits.items():
            if len(sub_df) == 0:
                continue
            probs = np.clip(bundle["pipeline"].predict_proba(sub_df[feats])[:, 1], 0.0, 1.0)
            y = sub_df[spec.target_column].astype(int).to_numpy()
            split_metrics[split_name] = compute_binary_classification_metrics(y, probs, threshold)

        summary["hazards"][hazard] = {
            "model_name": bundle["model_name"],
            "decision_threshold": threshold,
            "splits": split_metrics,
        }

    return summary


if __name__ == "__main__":
    ml_dir = Path(__file__).resolve().parents[1]
    backend_artifacts = ml_dir.parent / "backend" / "app" / "ml_artifacts"
    print(json.dumps(evaluate_saved_models(ml_dir / "data" / "processed", backend_artifacts, mode="full"), indent=2))
