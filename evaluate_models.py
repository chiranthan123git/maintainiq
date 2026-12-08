#!/usr/bin/env python3
"""
Generate structured evaluation artifacts for MAINTAINIQ baseline models.

This script does NOT modify, retrain, or overwrite models/rf_pipeline.joblib or
data/ai4i2020.csv. It evaluates the preserved Random Forest pipeline alongside a
reconstructed Logistic Regression baseline using the exact feature schema,
preprocessing configuration, and stratified 80/20 split defined in train_model.py.

Output:
    models/evaluation_summary.json
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "ai4i2020.csv"
RF_MODEL_PATH = PROJECT_ROOT / "models" / "rf_pipeline.joblib"
OUTPUT_PATH = PROJECT_ROOT / "models" / "evaluation_summary.json"

NUMERIC_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
CATEGORICAL_COLS = ["Type"]
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS
EXCLUDED_FEATURES = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]
TARGET_COL = "Machine failure"

TEST_SIZE = 0.20
RANDOM_STATE = 42
DEFAULT_THRESHOLD = 0.50


def _round_finite(value: float, digits: int = 6) -> float | None:
    numeric = float(value)
    if not math.isfinite(numeric):
        return None
    return round(numeric, digits)


def _compute_threshold_metrics(
    y_true: np.ndarray, probs: np.ndarray, threshold: float
) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, preds, labels=[0, 1]).ravel())
    negatives = tn + fp
    positives = tp + fn

    return {
        "threshold": round(float(threshold), 2),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "predicted_positives": tp + fp,
        "false_positive_rate": round(fp / negatives, 4) if negatives > 0 else 0.0,
        "false_negative_rate": round(fn / positives, 4) if positives > 0 else 0.0,
    }


def _extract_roc_curve(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    fpr, tpr, thresholds = roc_curve(y_true, probs)
    points = [
        {
            "fpr": round(float(x), 6),
            "tpr": round(float(y), 6),
            "threshold": _round_finite(float(t), 6),
        }
        for x, y, t in zip(fpr, tpr, thresholds)
    ]
    return {
        "points": points,
        "raw_point_count": len(points),
        "downsampled": False,
    }


def _extract_pr_curve(
    y_true: np.ndarray, probs: np.ndarray, max_points: int = 200
) -> dict[str, Any]:
    precision, recall, thresholds = precision_recall_curve(y_true, probs)
    aligned_thresholds: list[float | None] = [float(t) for t in thresholds] + [None]
    raw_points = [
        {
            "recall": round(float(r), 6),
            "precision": round(float(p), 6),
            "threshold": _round_finite(t, 6) if t is not None else None,
        }
        for p, r, t in zip(precision, recall, aligned_thresholds)
    ]
    raw_count = len(raw_points)
    if raw_count > max_points:
        indices = sorted(set(np.linspace(0, raw_count - 1, max_points, dtype=int).tolist()))
        points = [raw_points[i] for i in indices]
        downsampled = True
    else:
        points = raw_points
        downsampled = False

    return {
        "points": points,
        "raw_point_count": raw_count,
        "downsampled": downsampled,
    }


def _evaluate_model(
    *,
    model_key: str,
    display_name: str,
    source_note: str,
    y_true: np.ndarray,
    probs: np.ndarray,
) -> dict[str, Any]:
    default_metrics = _compute_threshold_metrics(y_true, probs, DEFAULT_THRESHOLD)
    roc_auc = round(float(roc_auc_score(y_true, probs)), 4)
    pr_auc = round(float(average_precision_score(y_true, probs)), 4)

    thresholds = [round(i / 100, 2) for i in range(5, 96)]
    sweep = [_compute_threshold_metrics(y_true, probs, th) for th in thresholds]
    best_f1_point = max(sweep, key=lambda item: (item["f1_score"], item["recall"]))

    return {
        "model_key": model_key,
        "display_name": display_name,
        "source": source_note,
        "default_threshold": DEFAULT_THRESHOLD,
        "metrics": {
            "accuracy": default_metrics["accuracy"],
            "precision": default_metrics["precision"],
            "recall": default_metrics["recall"],
            "f1_score": default_metrics["f1_score"],
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
        },
        "confusion_matrix": {
            "tn": default_metrics["tn"],
            "fp": default_metrics["fp"],
            "fn": default_metrics["fn"],
            "tp": default_metrics["tp"],
            "matrix": [
                [default_metrics["tn"], default_metrics["fp"]],
                [default_metrics["fn"], default_metrics["tp"]],
            ],
            "false_positive_rate": default_metrics["false_positive_rate"],
            "false_negative_rate": default_metrics["false_negative_rate"],
        },
        "roc_curve": _extract_roc_curve(y_true, probs),
        "pr_curve": _extract_pr_curve(y_true, probs, max_points=200),
        "threshold_sweep": sweep,
        "best_f1_threshold": best_f1_point,
    }


def _compute_observed_ranges(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    ranges: dict[str, dict[str, float]] = {}
    for col in NUMERIC_COLS:
        ranges[col] = {
            "min": round(float(df[col].min()), 4),
            "max": round(float(df[col].max()), 4),
            "mean": round(float(df[col].mean()), 4),
            "std": round(float(df[col].std()), 4),
        }
    temp_diff = df["Process temperature [K]"] - df["Air temperature [K]"]
    ranges["Process - Air temperature [K]"] = {
        "min": round(float(temp_diff.min()), 4),
        "max": round(float(temp_diff.max()), 4),
        "mean": round(float(temp_diff.mean()), 4),
        "std": round(float(temp_diff.std()), 4),
    }
    return ranges


def generate_evaluation_summary() -> dict[str, Any]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
    if not RF_MODEL_PATH.exists():
        raise FileNotFoundError(f"Preserved Random Forest pipeline not found at {RF_MODEL_PATH}")

    df = pd.read_csv(DATA_PATH)
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    # Load preserved Random Forest artifact read-only.
    rf_pipeline = joblib.load(RF_MODEL_PATH)
    rf_classes = list(rf_pipeline.named_steps["classifier"].classes_)
    rf_pos_idx = rf_classes.index(1)
    rf_probs = rf_pipeline.predict_proba(X_test)[:, rf_pos_idx]

    # Reconstruct Logistic Regression baseline using a dedicated ColumnTransformer
    # matching train_model.py parameters exactly.
    logreg_preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ],
        remainder="drop",
    )
    logreg_pipeline = Pipeline(
        steps=[
            ("preprocessor", logreg_preprocessor),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=5000)),
        ]
    )
    logreg_pipeline.fit(X_train, y_train)
    lg_classes = list(logreg_pipeline.named_steps["classifier"].classes_)
    lg_pos_idx = lg_classes.index(1)
    lg_probs = logreg_pipeline.predict_proba(X_test)[:, lg_pos_idx]

    summary: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scikit_learn_version": sklearn.__version__,
        "dataset": {
            "name": DATA_PATH.name,
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_failures": int((y_train == 1).sum()),
            "test_failures": int((y_test == 1).sum()),
            "failure_rate": round(float(y.mean()), 4),
            "split_strategy": f"Stratified {int((1 - TEST_SIZE) * 100)}/{int(TEST_SIZE * 100)} train-test split (random_state={RANDOM_STATE})",
            "feature_columns": FEATURE_COLS,
            "excluded_columns": EXCLUDED_FEATURES,
            "target_column": TARGET_COL,
            "observed_feature_ranges": _compute_observed_ranges(df),
        },
        "models": {
            "logistic_regression": _evaluate_model(
                model_key="logistic_regression",
                display_name="Logistic Regression (Baseline)",
                source_note=(
                    "Reconstructed on the exact train_model.py stratified 80/20 split using "
                    "StandardScaler + OneHotEncoder(handle_unknown='ignore') and "
                    "LogisticRegression(class_weight='balanced', max_iter=5000) because only "
                    "models/rf_pipeline.joblib was persisted originally."
                ),
                y_true=y_test,
                probs=lg_probs,
            ),
            "random_forest": _evaluate_model(
                model_key="random_forest",
                display_name="Random Forest Classifier (Primary)",
                source_note=(
                    "Evaluated directly from the preserved models/rf_pipeline.joblib artifact "
                    "(n_estimators=300, min_samples_leaf=2, class_weight='balanced', random_state=42) "
                    "on the held-out 2,000-row test split."
                ),
                y_true=y_test,
                probs=rf_probs,
            ),
        },
        "notes": {
            "threshold_and_calibration": (
                "Adjusting the classification threshold changes the decision boundary "
                "(predicted failure when P(failure) >= threshold), altering precision, recall, "
                "false positives, and false negatives. Threshold changes do NOT automatically "
                "recalibrate underlying predicted probabilities, and class_weight='balanced' "
                "shifts raw model probability scores upward relative to the 3.39% dataset prevalence."
            ),
            "curve_computation": (
                "Scalar ROC-AUC and PR-AUC are computed over all 2,000 held-out test predictions "
                "without downsampling. Displayed PR curve points may be uniformly downsampled to "
                "at most 200 points (preserving endpoints) for compact API responses."
            ),
            "error_tradeoff": (
                "False Positives (FP) represent normal observations flagged as failures (unnecessary "
                "maintenance inspections). False Negatives (FN) represent missed actual failures "
                "(unplanned downtime risk). Because only 68 of 2,000 test records are failures, "
                "PR-AUC and precision-recall trade-offs are more informative than raw accuracy."
            ),
        },
    }
    return summary


def main() -> None:
    summary = generate_evaluation_summary()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    rf_m = summary["models"]["random_forest"]["metrics"]
    lg_m = summary["models"]["logistic_regression"]["metrics"]
    print(f"Wrote {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size} bytes)")
    print(f"Logistic Regression: {lg_m}")
    print(f"Random Forest      : {rf_m}")


if __name__ == "__main__":
    main()
