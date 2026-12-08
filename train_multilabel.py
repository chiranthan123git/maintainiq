#!/usr/bin/env python3
"""
Phase 3 - Multi-label failure-mode classifier training & evaluation.

Trains five independent binary Random Forest pipelines (one each for TWF, HDF,
PWF, OSF, RNF) using ONLY the six operating features from data/ai4i2020.csv.
Never reads, modifies, or overwrites models/rf_pipeline.joblib or data/ai4i2020.csv.

Outputs (under models/failure_modes/):
    - twf_pipeline.joblib
    - hdf_pipeline.joblib
    - pwf_pipeline.joblib
    - osf_pipeline.joblib
    - rnf_pipeline.joblib
    - evaluation.json
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "ai4i2020.csv"
OUTPUT_DIR = PROJECT_ROOT / "models" / "failure_modes"

NUMERIC_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
CATEGORICAL_COLS = ["Type"]
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS
EXCLUDED_COLUMNS = [
    "UDI",
    "Product ID",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

FAILURE_MODES_META: dict[str, dict[str, str]] = {
    "HDF": {
        "name": "Heat Dissipation Failure",
        "reliability": "strong",
        "evidence_note": (
            "Learnable from Process temperature, Air temperature, and Rotational speed "
            "patterns in AI4I 2020. Predictions still reflect synthetic dataset rules, "
            "not a confirmed physical diagnosis."
        ),
    },
    "PWF": {
        "name": "Power Failure",
        "reliability": "strong",
        "evidence_note": (
            "Learnable from Rotational speed and Torque combinations in AI4I 2020. "
            "Predictions reflect synthetic dataset rules, not a confirmed physical diagnosis."
        ),
    },
    "OSF": {
        "name": "Overstrain Failure",
        "reliability": "strong",
        "evidence_note": (
            "Learnable from Tool wear, Torque, and Product Type interactions in AI4I 2020. "
            "Predictions reflect synthetic dataset rules, not a confirmed physical diagnosis."
        ),
    },
    "TWF": {
        "name": "Tool Wear Failure",
        "reliability": "weak",
        "evidence_note": (
            "Low reliability: only 46 total positive examples (9 in test). Using the "
            "OOF-selected 0.10 threshold prioritizes recall at the cost of many false "
            "positives (low precision), because failures above ~200 min tool wear are "
            "stochastic in AI4I 2020. Do not treat TWF predictions as reliable diagnoses."
        ),
    },
    "RNF": {
        "name": "Random Failure",
        "reliability": "unreliable",
        "evidence_note": (
            "Unreliable / near-random signal: RNF represents injected 0.1% random noise "
            "with only 19 total positives (4 in test, 18 with Machine failure=0). "
            "Test PR-AUC (~0.002) matches random chance; predictions are not actionable."
        ),
    },
}

CANONICAL_MODE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
FAILURE_MODE_ORDER = ["HDF", "PWF", "OSF", "TWF", "RNF"]
TEST_SIZE = 0.20
RANDOM_STATE = 42
OOF_MIN_F1_FOR_CUSTOM_THRESHOLD = 0.05


def _build_evidence_note(
    code: str,
    *,
    selected_th: float,
    total_pos: int,
    test_pos: int,
    metrics_selected: dict[str, Any],
    pr_auc: float,
) -> str:
    if code == "TWF":
        return (
            f"Low reliability: only {total_pos} total positive examples ({test_pos} in test). "
            f"Using the OOF-selected {selected_th:.2f} threshold prioritizes recall "
            f"({metrics_selected['recall']:.3f}) at the cost of many false positives "
            f"(precision {metrics_selected['precision']:.3f}, PR-AUC {pr_auc:.3f}), because "
            "failures above ~200 min tool wear are stochastic in AI4I 2020. "
            "Do not treat TWF predictions as reliable diagnoses."
        )
    if code == "RNF":
        return (
            f"Unreliable / near-random signal: RNF represents injected 0.1% random noise "
            f"with only {total_pos} total positives ({test_pos} in test, 18 with Machine failure=0). "
            f"Test PR-AUC ({pr_auc:.3f}) matches random chance; predictions are not actionable."
        )
    return FAILURE_MODES_META[code]["evidence_note"]


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ],
        remainder="drop",
    )


def _build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", _build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _compute_metrics_at_threshold(
    y_true: np.ndarray, probs: np.ndarray, threshold: float
) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = (
        int(v) for v in confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    )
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


def _select_oof_threshold(
    X_train: pd.DataFrame, y_train: np.ndarray
) -> tuple[float, float, str]:
    """Select decision threshold strictly on X_train via 5-fold StratifiedKFold OOF."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_pipeline = _build_pipeline()
    oof_probs = cross_val_predict(
        oof_pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    candidates = [round(i / 100, 2) for i in range(10, 91, 5)]
    best_th = 0.50
    best_oof_f1 = -1.0
    for th in candidates:
        score = float(f1_score(y_train, (oof_probs >= th).astype(int), zero_division=0))
        if score > best_oof_f1:
            best_oof_f1 = score
            best_th = th

    if best_oof_f1 < OOF_MIN_F1_FOR_CUSTOM_THRESHOLD:
        fallback_note = (
            f"OOF max F1 was {best_oof_f1:.4f} (< {OOF_MIN_F1_FOR_CUSTOM_THRESHOLD}); "
            "fell back to 0.50 instead of tuning threshold on noise."
        )
        return 0.50, round(best_oof_f1, 4), fallback_note

    return (
        best_th,
        round(best_oof_f1, 4),
        f"Selected via 5-fold StratifiedKFold OOF F1 optimization strictly on X_train (OOF F1={best_oof_f1:.4f}).",
    )


def train_and_evaluate() -> dict[str, Any]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    # Guard strictly against feature leakage.
    assert set(FEATURE_COLS).isdisjoint(EXCLUDED_COLUMNS), (
        "Input FEATURE_COLS must not overlap with excluded/target columns."
    )

    df = pd.read_csv(DATA_PATH)
    for col in [*FEATURE_COLS, *FAILURE_MODE_ORDER, "Machine failure"]:
        if col not in df.columns:
            raise ValueError(f"Dataset missing required column: '{col}'")

    # Build a shared multi-label stratified split across all 5 failure modes
    # using the canonical CSV column order (TWF, HDF, PWF, OSF, RNF).
    sigs = df[CANONICAL_MODE_COLUMNS].astype(int).astype(str).agg("".join, axis=1)
    sig_counts = sigs.value_counts()
    rare_sigs = set(sig_counts[sig_counts < 5].index)
    strat_key = sigs.apply(lambda s: "RARE_MULTI" if s in rare_sigs else s)

    X = df[FEATURE_COLS].copy()
    Y = df[CANONICAL_MODE_COLUMNS].astype(int)

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=TEST_SIZE, stratify=strat_key, random_state=RANDOM_STATE
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    mode_results: dict[str, Any] = {}

    for code in FAILURE_MODE_ORDER:
        y_tr = Y_train[code].values
        y_te = Y_test[code].values

        selected_th, oof_f1, th_note = _select_oof_threshold(X_train, y_tr)

        pipe = _build_pipeline()
        pipe.fit(X_train, y_tr)

        clf_classes = [int(c) for c in pipe.named_steps["classifier"].classes_]
        pos_idx = clf_classes.index(1)
        te_probs = pipe.predict_proba(X_test)[:, pos_idx]

        metrics_selected = _compute_metrics_at_threshold(y_te, te_probs, selected_th)
        metrics_default = _compute_metrics_at_threshold(y_te, te_probs, 0.50)

        pr_auc = round(float(average_precision_score(y_te, te_probs)), 4)
        roc_auc: float | None = None
        if len(np.unique(y_te)) == 2:
            roc_auc = round(float(roc_auc_score(y_te, te_probs)), 4)

        artifact_name = f"{code.lower()}_pipeline.joblib"
        artifact_path = OUTPUT_DIR / artifact_name
        joblib.dump(pipe, artifact_path)

        meta = FAILURE_MODES_META[code]
        evidence_note = _build_evidence_note(
            code,
            selected_th=selected_th,
            total_pos=int(Y[code].sum()),
            test_pos=int(y_te.sum()),
            metrics_selected=metrics_selected,
            pr_auc=pr_auc,
        )
        mode_results[code] = {
            "code": code,
            "name": meta["name"],
            "artifact_file": artifact_name,
            "reliability": meta["reliability"],
            "evidence_note": evidence_note,
            "selected_threshold": selected_th,
            "oof_best_f1": oof_f1,
            "threshold_selection_note": th_note,
            "sample_counts": {
                "total_positive": int(Y[code].sum()),
                "total_negative": int((Y[code] == 0).sum()),
                "prevalence": round(float(Y[code].mean()), 4),
                "train_positive": int(y_tr.sum()),
                "train_negative": int((y_tr == 0).sum()),
                "test_positive": int(y_te.sum()),
                "test_negative": int((y_te == 0).sum()),
            },
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "roc_auc_note": (
                "ROC-AUC can appear optimistically high on rare imbalanced targets (e.g. TWF) "
                "and is non-informative when test positives are extremely sparse (RNF: 4 rows). "
                "Prefer PR-AUC and precision/recall."
                if code in {"TWF", "RNF"}
                else "Evaluated on 2,000 held-out test records."
            ),
            "metrics_at_selected_threshold": metrics_selected,
            "metrics_at_default_threshold": metrics_default,
        }

    total_mode_occurrences = int(df[FAILURE_MODE_ORDER].sum().sum())
    unique_machine_failures = int(df["Machine failure"].sum())
    co_occurring_rows = int((df[FAILURE_MODE_ORDER].sum(axis=1) > 1).sum())
    rnf_without_mf = int(((df["RNF"] == 1) & (df["Machine failure"] == 0)).sum())
    mf_without_mode = int(
        ((df["Machine failure"] == 1) & (df[FAILURE_MODE_ORDER].sum(axis=1) == 0)).sum()
    )

    summary = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scikit_learn_version": sklearn.__version__,
        "model_architecture": (
            "Five independent binary pipelines: ColumnTransformer(StandardScaler + "
            "OneHotEncoder(handle_unknown='ignore')) -> RandomForestClassifier("
            "n_estimators=300, min_samples_leaf=2, class_weight='balanced', random_state=42)"
        ),
        "feature_columns": FEATURE_COLS,
        "excluded_columns": EXCLUDED_COLUMNS,
        "split": {
            "strategy": (
                "Shared multi-label stratified 80/20 split on 5-bit failure-mode "
                "signatures (signatures with <5 occurrences grouped as RARE_MULTI, random_state=42)"
            ),
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "multi_label_rows_train": int((Y_train.sum(axis=1) > 1).sum()),
            "multi_label_rows_test": int((Y_test.sum(axis=1) > 1).sum()),
        },
        "dataset_label_facts": {
            "unique_machine_failure_records": unique_machine_failures,
            "total_failure_mode_occurrences": total_mode_occurrences,
            "co_occurring_failure_mode_rows": co_occurring_rows,
            "rnf_active_with_machine_failure_zero": rnf_without_mf,
            "machine_failure_active_with_no_mode_flag": mf_without_mode,
        },
        "notes": {
            "non_exclusivity": (
                "Failure modes are non-exclusive (373 occurrences across 339 unique failed "
                "records in AI4I 2020; 24 rows exhibit multiple simultaneous modes). "
                "Each mode probability is estimated independently and probabilities do NOT "
                "sum to 100% or to the overall Machine failure probability."
            ),
            "synthetic_labels": (
                "All models were trained on synthetic AI4I 2020 benchmark labels and do "
                "not constitute confirmed physical equipment diagnoses."
            ),
            "imbalance_and_smote": (
                "Handled via class_weight='balanced' and out-of-fold threshold evaluation "
                "on X_train without SMOTE."
            ),
        },
        "modes": mode_results,
    }

    eval_path = OUTPUT_DIR / "evaluation.json"
    eval_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    summary = train_and_evaluate()
    print(f"Saved multi-label artifacts to {OUTPUT_DIR}")
    print(
        f"{'Mode':<4s} | {'Rel.':<10s} | {'Th*':>4s} | {'Test+':>5s} | "
        f"{'Prec@Th*':>8s} | {'Rec@Th*':>7s} | {'F1@Th*':>6s} | {'PR-AUC':>6s} | {'ROC-AUC':>7s}"
    )
    print("-" * 82)
    for code in FAILURE_MODE_ORDER:
        m = summary["modes"][code]
        ms = m["metrics_at_selected_threshold"]
        roc_str = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "N/A"
        print(
            f"{code:<4s} | {m['reliability']:<10s} | {m['selected_threshold']:>4.2f} | "
            f"{m['sample_counts']['test_positive']:>5d} | {ms['precision']:>8.4f} | "
            f"{ms['recall']:>7.4f} | {ms['f1_score']:>6.4f} | {m['pr_auc']:>6.4f} | {roc_str:>7s}"
        )


if __name__ == "__main__":
    main()
