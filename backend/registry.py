"""SQLite metadata registry, versioning transactions, baseline seeding, and artifact loading."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from backend.database import (
    compute_file_sha256,
    get_connection,
    sanitize_error_message,
    resolve_managed_path,
    utc_now_iso,
    validate_safe_id,
)

BASELINE_DATASET_ID = "ai4i_2020_v1"
BASELINE_MODEL_ID = "ai4i_rf_v1"

_NON_RESOURCE_CHAR_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")
_ID_NAME_RE = re.compile(
    r"^(id|uid|udi|index|unnamed:\s*0|row_?id|serial|uuid|guid)$|_id$|\bid$",
    re.IGNORECASE,
)


def normalize_resource_name(raw_name: str, fallback: str = "custom") -> str:
    """Normalize a user-supplied dataset or model name to a safe 1-48 char identifier."""
    text = (raw_name or "").strip().lower()
    cleaned = _NON_RESOURCE_CHAR_RE.sub("_", text)
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("_")
    cleaned = cleaned[:48].rstrip("_")
    return cleaned if cleaned else fallback


def _sanitize_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return numeric


def _inspect_baseline_dataframe(
    df: pd.DataFrame,
    suggested_features_hint: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build schema-conforming column metadata and inspection summary for ai4i2020.csv."""
    record_count = int(len(df))
    column_count = int(len(df.columns))
    duplicate_rows = int(df.duplicated().sum())

    columns: list[dict[str, Any]] = []
    target_candidates: list[str] = []
    inferred_suggested: list[str] = []

    for col in df.columns:
        col_name = str(col)
        series = df[col]
        inferred_dtype = str(series.dtype)

        if pd.api.types.is_bool_dtype(series):
            kind = "categorical"
        elif pd.api.types.is_numeric_dtype(series):
            kind = "numeric"
        elif pd.api.types.is_datetime64_any_dtype(series):
            kind = "datetime"
        else:
            kind = "categorical"

        missing_count = int(series.isna().sum())
        non_null_count = record_count - missing_count
        missing_pct = round((missing_count / record_count) * 100.0, 2) if record_count > 0 else 0.0
        all_null = missing_count == record_count
        high_missing = missing_pct > 50.0

        non_finite_count = 0
        numeric_stats: dict[str, float | None] | None = None
        top_categories: list[dict[str, Any]] | None = None

        if kind == "numeric":
            num_vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
            non_finite_count = int(np.isinf(num_vals).sum())
            finite_series = pd.Series(num_vals).replace([np.inf, -np.inf], np.nan).dropna()
            unique_count = int(finite_series.nunique())
            if len(finite_series) > 0:
                numeric_stats = {
                    "min": _sanitize_float(finite_series.min()),
                    "max": _sanitize_float(finite_series.max()),
                    "mean": _sanitize_float(finite_series.mean()),
                    "median": _sanitize_float(finite_series.median()),
                    "std": _sanitize_float(finite_series.std(ddof=1)) if len(finite_series) > 1 else 0.0,
                }
            else:
                numeric_stats = {"min": None, "max": None, "mean": None, "median": None, "std": None}
        else:
            non_null_series = series.dropna()
            unique_count = int(non_null_series.nunique())
            if kind == "categorical" and len(non_null_series) > 0:
                vc = non_null_series.astype(str).value_counts().head(10)
                top_categories = [{"value": str(k), "count": int(v)} for k, v in vc.items()]
            elif kind == "categorical":
                top_categories = []

        cardinality = unique_count
        is_binary_candidate = unique_count == 2
        is_constant = unique_count <= 1
        exceeds_categorical_cardinality = kind == "categorical" and unique_count > 20

        is_monotonic_int = False
        if kind == "numeric" and non_null_count >= 20 and unique_count == non_null_count:
            non_null_num = pd.to_numeric(series.dropna(), errors="coerce")
            if len(non_null_num) > 0 and np.all(np.isfinite(non_null_num)) and np.all(
                np.equal(np.mod(non_null_num, 1), 0)
            ):
                diffs = np.diff(non_null_num.to_numpy(dtype=np.int64))
                is_monotonic_int = bool(np.all(diffs == 1) or np.all(diffs == -1))

        unique_ratio = unique_count / max(non_null_count, 1)
        is_identifier_like = bool(
            (
                non_null_count >= 20
                and unique_count == non_null_count
                and (
                    kind == "categorical"
                    or is_monotonic_int
                    or bool(_ID_NAME_RE.search(col_name))
                )
            )
            or (kind == "categorical" and unique_count > 20 and unique_ratio >= 0.95)
            or (bool(_ID_NAME_RE.search(col_name)) and unique_ratio >= 0.80)
        )

        col_warnings: list[str] = []
        if is_identifier_like:
            col_warnings.append("Column appears identifier-like and should typically be excluded.")
        if exceeds_categorical_cardinality:
            col_warnings.append("Categorical cardinality exceeds 20 unique values.")

        if is_binary_candidate:
            target_candidates.append(col_name)
        if (
            kind in ("numeric", "categorical")
            and not exceeds_categorical_cardinality
            and not is_identifier_like
            and not is_constant
            and not all_null
        ):
            inferred_suggested.append(col_name)

        columns.append(
            {
                "name": col_name,
                "inferred_dtype": inferred_dtype,
                "kind": kind,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "non_finite_count": non_finite_count,
                "unique_count": unique_count,
                "cardinality": cardinality,
                "numeric_stats": numeric_stats,
                "top_categories": top_categories,
                "is_binary_candidate": is_binary_candidate,
                "is_constant": is_constant,
                "is_identifier_like": is_identifier_like,
                "exceeds_categorical_cardinality": exceeds_categorical_cardinality,
                "high_missing": high_missing,
                "all_null": all_null,
                "warnings": col_warnings,
            }
        )

    if "Machine failure" in df.columns:
        baseline_target_candidates = ["Machine failure"]
    else:
        baseline_target_candidates = target_candidates

    if suggested_features_hint:
        col_set = {str(c) for c in df.columns}
        suggested_features = [c for c in suggested_features_hint if c in col_set]
    else:
        suggested_features = [c for c in inferred_suggested if c not in baseline_target_candidates]

    inspection = {
        "record_count": record_count,
        "column_count": column_count,
        "duplicate_rows": duplicate_rows,
        "columns": columns,
        "target_candidates": baseline_target_candidates,
        "suggested_features": suggested_features,
        "dataset_warnings": [],
    }
    return columns, inspection


def seed_baseline_registry(
    db_path: Path,
    *,
    csv_path: Path,
    model_path: Path,
    eval_path: Path,
) -> None:
    """Idempotently seed baseline AI4I 2020 dataset, RF model, and app_state."""
    csv_file = Path(csv_path)
    model_file = Path(model_path)
    eval_file = Path(eval_path)

    if not csv_file.is_file() or not model_file.is_file():
        return

    conn = get_connection(db_path)
    try:
        has_ds = conn.execute(
            "SELECT 1 FROM datasets WHERE dataset_id = ?", (BASELINE_DATASET_ID,)
        ).fetchone()
        has_mdl = conn.execute(
            "SELECT 1 FROM models WHERE model_id = ?", (BASELINE_MODEL_ID,)
        ).fetchone()
        has_state = conn.execute("SELECT 1 FROM app_state WHERE id = 1").fetchone()
        if has_ds is not None and has_mdl is not None and has_state is not None:
            return
    finally:
        conn.close()

    eval_data: dict[str, Any] | None = None
    if eval_file.is_file():
        with eval_file.open("r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        if isinstance(loaded, dict):
            eval_data = loaded

    eval_dataset = eval_data.get("dataset", {}) if eval_data else {}
    eval_rf = (eval_data.get("models", {}) if eval_data else {}).get("random_forest", {})

    df = pd.read_csv(csv_file)
    default_features = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Type",
    ]
    feature_columns: list[str] = list(eval_dataset.get("feature_columns") or default_features)
    excluded_raw: list[str] = list(
        eval_dataset.get("excluded_columns")
        or ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]
    )
    target_column = str(eval_dataset.get("target_column") or "Machine failure")

    columns_list, inspection_dict = _inspect_baseline_dataframe(
        df, suggested_features_hint=feature_columns
    )

    observed_ranges: dict[str, Any] = eval_dataset.get("observed_feature_ranges", {})
    feature_schema: list[dict[str, Any]] = []
    for feat in feature_columns:
        if feat == "Type" or (feat in df.columns and not pd.api.types.is_numeric_dtype(df[feat])):
            categories = (
                sorted(df[feat].dropna().astype(str).unique().tolist())
                if feat in df.columns
                else ["H", "L", "M"]
            )
            feature_schema.append(
                {
                    "name": feat,
                    "kind": "categorical",
                    "min": None,
                    "max": None,
                    "median": None,
                    "categories": categories,
                }
            )
        else:
            rng = observed_ranges.get(feat, {})
            col_series = (
                pd.to_numeric(df[feat], errors="coerce").dropna()
                if feat in df.columns
                else pd.Series(dtype=float)
            )
            min_val = _sanitize_float(rng.get("min"))
            max_val = _sanitize_float(rng.get("max"))
            if min_val is None and len(col_series) > 0:
                min_val = _sanitize_float(col_series.min())
            if max_val is None and len(col_series) > 0:
                max_val = _sanitize_float(col_series.max())
            median_val = (
                _sanitize_float(col_series.median())
                if len(col_series) > 0
                else _sanitize_float(rng.get("mean"))
            )
            feature_schema.append(
                {
                    "name": feat,
                    "kind": "numeric",
                    "min": min_val,
                    "max": max_val,
                    "median": median_val,
                    "categories": None,
                }
            )

    excluded_columns = [
        {"name": str(col), "reason": "excluded_baseline"} for col in excluded_raw
    ]
    hyperparameters = {
        "n_estimators": 300,
        "min_samples_leaf": 2,
        "class_weight": "balanced",
        "random_state": 42,
        "test_size": 0.2,
    }

    rf_metrics = eval_rf.get("metrics", {})
    metrics = {
        "accuracy": _sanitize_float(rf_metrics.get("accuracy")) or 0.0,
        "precision": _sanitize_float(rf_metrics.get("precision")) or 0.0,
        "recall": _sanitize_float(rf_metrics.get("recall")) or 0.0,
        "f1_score": _sanitize_float(rf_metrics.get("f1_score")) or 0.0,
        "roc_auc": _sanitize_float(rf_metrics.get("roc_auc")),
        "pr_auc": _sanitize_float(rf_metrics.get("pr_auc")),
        "roc_auc_note": None,
        "pr_auc_note": None,
    }

    rf_cm = eval_rf.get("confusion_matrix", {})
    tn = int(rf_cm.get("tn", 0))
    fp = int(rf_cm.get("fp", 0))
    fn = int(rf_cm.get("fn", 0))
    tp = int(rf_cm.get("tp", 0))
    matrix = rf_cm.get("matrix") or [[tn, fp], [fn, tp]]
    confusion_matrix = {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "matrix": [[int(cell) for cell in row] for row in matrix],
    }

    total_rows = int(eval_dataset.get("total_rows", len(df)))
    train_rows = int(eval_dataset.get("train_rows", int(total_rows * 0.8)))
    test_rows = int(eval_dataset.get("test_rows", total_rows - train_rows))
    train_failures = int(eval_dataset.get("train_failures", 0))
    test_failures = int(eval_dataset.get("test_failures", 0))
    split_metadata = {
        "total_record_count": total_rows,
        "train_record_count": train_rows,
        "test_record_count": test_rows,
        "test_size": 0.2,
        "stratified": True,
        "train_class_distribution": {
            "0": max(0, train_rows - train_failures),
            "1": train_failures,
        },
        "test_class_distribution": {
            "0": max(0, test_rows - test_failures),
            "1": test_failures,
        },
        "test_minority_count": min(max(0, test_rows - test_failures), test_failures),
    }

    csv_size = int(csv_file.stat().st_size)
    csv_sha256 = compute_file_sha256(csv_file)
    model_sha256 = compute_file_sha256(model_file)
    now_iso = utc_now_iso()
    eval_rel_path = "models/evaluation_summary.json" if eval_file.is_file() else None

    conn = get_connection(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        conn.execute(
            """
            INSERT OR IGNORE INTO datasets (
                dataset_id, name, original_filename, version, is_baseline,
                file_path, file_size_bytes, sha256,
                row_count, column_count, duplicate_count,
                columns_json, inspection_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                BASELINE_DATASET_ID,
                "ai4i2020",
                "ai4i2020.csv",
                1,
                1,
                "data/ai4i2020.csv",
                csv_size,
                csv_sha256,
                int(len(df)),
                int(len(df.columns)),
                int(df.duplicated().sum()),
                json.dumps(columns_list, allow_nan=False),
                json.dumps(inspection_dict, allow_nan=False),
                now_iso,
            ),
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO models (
                model_id, dataset_id, name, version, version_num, is_baseline,
                status, algorithm, target_column, positive_label, negative_label,
                feature_columns_json, feature_schema_json, excluded_columns_json,
                hyperparameters_json, artifact_path, artifact_sha256, eval_path,
                shap_bg_path, shap_supported, shap_unsupported_reason,
                encoded_feature_count, failure_modes_supported,
                metrics_json, confusion_matrix_json, split_metadata_json,
                warnings_json, error_message, created_at, completed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                BASELINE_MODEL_ID,
                BASELINE_DATASET_ID,
                "ai4i_rf_baseline",
                "v1.0-baseline",
                1,
                1,
                "completed",
                "RandomForestClassifier",
                target_column,
                "1",
                "0",
                json.dumps(feature_columns, allow_nan=False),
                json.dumps(feature_schema, allow_nan=False),
                json.dumps(excluded_columns, allow_nan=False),
                json.dumps(hyperparameters, allow_nan=False),
                "models/rf_pipeline.joblib",
                model_sha256,
                eval_rel_path,
                None,
                1,
                None,
                8,
                1,
                json.dumps(metrics, allow_nan=False),
                json.dumps(confusion_matrix, allow_nan=False),
                json.dumps(split_metadata, allow_nan=False),
                "[]",
                None,
                now_iso,
                now_iso,
            ),
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO app_state (id, active_dataset_id, active_model_id, updated_at)
            VALUES (1, ?, ?, ?)
            """,
            (BASELINE_DATASET_ID, BASELINE_MODEL_ID, now_iso),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_app_state(db_path: Path) -> dict[str, Any] | None:
    """Return the singleton app_state row as a plain dict, or None if absent."""
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM app_state WHERE id = 1").fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def register_dataset(
    db_path: Path,
    *,
    dataset_id: str,
    name: str,
    original_filename: str,
    file_path: str,
    file_size_bytes: int,
    sha256: str,
    row_count: int,
    column_count: int,
    duplicate_count: int,
    columns_json: str,
    inspection_json: str,
) -> dict[str, Any]:
    """Atomically register a custom dataset with monotonically incrementing version per name."""
    validate_safe_id(dataset_id, "dataset_id")
    normalized_name = normalize_resource_name(name, fallback="custom_dataset")
    created_at = utc_now_iso()

    conn = get_connection(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        next_version_row = conn.execute(
            "SELECT COALESCE(MAX(version), 0) + 1 AS next_version FROM datasets WHERE name = ?",
            (normalized_name,),
        ).fetchone()
        version = int(next_version_row["next_version"])

        conn.execute(
            """
            INSERT INTO datasets (
                dataset_id, name, original_filename, version, is_baseline,
                file_path, file_size_bytes, sha256,
                row_count, column_count, duplicate_count,
                columns_json, inspection_json, created_at
            ) VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset_id,
                normalized_name,
                original_filename,
                version,
                file_path,
                int(file_size_bytes),
                sha256,
                int(row_count),
                int(column_count),
                int(duplicate_count),
                columns_json,
                inspection_json,
                created_at,
            ),
        )
        row = conn.execute(
            "SELECT * FROM datasets WHERE dataset_id = ?", (dataset_id,)
        ).fetchone()
        conn.commit()
        return dict(row)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_dataset(db_path: Path, dataset_id: str) -> dict[str, Any] | None:
    """Fetch a registered dataset row as a plain dict, or None if not found."""
    validate_safe_id(dataset_id, "dataset_id")
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM datasets WHERE dataset_id = ?", (dataset_id,)
        ).fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def list_datasets(db_path: Path) -> list[dict[str, Any]]:
    """List all registered datasets ordered by newest first."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM datasets ORDER BY created_at DESC, is_baseline DESC, version DESC"
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def create_training_model_record(
    db_path: Path,
    *,
    model_id: str,
    dataset_id: str,
    name: str,
    target_column: str,
    positive_label: str,
    negative_label: str,
    feature_columns: list[str],
    feature_schema: list[dict[str, Any]],
    excluded_columns: list[dict[str, Any]],
    hyperparameters: dict[str, Any],
) -> dict[str, Any]:
    """Atomically allocate a new running model record with version_num per dataset."""
    validate_safe_id(model_id, "model_id")
    validate_safe_id(dataset_id, "dataset_id")
    normalized_name = normalize_resource_name(name, fallback="custom_rf_model")
    created_at = utc_now_iso()

    feature_columns_json = json.dumps(feature_columns, allow_nan=False)
    feature_schema_json = json.dumps(feature_schema, allow_nan=False)
    excluded_columns_json = json.dumps(excluded_columns, allow_nan=False)
    hyperparameters_json = json.dumps(hyperparameters, allow_nan=False)

    conn = get_connection(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        ds_exists = conn.execute(
            "SELECT 1 FROM datasets WHERE dataset_id = ?", (dataset_id,)
        ).fetchone()
        if ds_exists is None:
            raise KeyError(f"Dataset '{dataset_id}' is not registered.")

        next_ver_row = conn.execute(
            "SELECT COALESCE(MAX(version_num), 0) + 1 AS next_ver FROM models WHERE dataset_id = ?",
            (dataset_id,),
        ).fetchone()
        version_num = int(next_ver_row["next_ver"])
        version = f"v{version_num}"

        conn.execute(
            """
            INSERT INTO models (
                model_id, dataset_id, name, version, version_num, is_baseline,
                status, algorithm, target_column, positive_label, negative_label,
                feature_columns_json, feature_schema_json, excluded_columns_json,
                hyperparameters_json, warnings_json, created_at
            ) VALUES (?, ?, ?, ?, ?, 0, 'running', 'RandomForestClassifier', ?, ?, ?, ?, ?, ?, ?, '[]', ?)
            """,
            (
                model_id,
                dataset_id,
                normalized_name,
                version,
                version_num,
                target_column,
                positive_label,
                negative_label,
                feature_columns_json,
                feature_schema_json,
                excluded_columns_json,
                hyperparameters_json,
                created_at,
            ),
        )
        row = conn.execute(
            "SELECT * FROM models WHERE model_id = ?", (model_id,)
        ).fetchone()
        conn.commit()
        return dict(row)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def complete_training_model_record(
    db_path: Path,
    *,
    model_id: str,
    feature_schema: list[dict[str, Any]],
    artifact_path: str,
    artifact_sha256: str,
    eval_path: str,
    shap_bg_path: str | None,
    shap_supported: bool,
    shap_unsupported_reason: str | None,
    encoded_feature_count: int,
    metrics: dict[str, Any],
    confusion_matrix: dict[str, Any],
    split_metadata: dict[str, Any],
    warnings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Finalize a custom model record as completed with metrics and artifact references."""
    validate_safe_id(model_id, "model_id")
    completed_at = utc_now_iso()

    feature_schema_json = json.dumps(feature_schema, allow_nan=False)
    metrics_json = json.dumps(metrics, allow_nan=False)
    confusion_matrix_json = json.dumps(confusion_matrix, allow_nan=False)
    split_metadata_json = json.dumps(split_metadata, allow_nan=False)
    warnings_json = json.dumps(warnings, allow_nan=False)

    conn = get_connection(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        existing = conn.execute(
            "SELECT is_baseline FROM models WHERE model_id = ?", (model_id,)
        ).fetchone()
        if existing is None:
            raise KeyError(f"Model '{model_id}' is not registered.")
        if int(existing["is_baseline"]) != 0:
            raise ValueError("Baseline model record is immutable.")

        conn.execute(
            """
            UPDATE models SET
                status = 'completed',
                feature_schema_json = ?,
                artifact_path = ?,
                artifact_sha256 = ?,
                eval_path = ?,
                shap_bg_path = ?,
                shap_supported = ?,
                shap_unsupported_reason = ?,
                encoded_feature_count = ?,
                failure_modes_supported = 0,
                metrics_json = ?,
                confusion_matrix_json = ?,
                split_metadata_json = ?,
                warnings_json = ?,
                error_message = NULL,
                completed_at = ?
            WHERE model_id = ?
            """,
            (
                feature_schema_json,
                artifact_path,
                artifact_sha256,
                eval_path,
                shap_bg_path,
                1 if shap_supported else 0,
                shap_unsupported_reason,
                int(encoded_feature_count),
                metrics_json,
                confusion_matrix_json,
                split_metadata_json,
                warnings_json,
                completed_at,
                model_id,
            ),
        )
        row = conn.execute(
            "SELECT * FROM models WHERE model_id = ?", (model_id,)
        ).fetchone()
        conn.commit()
        return dict(row)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def fail_training_model_record(
    db_path: Path,
    *,
    model_id: str,
    error_message: str,
) -> dict[str, Any]:
    """Mark a custom model record as failed and clear any partial artifact references."""
    validate_safe_id(model_id, "model_id")
    safe_message = sanitize_error_message(error_message)
    completed_at = utc_now_iso()

    conn = get_connection(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        existing = conn.execute(
            "SELECT is_baseline FROM models WHERE model_id = ?", (model_id,)
        ).fetchone()
        if existing is None:
            raise KeyError(f"Model '{model_id}' is not registered.")
        if int(existing["is_baseline"]) != 0:
            raise ValueError("Baseline model record is immutable.")

        conn.execute(
            """
            UPDATE models SET
                status = 'failed',
                artifact_path = NULL,
                artifact_sha256 = NULL,
                eval_path = NULL,
                shap_bg_path = NULL,
                error_message = ?,
                completed_at = ?
            WHERE model_id = ?
            """,
            (safe_message, completed_at, model_id),
        )
        row = conn.execute(
            "SELECT * FROM models WHERE model_id = ?", (model_id,)
        ).fetchone()
        conn.commit()
        return dict(row)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_model(db_path: Path, model_id: str) -> dict[str, Any] | None:
    """Fetch a registered model row as a plain dict, or None if not found."""
    validate_safe_id(model_id, "model_id")
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM models WHERE model_id = ?", (model_id,)
        ).fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def list_models(db_path: Path, *, dataset_id: str | None = None) -> list[dict[str, Any]]:
    """List registered models, optionally filtered by dataset_id."""
    conn = get_connection(db_path)
    try:
        if dataset_id is not None:
            validate_safe_id(dataset_id, "dataset_id")
            rows = conn.execute(
                "SELECT * FROM models WHERE dataset_id = ? ORDER BY version_num DESC, created_at DESC",
                (dataset_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM models ORDER BY created_at DESC, version_num DESC"
            ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def load_registered_model_artifact(
    db_path: Path,
    storage_root: Path,
    model_id: str,
) -> Any:
    """Verify registration, containment, and SHA-256 digest before loading a custom joblib model."""
    validate_safe_id(model_id, "model_id")
    row = get_model(db_path, model_id)
    if row is None:
        raise FileNotFoundError(f"Model '{model_id}' is not registered.")
    if int(row["is_baseline"]) != 0:
        raise ValueError("Baseline model artifact cannot be loaded via custom artifact loader.")
    if row["status"] != "completed":
        raise ValueError(f"Model '{model_id}' is not completed (status={row['status']!r}).")
    if not row["artifact_path"] or not row["artifact_sha256"]:
        raise ValueError(f"Model '{model_id}' has no registered artifact path or SHA-256 digest.")

    artifact_full_path = resolve_managed_path(storage_root, row["artifact_path"])
    if not artifact_full_path.is_file():
        raise FileNotFoundError(f"Model artifact file does not exist for '{model_id}'.")

    actual_sha256 = compute_file_sha256(artifact_full_path)
    expected_sha256 = str(row["artifact_sha256"]).lower()
    if actual_sha256.lower() != expected_sha256:
        raise ValueError(f"SHA-256 integrity check failed for model '{model_id}'.")

    return joblib.load(artifact_full_path)


def load_registered_shap_background(
    db_path: Path,
    storage_root: Path,
    model_id: str,
) -> dict[str, Any]:
    """Verify registration and containment before loading a custom model's SHAP background."""
    validate_safe_id(model_id, "model_id")
    row = get_model(db_path, model_id)
    if row is None:
        raise FileNotFoundError(f"Model '{model_id}' is not registered.")
    if int(row["is_baseline"]) != 0:
        raise ValueError("Baseline model uses AI4I dataset directly for SHAP background.")
    if row["status"] != "completed":
        raise ValueError(f"Model '{model_id}' is not completed (status={row['status']!r}).")
    if not bool(row["shap_supported"]) or not row["shap_bg_path"]:
        reason = row.get("shap_unsupported_reason") or "SHAP background is unavailable for this model."
        raise ValueError(reason)

    shap_bg_full_path = resolve_managed_path(storage_root, row["shap_bg_path"])
    if not shap_bg_full_path.is_file():
        raise FileNotFoundError(f"SHAP background artifact does not exist for '{model_id}'.")

    payload = joblib.load(shap_bg_full_path)
    if not isinstance(payload, dict) or "background_df" not in payload:
        raise ValueError(f"SHAP background artifact for '{model_id}' is invalid.")
    return payload


def set_active_model(db_path: Path, model_id: str) -> dict[str, Any]:
    """Atomically persist active_dataset_id and active_model_id in app_state."""
    validate_safe_id(model_id, "model_id")
    updated_at = utc_now_iso()

    conn = get_connection(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        model_row = conn.execute(
            "SELECT model_id, dataset_id, status FROM models WHERE model_id = ?",
            (model_id,),
        ).fetchone()
        if model_row is None:
            raise KeyError(f"Model '{model_id}' is not registered.")
        if str(model_row["status"]) != "completed":
            raise ValueError(
                f"Model '{model_id}' cannot be activated because status is '{model_row['status']}'."
            )

        dataset_id = str(model_row["dataset_id"])
        ds_row = conn.execute(
            "SELECT dataset_id FROM datasets WHERE dataset_id = ?",
            (dataset_id,),
        ).fetchone()
        if ds_row is None:
            raise KeyError(f"Dataset '{dataset_id}' for model '{model_id}' is not registered.")

        conn.execute(
            """
            INSERT INTO app_state (id, active_dataset_id, active_model_id, updated_at)
            VALUES (1, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                active_dataset_id = excluded.active_dataset_id,
                active_model_id = excluded.active_model_id,
                updated_at = excluded.updated_at
            """,
            (dataset_id, model_id, updated_at),
        )
        state_row = conn.execute("SELECT * FROM app_state WHERE id = 1").fetchone()
        conn.commit()
        return dict(state_row)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
