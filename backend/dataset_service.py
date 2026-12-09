"""Custom CSV dataset upload, parsing, inspection, and validation service."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import uuid
import warnings
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import UploadFile

from backend.database import (
    atomic_write_bytes,
    resolve_managed_path,
    sanitize_error_message,
    validate_safe_id,
)
from backend.registry import (
    get_dataset,
    normalize_resource_name,
    register_dataset,
)

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024
MAX_ROWS = 50_000
MIN_ROWS = 100
MIN_MINORITY_SAMPLES = 20
MAX_CATEGORICAL_CARDINALITY = 20
MAX_COLUMNS = 200
MIN_COLUMNS = 2

UPLOAD_CHUNK_SIZE = 65_536
ALLOWED_UPLOAD_CONTENT_TYPES = frozenset(
    {
        "text/csv",
        "application/csv",
        "application/vnd.ms-excel",
        "text/plain",
        "application/octet-stream",
    }
)
POSITIVE_LABEL_PRIORITY = ("1", "true", "yes", "failure", "fail", "positive")
ID_NAME_RE = re.compile(
    r"^(id|uid|udi|index|unnamed:\s*0|row_?id|serial|uuid|guid)$|_id$|\bid$",
    re.I,
)


class DatasetUploadError(Exception):
    """Structured error raised for invalid CSV uploads or dataset operations."""

    def __init__(self, detail: str, status_code: int = 400) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class DatasetNotFoundError(Exception):
    """Raised when a requested dataset record or artifact cannot be found."""


def _sanitize_float(val: Any, *, ndigits: int | None = None) -> float | None:
    if val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    if ndigits is not None:
        num = round(num, ndigits)
        if num == -0.0:
            num = 0.0
    return num


def _sanitize_for_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return _sanitize_float(value)
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _issue(
    code: str,
    severity: Literal["error", "warning", "info"],
    message: str,
    column: str | None = None,
) -> dict[str, Any]:
    return {
        "code": code,
        "severity": severity,
        "message": message,
        "column": column,
    }


def validate_upload_filename(filename: str | None) -> str:
    """Validate an uploaded CSV filename against traversal and unsafe characters."""
    if filename is None or not isinstance(filename, str) or filename.strip() == "":
        raise DatasetUploadError("Uploaded filename must not be empty.", status_code=400)

    if (
        "\x00" in filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or ":" in filename
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in filename)
    ):
        raise DatasetUploadError("Uploaded filename contains unsafe or invalid characters.", status_code=400)

    clean_name = filename.strip()
    drive, _ = os.path.splitdrive(clean_name)
    if drive or Path(clean_name).name != clean_name:
        raise DatasetUploadError("Uploaded filename must not contain path components.", status_code=400)

    parsed = Path(clean_name)
    if parsed.stem.strip() == "":
        raise DatasetUploadError("Uploaded filename must have a valid name before '.csv'.", status_code=400)
    if parsed.suffix.lower() != ".csv":
        raise DatasetUploadError("Only '.csv' files are supported.", status_code=400)

    return clean_name


def validate_upload_content_type(content_type: str | None) -> None:
    """Validate optional upload MIME type against allowed CSV media types."""
    if content_type is None or content_type.strip() == "":
        return

    media_type = content_type.split(";", 1)[0].strip().lower()
    if media_type == "":
        return

    if media_type not in ALLOWED_UPLOAD_CONTENT_TYPES:
        raise DatasetUploadError(
            f"Unsupported content type '{media_type}'. Only CSV file uploads are allowed.",
            status_code=400,
        )


async def read_bounded_upload_bytes(
    file: UploadFile, max_bytes: int = MAX_FILE_SIZE_BYTES
) -> bytes:
    """Read an UploadFile in 64 KB chunks while enforcing a hard byte limit."""
    chunks: list[bytes] = []
    total_bytes = 0

    while True:
        chunk = await file.read(UPLOAD_CHUNK_SIZE)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            limit_mb = max_bytes / (1024 * 1024)
            limit_desc = f"{int(limit_mb)} MB" if limit_mb.is_integer() else f"{max_bytes} bytes"
            raise DatasetUploadError(
                f"Uploaded file exceeds the maximum allowed size of {limit_desc}.",
                status_code=413,
            )
        chunks.append(chunk)

    raw_bytes = b"".join(chunks)
    if len(raw_bytes) == 0:
        raise DatasetUploadError("Uploaded CSV file is empty.", status_code=400)

    return raw_bytes


def parse_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Decode and parse uploaded CSV bytes with strict header and size guards."""
    if len(raw_bytes) == 0:
        raise DatasetUploadError("Uploaded CSV file is empty.", status_code=400)
    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        raise DatasetUploadError(
            f"Uploaded file exceeds the maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB.",
            status_code=413,
        )
    if b"\x00" in raw_bytes:
        raise DatasetUploadError(
            "Uploaded file contains null bytes and is not a valid text CSV.",
            status_code=400,
        )

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetUploadError(
            "Uploaded file could not be decoded as UTF-8 CSV text.",
            status_code=400,
        ) from exc

    try:
        headers = next(csv.reader(io.StringIO(text)))
    except (StopIteration, csv.Error) as exc:
        raise DatasetUploadError(
            "CSV file is empty or does not contain a valid header row.",
            status_code=422,
        ) from exc

    if not headers or any(h.strip() == "" for h in headers):
        raise DatasetUploadError(
            "CSV header row contains empty column names.",
            status_code=422,
        )
    if len(set(headers)) != len(headers):
        raise DatasetUploadError(
            "CSV header row contains duplicate column names.",
            status_code=422,
        )
    if len(headers) < MIN_COLUMNS:
        raise DatasetUploadError(
            f"CSV must contain at least {MIN_COLUMNS} columns (target and at least one feature).",
            status_code=422,
        )
    if len(headers) > MAX_COLUMNS:
        raise DatasetUploadError(
            f"CSV contains {len(headers)} columns, exceeding the maximum allowed limit of {MAX_COLUMNS}.",
            status_code=422,
        )

    try:
        df = pd.read_csv(io.StringIO(text), nrows=MAX_ROWS + 1)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, csv.Error, ValueError) as exc:
        raise DatasetUploadError(
            f"Malformed CSV content: {exc}",
            status_code=422,
        ) from exc

    if len(df) > MAX_ROWS:
        raise DatasetUploadError(
            f"CSV exceeds the maximum allowed limit of {MAX_ROWS:,} rows.",
            status_code=422,
        )
    if len(df) < MIN_ROWS:
        raise DatasetUploadError(
            f"CSV contains {len(df)} rows; at least {MIN_ROWS} rows are required.",
            status_code=422,
        )
    if df.shape[1] < MIN_COLUMNS or df.shape[1] > MAX_COLUMNS:
        raise DatasetUploadError(
            f"CSV column count ({df.shape[1]}) must be between {MIN_COLUMNS} and {MAX_COLUMNS}.",
            status_code=422,
        )

    return df


def canonical_label(value: Any) -> str:
    """Normalize target or categorical label values deterministically to strings."""
    if isinstance(value, (bool, np.bool_)):
        return "True" if bool(value) else "False"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if math.isfinite(fval) and fval.is_integer():
            return str(int(fval))
        return str(value)
    return str(value)


def _infer_column_kind(series: pd.Series) -> Literal["numeric", "categorical", "datetime", "other"]:
    if pd.api.types.is_bool_dtype(series):
        return "categorical"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    is_string_like = (
        pd.api.types.is_string_dtype(series)
        or pd.api.types.is_object_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )
    if not is_string_like:
        return "other"

    non_null = series.dropna()
    if len(non_null) > 0:
        sample = non_null.iloc[:200]
        sample_str = sample.astype(str).str.strip()
        numeric_coerced = pd.to_numeric(sample_str, errors="coerce")
        non_numeric_mask = numeric_coerced.isna()
        # Only test datetime parsing when values are not purely numeric strings.
        if float(non_numeric_mask.mean()) >= 0.5:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed_dt = pd.to_datetime(
                    sample_str[non_numeric_mask],
                    format="mixed",
                    errors="coerce",
                )
            if float(parsed_dt.notna().mean()) >= 0.90:
                return "datetime"

    return "categorical"


def _is_monotonic_integer_sequence(series: pd.Series) -> bool:
    non_null = pd.to_numeric(series, errors="coerce").dropna()
    if len(non_null) == 0:
        return False
    arr = non_null.to_numpy(dtype="float64")
    if not np.all(np.isfinite(arr)):
        return False
    if not np.all(arr == np.floor(arr)):
        return False
    return bool(non_null.is_monotonic_increasing or non_null.is_monotonic_decreasing)


def _inspect_column(df: pd.DataFrame, col_name: str) -> dict[str, Any]:
    series = df[col_name]
    record_count = int(len(df))
    inferred_dtype = str(series.dtype)
    kind = _infer_column_kind(series)

    missing_count = int(series.isna().sum())
    non_null_count = record_count - missing_count
    missing_pct = round((missing_count / record_count) * 100.0, 2) if record_count > 0 else 0.0
    unique_count = int(series.nunique(dropna=True))
    cardinality = unique_count

    non_finite_count = 0
    numeric_stats: dict[str, float | None] | None = None
    top_categories: list[dict[str, Any]] | None = None

    if kind == "numeric":
        num_series = pd.to_numeric(series, errors="coerce").astype("float64")
        non_finite_count = int(np.isinf(num_series.to_numpy()).sum())
        finite_series = num_series.replace([np.inf, -np.inf], np.nan).dropna()
        if len(finite_series) > 0:
            numeric_stats = {
                "min": _sanitize_float(finite_series.min()),
                "max": _sanitize_float(finite_series.max()),
                "mean": _sanitize_float(finite_series.mean()),
                "median": _sanitize_float(finite_series.median()),
                "std": _sanitize_float(finite_series.std()),
            }
        else:
            numeric_stats = {
                "min": None,
                "max": None,
                "mean": None,
                "median": None,
                "std": None,
            }
    elif kind == "categorical":
        vc = series.dropna().map(canonical_label).value_counts().head(10)
        top_categories = [{"value": str(k), "count": int(v)} for k, v in vc.items()]

    is_binary_candidate = bool(unique_count == 2)
    is_constant = bool(unique_count <= 1)

    name_matches_id = bool(ID_NAME_RE.search(col_name))
    uniqueness_ratio = unique_count / max(non_null_count, 1)
    is_identifier_like = bool(
        (
            non_null_count >= 20
            and unique_count == non_null_count
            and (
                kind == "categorical"
                or name_matches_id
                or (kind == "numeric" and _is_monotonic_integer_sequence(series))
            )
        )
        or (
            kind == "categorical"
            and unique_count > MAX_CATEGORICAL_CARDINALITY
            and uniqueness_ratio >= 0.95
        )
        or (name_matches_id and uniqueness_ratio >= 0.80)
    )

    exceeds_categorical_cardinality = bool(
        kind == "categorical" and unique_count > MAX_CATEGORICAL_CARDINALITY
    )
    high_missing = bool(missing_pct > 50.0)
    all_null = bool(missing_count == record_count)

    col_warnings: list[str] = []
    if all_null:
        col_warnings.append("Column contains only missing values.")
    elif high_missing:
        col_warnings.append(f"Column has {missing_pct:.1f}% missing values.")
    if non_finite_count > 0:
        col_warnings.append(f"Column contains {non_finite_count} non-finite (±inf) values.")
    if is_constant and not all_null:
        col_warnings.append("Column is constant (at most 1 unique value).")
    if is_identifier_like:
        col_warnings.append("Column appears to be an identifier and should be excluded from features.")
    if exceeds_categorical_cardinality:
        col_warnings.append(
            f"Categorical cardinality ({unique_count}) exceeds limit of {MAX_CATEGORICAL_CARDINALITY}."
        )
    if kind == "datetime":
        col_warnings.append("Datetime column cannot be used directly as a model feature.")
    elif kind == "other":
        col_warnings.append("Column type is unsupported for model training.")

    return {
        "name": str(col_name),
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


def inspect_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Compute a deterministic structural and statistical profile of a DataFrame."""
    record_count = int(len(df))
    column_count = int(df.shape[1])
    duplicate_rows = int(df.duplicated().sum())

    columns = [_inspect_column(df, str(col)) for col in df.columns]
    target_candidates = [c["name"] for c in columns if c["is_binary_candidate"]]
    suggested_features = [
        c["name"]
        for c in columns
        if (
            c["kind"] == "numeric"
            or (c["kind"] == "categorical" and c["cardinality"] <= MAX_CATEGORICAL_CARDINALITY)
        )
        and not c["is_identifier_like"]
        and not c["is_constant"]
        and not c["all_null"]
        and not (
            c["kind"] == "numeric"
            and c["numeric_stats"] is not None
            and c["numeric_stats"]["min"] is None
        )
    ]

    dataset_warnings: list[dict[str, Any]] = []
    if duplicate_rows > 0:
        dataset_warnings.append(
            _issue(
                "DUPLICATE_ROWS_DETECTED",
                "warning",
                f"Dataset contains {duplicate_rows} duplicate rows.",
                column=None,
            )
        )
    for col_info in columns:
        if col_info["non_finite_count"] > 0:
            dataset_warnings.append(
                _issue(
                    "NON_FINITE_VALUES_DETECTED",
                    "warning",
                    f"Column '{col_info['name']}' contains {col_info['non_finite_count']} non-finite (±inf) values.",
                    column=col_info["name"],
                )
            )

    return _sanitize_for_json(
        {
            "record_count": record_count,
            "column_count": column_count,
            "duplicate_rows": duplicate_rows,
            "columns": columns,
            "target_candidates": target_candidates,
            "suggested_features": suggested_features,
            "dataset_warnings": dataset_warnings,
        }
    )


def inspect_target_distribution(df: pd.DataFrame, target_column: str) -> dict[str, Any]:
    """Inspect class balance and usability for a candidate target column."""
    if target_column not in df.columns:
        raise DatasetUploadError(
            f"Target column '{target_column}' does not exist in the dataset.",
            status_code=422,
        )

    total_rows = int(len(df))
    non_null = df[target_column].dropna()
    usable_rows = int(len(non_null))
    missing_target_rows = total_rows - usable_rows

    if usable_rows == 0:
        return {
            "total_rows": total_rows,
            "usable_rows": 0,
            "missing_target_rows": missing_target_rows,
            "class_count": 0,
            "is_binary": False,
            "minority_class": None,
            "minority_count": 0,
            "classes": [],
        }

    labels = non_null.map(canonical_label)
    raw_counts = labels.value_counts().to_dict()
    counts = {str(k): int(v) for k, v in raw_counts.items()}

    sorted_items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    classes = [
        {
            "label": label,
            "count": count,
            "percentage": round((count / usable_rows) * 100.0, 2),
        }
        for label, count in sorted_items
    ]

    minority_label, minority_count = min(counts.items(), key=lambda kv: (kv[1], kv[0]))

    return _sanitize_for_json(
        {
            "total_rows": total_rows,
            "usable_rows": usable_rows,
            "missing_target_rows": missing_target_rows,
            "class_count": len(classes),
            "is_binary": len(classes) == 2,
            "minority_class": minority_label,
            "minority_count": int(minority_count),
            "classes": classes,
        }
    )


def validate_dataset_selection(
    df: pd.DataFrame,
    *,
    target_column: str,
    selected_features: list[str],
    positive_label: str | None = None,
) -> dict[str, Any]:
    """Validate target column, feature selections, and leakage guards without mutating df."""
    errors: list[dict[str, Any]] = []
    warnings_list: list[dict[str, Any]] = []
    target_distribution: dict[str, Any] | None = None
    resolved_pos: str | None = None
    resolved_neg: str | None = None
    feature_schema: list[dict[str, Any]] = []
    numeric_features: list[str] = []
    categorical_features: list[str] = []

    target_exists = target_column in df.columns
    if not target_exists:
        errors.append(
            _issue(
                "TARGET_NOT_FOUND",
                "error",
                f"Target column '{target_column}' does not exist in the dataset.",
                column=target_column,
            )
        )

    if not selected_features:
        errors.append(
            _issue(
                "EMPTY_FEATURE_SELECTION",
                "error",
                "At least one feature column must be selected.",
                column=None,
            )
        )

    seen_features: set[str] = set()
    reported_dups: set[str] = set()
    for feat in selected_features:
        if feat in seen_features and feat not in reported_dups:
            reported_dups.add(feat)
            errors.append(
                _issue(
                    "DUPLICATE_FEATURE_SELECTION",
                    "error",
                    f"Feature '{feat}' was selected more than once.",
                    column=feat,
                )
            )
        seen_features.add(feat)

    unique_features = list(dict.fromkeys(selected_features))
    for feat in unique_features:
        if feat not in df.columns:
            errors.append(
                _issue(
                    "UNKNOWN_FEATURE",
                    "error",
                    f"Selected feature '{feat}' does not exist in the dataset.",
                    column=feat,
                )
            )
        elif target_exists and feat == target_column:
            errors.append(
                _issue(
                    "TARGET_IN_FEATURES",
                    "error",
                    f"Target column '{target_column}' cannot be included in selected features.",
                    column=feat,
                )
            )

    df_valid = df
    y_canonical: pd.Series | None = None
    if target_exists:
        target_distribution = inspect_target_distribution(df, target_column)
        df_valid = df[df[target_column].notna()]
        missing_target_rows = int(target_distribution["missing_target_rows"])
        if missing_target_rows > 0:
            warnings_list.append(
                _issue(
                    "MISSING_TARGET_ROWS",
                    "warning",
                    f"{missing_target_rows} rows with missing target values will be excluded before training.",
                    column=target_column,
                )
            )

        usable_rows = int(len(df_valid))
        if usable_rows < MIN_ROWS:
            errors.append(
                _issue(
                    "INSUFFICIENT_USABLE_ROWS",
                    "error",
                    f"Dataset has {usable_rows} usable rows with non-null target; at least {MIN_ROWS} rows are required.",
                    column=target_column,
                )
            )

        y_canonical = df_valid[target_column].map(canonical_label)
        class_counts = {str(k): int(v) for k, v in y_canonical.value_counts().to_dict().items()}
        class_count = len(class_counts)

        if class_count == 0:
            errors.append(
                _issue(
                    "EMPTY_TARGET",
                    "error",
                    f"Target column '{target_column}' contains no non-null values.",
                    column=target_column,
                )
            )
        elif class_count == 1:
            errors.append(
                _issue(
                    "SINGLE_CLASS_TARGET",
                    "error",
                    f"Target column '{target_column}' contains only a single class; binary classification requires 2 classes.",
                    column=target_column,
                )
            )
        elif class_count > 2:
            errors.append(
                _issue(
                    "NON_BINARY_TARGET",
                    "error",
                    f"Target column '{target_column}' has {class_count} classes; only supervised binary classification (2 classes) is supported.",
                    column=target_column,
                )
            )
        else:
            minority_count = min(class_counts.values())
            if minority_count < MIN_MINORITY_SAMPLES:
                errors.append(
                    _issue(
                        "INSUFFICIENT_MINORITY_SAMPLES",
                        "error",
                        f"Minority class in '{target_column}' has only {minority_count} samples; at least {MIN_MINORITY_SAMPLES} are required.",
                        column=target_column,
                    )
                )

            class_labels = sorted(class_counts.keys())
            if positive_label is not None:
                canon_pos = canonical_label(positive_label)
                if canon_pos not in class_counts:
                    errors.append(
                        _issue(
                            "INVALID_POSITIVE_LABEL",
                            "error",
                            f"Positive label '{positive_label}' does not match observed target classes {class_labels}.",
                            column=target_column,
                        )
                    )
                else:
                    resolved_pos = canon_pos
                    resolved_neg = [lbl for lbl in class_labels if lbl != resolved_pos][0]
            else:
                lower_map = {lbl.strip().lower(): lbl for lbl in class_labels}
                for candidate in POSITIVE_LABEL_PRIORITY:
                    if candidate in lower_map:
                        resolved_pos = lower_map[candidate]
                        break
                if resolved_pos is None:
                    resolved_pos = min(
                        class_labels,
                        key=lambda lbl: (class_counts[lbl], lbl),
                    )
                resolved_neg = [lbl for lbl in class_labels if lbl != resolved_pos][0]

    eval_df = df_valid if (target_exists and len(df_valid) > 0) else df
    y_bin: np.ndarray | None = None
    if target_exists and len(df_valid) > 0 and y_canonical is not None and resolved_pos is not None:
        y_bin = (y_canonical == resolved_pos).astype(int).to_numpy()

    for feat in unique_features:
        if feat not in df.columns or (target_exists and feat == target_column):
            continue

        col_info = _inspect_column(eval_df, feat)
        kind = col_info["kind"]
        missing_count = int(col_info["missing_count"])
        non_finite_count = int(col_info["non_finite_count"])
        non_null_count = int(len(eval_df)) - missing_count
        unique_count = int(col_info["unique_count"])
        all_null = bool(col_info["all_null"])

        if kind == "numeric":
            x_num = pd.to_numeric(eval_df[feat], errors="coerce").to_numpy(dtype="float64")
            valid_mask = np.isfinite(x_num)
            finite_count = int(np.sum(valid_mask))
            effective_unique_count = int(pd.Series(x_num[valid_mask]).nunique()) if finite_count > 0 else 0
        else:
            x_num = np.empty(0, dtype="float64")
            valid_mask = np.empty(0, dtype=bool)
            finite_count = non_null_count
            effective_unique_count = unique_count

        if all_null or (kind == "numeric" and finite_count == 0):
            errors.append(
                _issue(
                    "ALL_NULL_FEATURE",
                    "error",
                    f"Feature '{feat}' contains only missing or non-finite values and cannot be used.",
                    column=feat,
                )
            )
            continue

        if kind in ("datetime", "other"):
            errors.append(
                _issue(
                    "UNSUPPORTED_FEATURE_TYPE",
                    "error",
                    f"Feature '{feat}' has unsupported type '{kind}' and cannot be used for model training.",
                    column=feat,
                )
            )
            continue

        if kind == "categorical" and unique_count > MAX_CATEGORICAL_CARDINALITY:
            errors.append(
                _issue(
                    "EXCESSIVE_CARDINALITY",
                    "error",
                    f"Categorical feature '{feat}' has {unique_count} unique values, exceeding the maximum allowed cardinality of {MAX_CATEGORICAL_CARDINALITY}.",
                    column=feat,
                )
            )

        if missing_count > 0 or non_finite_count > 0:
            warnings_list.append(
                _issue(
                    "MISSING_VALUES_WILL_BE_IMPUTED",
                    "warning",
                    f"Feature '{feat}' contains missing or non-finite values that will be safely imputed inside the training pipeline.",
                    column=feat,
                )
            )

        if effective_unique_count <= 1:
            warnings_list.append(
                _issue(
                    "CONSTANT_FEATURE",
                    "warning",
                    f"Feature '{feat}' has at most 1 unique usable value and carries no predictive variance.",
                    column=feat,
                )
            )

        if col_info["is_identifier_like"]:
            warnings_list.append(
                _issue(
                    "IDENTIFIER_COLUMN_SELECTED",
                    "warning",
                    f"Feature '{feat}' appears to be an identifier column; exclude it to avoid memorization and overfitting.",
                    column=feat,
                )
            )

        # Direct target leakage guards
        if y_bin is not None:
            leakage_detected = False
            if kind == "numeric":
                if (
                    finite_count >= 20
                    and float(np.std(x_num[valid_mask])) > 0.0
                    and float(np.std(y_bin[valid_mask])) > 0.0
                ):
                    corr = abs(float(np.corrcoef(x_num[valid_mask], y_bin[valid_mask])[0, 1]))
                    if math.isfinite(corr) and corr >= 0.995:
                        leakage_detected = True
                        errors.append(
                            _issue(
                                "TARGET_LEAKAGE_DETECTED",
                                "error",
                                f"Feature '{feat}' shows near-perfect correlation (|r|={corr:.4f}) with target '{target_column}', indicating direct target leakage.",
                                column=feat,
                            )
                        )

            if not leakage_detected:
                if kind == "numeric":
                    eff_count = finite_count
                    eff_unique = effective_unique_count
                    x_series = pd.Series(x_num[valid_mask])
                    y_series = pd.Series(y_bin[valid_mask])
                else:
                    non_null_mask = eval_df[feat].notna().to_numpy()
                    eff_count = non_null_count
                    eff_unique = unique_count
                    x_series = eval_df.loc[non_null_mask, feat].map(canonical_label)
                    y_series = pd.Series(y_bin[non_null_mask])

                if eff_unique >= 2 and (eff_count / eff_unique) >= 3.0:
                    grouped_nunique = y_series.groupby(x_series.to_numpy(), sort=False).nunique()
                    if len(grouped_nunique) > 0 and int(grouped_nunique.max()) == 1:
                        errors.append(
                            _issue(
                                "TARGET_LEAKAGE_DETECTED",
                                "error",
                                f"Feature '{feat}' deterministically maps every value to a single class of target '{target_column}', indicating direct target leakage.",
                                column=feat,
                            )
                        )

        if kind == "numeric":
            numeric_features.append(feat)
            stats = col_info["numeric_stats"] or {}
            feature_schema.append(
                {
                    "name": feat,
                    "kind": "numeric",
                    "min": stats.get("min"),
                    "max": stats.get("max"),
                    "median": stats.get("median"),
                    "categories": None,
                }
            )
        elif kind == "categorical":
            categorical_features.append(feat)
            categories = sorted(eval_df[feat].dropna().map(canonical_label).unique().tolist())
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

    selected_set = set(unique_features)
    excluded_columns: list[dict[str, str]] = []
    for col in df.columns:
        col_str = str(col)
        if col_str == target_column or col_str in selected_set:
            continue
        col_info = _inspect_column(eval_df, col_str)
        if col_info["all_null"]:
            reason = "all_null"
        elif col_info["is_identifier_like"]:
            reason = "identifier_like"
        elif col_info["kind"] in ("datetime", "other"):
            reason = f"unsupported_type_{col_info['kind']}"
        elif col_info["exceeds_categorical_cardinality"]:
            reason = "excessive_cardinality"
        elif col_info["is_constant"]:
            reason = "constant_feature"
        else:
            reason = "not_selected"
        excluded_columns.append({"name": col_str, "reason": reason})

    return _sanitize_for_json(
        {
            "valid": len(errors) == 0,
            "target_column": target_column,
            "positive_label": resolved_pos,
            "negative_label": resolved_neg,
            "errors": errors,
            "warnings": warnings_list,
            "target_distribution": target_distribution,
            "feature_schema": feature_schema,
            "excluded_columns": excluded_columns,
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
        }
    )


def ingest_and_register_csv(
    db_path: Path,
    storage_root: Path,
    *,
    filename: str | None,
    content_type: str | None,
    raw_bytes: bytes,
    dataset_name: str | None = None,
) -> dict[str, Any]:
    """Validate, inspect, atomically store, and register an uploaded CSV dataset."""
    clean_filename = validate_upload_filename(filename)
    validate_upload_content_type(content_type)

    if len(raw_bytes) == 0:
        raise DatasetUploadError("Uploaded CSV file is empty.", status_code=400)
    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        raise DatasetUploadError(
            f"Uploaded file exceeds the maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB.",
            status_code=413,
        )

    df = parse_csv_bytes(raw_bytes)
    inspection = inspect_dataframe(df)
    columns_json = json.dumps(inspection["columns"], allow_nan=False)
    inspection_json = json.dumps(inspection, allow_nan=False)

    dataset_id = validate_safe_id(f"ds_{uuid.uuid4().hex[:12]}", kind="dataset_id")
    raw_name = (
        dataset_name.strip()
        if dataset_name is not None and dataset_name.strip()
        else Path(clean_filename).stem
    )
    normalized_name = normalize_resource_name(raw_name, fallback="custom_dataset")

    rel_path = f"datasets/{dataset_id}/raw.csv"
    target_path = resolve_managed_path(storage_root, rel_path)
    sha256 = atomic_write_bytes(target_path, raw_bytes)

    dataset_dir = target_path.parent
    try:
        record = register_dataset(
            db_path,
            dataset_id=dataset_id,
            name=normalized_name,
            original_filename=clean_filename,
            file_path=rel_path,
            file_size_bytes=len(raw_bytes),
            sha256=sha256,
            row_count=int(inspection["record_count"]),
            column_count=int(inspection["column_count"]),
            duplicate_count=int(inspection["duplicate_rows"]),
            columns_json=columns_json,
            inspection_json=inspection_json,
        )
    except Exception:
        shutil.rmtree(dataset_dir, ignore_errors=True)
        raise

    return record


def load_registered_dataset_dataframe(
    db_path: Path,
    storage_root: Path,
    dataset_id: str,
    *,
    project_root: Path,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Load a registered dataset's metadata and CSV DataFrame via managed path verification."""
    try:
        validate_safe_id(dataset_id, kind="dataset_id")
    except ValueError as exc:
        raise DatasetUploadError(f"Invalid dataset identifier '{dataset_id}'.", status_code=400) from exc

    record = get_dataset(db_path, dataset_id)
    if record is None:
        raise DatasetNotFoundError(f"Dataset '{dataset_id}' was not found.")

    base_root = project_root if int(record.get("is_baseline", 0)) == 1 else storage_root
    try:
        csv_path = resolve_managed_path(base_root, str(record["file_path"]))
    except (ValueError, PermissionError) as exc:
        safe_msg = sanitize_error_message(exc, storage_root=storage_root, project_root=project_root)
        raise DatasetUploadError(
            f"Managed path verification failed for dataset '{dataset_id}': {safe_msg}",
            status_code=400,
        ) from exc

    if not csv_path.is_file():
        raise DatasetNotFoundError(f"Dataset '{dataset_id}' artifact is unavailable.")

    try:
        file_bytes = csv_path.read_bytes()
        expected_sha = record.get("sha256")
        if expected_sha:
            actual_sha = hashlib.sha256(file_bytes).hexdigest()
            if actual_sha != expected_sha:
                raise DatasetUploadError(
                    f"Dataset '{dataset_id}' failed integrity verification.",
                    status_code=500,
                )
        df = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig")
    except DatasetUploadError:
        raise
    except Exception as exc:
        safe_msg = sanitize_error_message(exc, storage_root=storage_root, project_root=project_root)
        raise DatasetUploadError(
            f"Failed to read registered dataset '{dataset_id}': {safe_msg}",
            status_code=500,
        ) from exc

    return record, df


def to_dataset_summary_payload(record: dict[str, Any]) -> dict[str, Any]:
    """Format a SQLite dataset row into a DatasetSummary JSON-safe dict without OS paths."""
    is_baseline = bool(record["is_baseline"])
    return _sanitize_for_json(
        {
            "dataset_id": record["dataset_id"],
            "name": record["name"],
            "original_filename": record["original_filename"],
            "version": int(record["version"]),
            "is_baseline": is_baseline,
            "storage_scope": "baseline" if is_baseline else "custom",
            "file_size_bytes": int(record["file_size_bytes"]),
            "sha256": record["sha256"],
            "row_count": int(record["row_count"]),
            "column_count": int(record["column_count"]),
            "duplicate_count": int(record["duplicate_count"]),
            "created_at": record["created_at"],
        }
    )


def to_dataset_detail_payload(record: dict[str, Any]) -> dict[str, Any]:
    """Format a SQLite dataset row into a DatasetDetailResponse JSON-safe dict."""
    summary = to_dataset_summary_payload(record)
    inspection = _sanitize_for_json(json.loads(record["inspection_json"]))
    return {
        **summary,
        "inspection": inspection,
    }
