"""Persistent SQLite storage, canonical association checks, and queries for prediction history."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from pathlib import Path
from typing import Any

from backend.database import get_connection, resolve_managed_path, utc_now_iso
from backend.schemas import (
    ExplainResponse,
    FailureModesResponse,
    PredictResponse,
)


class HistoryNotFoundError(KeyError):
    """Raised when a requested prediction history record does not exist."""


class HistoryAssociationError(ValueError):
    """Raised when an analysis attachment does not match the target prediction record."""


def _canonicalize_scalar(value: Any) -> Any:
    """Normalize numeric/string inputs deterministically across baseline & custom endpoints."""
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, (int, float)):
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError("Cannot fingerprint non-finite numeric input.")
        return numeric
    if value is None:
        return None
    return str(value).strip()


def canonicalize_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """Return a key-sorted canonical representation of observation feature values."""
    if not isinstance(inputs, dict):
        raise ValueError("Prediction inputs must be a mapping.")
    return {str(key): _canonicalize_scalar(inputs[key]) for key in sorted(inputs.keys(), key=str)}


def compute_inputs_fingerprint(
    *,
    model_id: str,
    model_version: str,
    inputs: dict[str, Any],
) -> str:
    """Compute a tamper-evident SHA-256 fingerprint binding inputs to model identity and version."""
    canonical = {
        "model_id": str(model_id),
        "model_version": str(model_version),
        "inputs": canonicalize_inputs(inputs),
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _escape_like(term: str) -> str:
    """Escape SQLite LIKE wildcards using backslash as the escape character."""
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _parse_json(raw: Any, default: Any) -> Any:
    if raw is None:
        return default
    if isinstance(raw, str):
        text = raw.strip()
        return json.loads(text) if text else default
    return raw


def create_prediction_record(
    db_path: Path,
    *,
    response: PredictResponse,
    model_record: dict[str, Any] | None,
    dataset_record: dict[str, Any] | None,
    shap_supported: bool,
    failure_modes_supported: bool,
) -> str:
    """Persist one completed prediction snapshot to SQLite and return its unique prediction_id."""
    prediction_id = f"pred_{uuid.uuid4().hex[:16]}"
    now_iso = utc_now_iso()

    is_baseline = bool(response.is_baseline)
    dataset_id = str(
        response.dataset_id
        or (dataset_record.get("dataset_id") if dataset_record else "ai4i_2020_v1")
    )
    dataset_name = str(
        response.dataset_name
        or (dataset_record.get("name") if dataset_record else "ai4i2020")
    )
    dataset_version = int(
        response.dataset_version
        if response.dataset_version is not None
        else (dataset_record.get("version") if dataset_record else 1)
    )
    model_id = str(
        response.model_id
        or (model_record.get("model_id") if model_record else "ai4i_rf_v1")
    )
    model_name = str(
        response.model_name
        or (model_record.get("name") if model_record else "ai4i_rf_baseline")
    )
    model_version = str(
        response.model_version
        or (model_record.get("version") if model_record else "v1.0-baseline")
    )
    algorithm = str(
        (model_record.get("algorithm") if model_record else None)
        or "RandomForestClassifier"
    )
    prediction_type = "baseline_ai4i" if is_baseline else "custom_binary"

    target_column = str(
        response.target_column
        or (model_record.get("target_column") if model_record else "Machine failure")
    )
    positive_label = str(
        response.positive_label
        or (model_record.get("positive_label") if model_record else "Failure")
    )
    negative_label = str(
        response.negative_label
        or (model_record.get("negative_label") if model_record else "Normal")
    )
    predicted_label = str(response.predicted_label or response.predicted_class)

    canonical_inputs = canonicalize_inputs(response.inputs or {})
    inputs_fingerprint = compute_inputs_fingerprint(
        model_id=model_id,
        model_version=model_version,
        inputs=canonical_inputs,
    )
    inputs_json = json.dumps(canonical_inputs, sort_keys=True, allow_nan=False)
    warnings_json = json.dumps(
        [w.model_dump() for w in response.warnings],
        allow_nan=False,
    )

    conn = get_connection(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        conn.execute(
            """
            INSERT INTO prediction_history (
                prediction_id, created_at, updated_at,
                dataset_id, dataset_name, dataset_version,
                model_id, model_name, model_version,
                algorithm, is_baseline, prediction_type,
                target_column, positive_label, negative_label,
                predicted_class, predicted_label,
                normal_probability, failure_probability, classification_threshold,
                input_status, out_of_distribution,
                inputs_json, inputs_fingerprint, warnings_json,
                shap_supported, shap_json, shap_generated_at,
                failure_modes_supported, failure_modes_json, failure_modes_generated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                prediction_id,
                now_iso,
                now_iso,
                dataset_id,
                dataset_name,
                dataset_version,
                model_id,
                model_name,
                model_version,
                algorithm,
                1 if is_baseline else 0,
                prediction_type,
                target_column,
                positive_label,
                negative_label,
                str(response.predicted_class),
                predicted_label,
                float(response.normal_probability),
                float(response.failure_probability),
                float(response.threshold_used),
                str(response.input_status),
                1 if response.out_of_distribution else 0,
                inputs_json,
                inputs_fingerprint,
                warnings_json,
                1 if shap_supported else 0,
                None,
                None,
                1 if failure_modes_supported else 0,
                None,
                None,
            ),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    return prediction_id


def get_history_record_raw(db_path: Path, prediction_id: str) -> dict[str, Any] | None:
    """Fetch a single raw prediction_history row without deserializing bulky analysis JSON."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM prediction_history WHERE prediction_id = ?",
            (prediction_id,),
        ).fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def verify_history_association(
    record: dict[str, Any],
    *,
    active_model_id: str,
    active_model_version: str,
    candidate_inputs: dict[str, Any],
    expected_threshold: float | None = None,
    require_baseline: bool = False,
) -> None:
    """Enforce model_id, model_version, canonical inputs_fingerprint, and threshold match."""
    pred_id = str(record["prediction_id"])
    if require_baseline and not bool(record.get("is_baseline")):
        raise HistoryAssociationError(
            f"Prediction '{pred_id}' is from a custom dataset; multi-label failure modes are restricted to AI4I baseline predictions."
        )

    if str(record["model_id"]) != str(active_model_id):
        raise HistoryAssociationError(
            f"Prediction '{pred_id}' belongs to model '{record['model_name']}' ({record['model_id']}), "
            f"not the currently active model '{active_model_id}'."
        )

    if str(record["model_version"]) != str(active_model_version):
        raise HistoryAssociationError(
            f"Prediction '{pred_id}' used model version '{record['model_version']}', "
            f"which does not match active version '{active_model_version}'."
        )

    candidate_fp = compute_inputs_fingerprint(
        model_id=str(active_model_id),
        model_version=str(active_model_version),
        inputs=candidate_inputs,
    )
    if candidate_fp != str(record["inputs_fingerprint"]):
        raise HistoryAssociationError(
            f"Submitted inputs do not match the recorded inputs for prediction '{pred_id}'."
        )

    if expected_threshold is not None:
        recorded_threshold = float(record["classification_threshold"])
        if abs(float(expected_threshold) - recorded_threshold) > 1e-9:
            raise HistoryAssociationError(
                f"Submitted threshold ({float(expected_threshold):g}) does not match "
                f"prediction '{pred_id}' ({recorded_threshold:g})."
            )


def attach_shap_to_record(
    db_path: Path,
    *,
    prediction_id: str,
    explain_response: ExplainResponse,
) -> ExplainResponse:
    """Attach server-computed SHAP results to an existing history row in place."""
    now_iso = utc_now_iso()
    persisted_payload = explain_response.model_copy(
        update={
            "prediction_id": prediction_id,
            "history_attached": True,
            "history_error": None,
        }
    )
    shap_json = json.dumps(persisted_payload.model_dump(), allow_nan=False)

    conn = get_connection(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        cursor = conn.execute(
            """
            UPDATE prediction_history
            SET shap_json = ?,
                shap_generated_at = ?,
                updated_at = ?
            WHERE prediction_id = ?
            """,
            (shap_json, now_iso, now_iso, prediction_id),
        )
        if cursor.rowcount == 0:
            raise HistoryNotFoundError(f"Prediction record '{prediction_id}' was not found.")
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    return persisted_payload


def attach_failure_modes_to_record(
    db_path: Path,
    *,
    prediction_id: str,
    failure_modes_response: FailureModesResponse,
) -> FailureModesResponse:
    """Attach server-computed AI4I failure-mode analysis to an existing history row in place."""
    now_iso = utc_now_iso()
    persisted_payload = failure_modes_response.model_copy(
        update={
            "prediction_id": prediction_id,
            "history_attached": True,
            "history_error": None,
        }
    )
    fm_json = json.dumps(persisted_payload.model_dump(), allow_nan=False)

    conn = get_connection(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        cursor = conn.execute(
            """
            UPDATE prediction_history
            SET failure_modes_json = ?,
                failure_modes_generated_at = ?,
                updated_at = ?
            WHERE prediction_id = ?
            """,
            (fm_json, now_iso, now_iso, prediction_id),
        )
        if cursor.rowcount == 0:
            raise HistoryNotFoundError(f"Prediction record '{prediction_id}' was not found.")
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    return persisted_payload


def list_history_records(
    db_path: Path,
    *,
    limit: int = 20,
    offset: int = 0,
    q: str | None = None,
    predicted_class: str | None = None,
    prediction_type: str | None = None,
    input_status: str | None = None,
    model_id: str | None = None,
    dataset_id: str | None = None,
    has_shap: bool | None = None,
    has_failure_modes: bool | None = None,
) -> dict[str, Any]:
    """Return a filtered, paginated chronological page without reading bulky analysis JSON."""
    clauses: list[str] = []
    params: list[Any] = []

    if q is not None and q.strip():
        escaped = _escape_like(q.strip().lower())
        pattern = f"%{escaped}%"
        clauses.append(
            "("
            "LOWER(prediction_id) LIKE ? ESCAPE '\\' OR "
            "LOWER(dataset_name) LIKE ? ESCAPE '\\' OR "
            "LOWER(model_name) LIKE ? ESCAPE '\\' OR "
            "LOWER(model_version) LIKE ? ESCAPE '\\' OR "
            "LOWER(predicted_label) LIKE ? ESCAPE '\\' OR "
            "LOWER(inputs_json) LIKE ? ESCAPE '\\'"
            ")"
        )
        params.extend([pattern] * 6)

    if predicted_class is not None:
        clauses.append("predicted_class = ?")
        params.append(predicted_class)
    if prediction_type is not None:
        clauses.append("prediction_type = ?")
        params.append(prediction_type)
    if input_status is not None:
        clauses.append("input_status = ?")
        params.append(input_status)
    if model_id is not None:
        clauses.append("model_id = ?")
        params.append(model_id)
    if dataset_id is not None:
        clauses.append("dataset_id = ?")
        params.append(dataset_id)
    if has_shap is True:
        clauses.append("shap_json IS NOT NULL")
    elif has_shap is False:
        clauses.append("shap_json IS NULL")
    if has_failure_modes is True:
        clauses.append("failure_modes_json IS NOT NULL")
    elif has_failure_modes is False:
        clauses.append("failure_modes_json IS NULL")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    conn = get_connection(db_path)
    try:
        count_row = conn.execute(
            f"SELECT COUNT(*) AS total FROM prediction_history {where_sql}",
            tuple(params),
        ).fetchone()
        total = int(count_row["total"]) if count_row is not None else 0

        rows = conn.execute(
            f"""
            SELECT
                prediction_id,
                created_at,
                updated_at,
                dataset_id,
                dataset_name,
                dataset_version,
                model_id,
                model_name,
                model_version,
                algorithm,
                is_baseline,
                prediction_type,
                target_column,
                positive_label,
                negative_label,
                predicted_class,
                predicted_label,
                normal_probability,
                failure_probability,
                classification_threshold,
                input_status,
                out_of_distribution,
                warnings_json,
                shap_supported,
                (shap_json IS NOT NULL) AS has_shap,
                shap_generated_at,
                failure_modes_supported,
                (failure_modes_json IS NOT NULL) AS has_failure_modes,
                failure_modes_generated_at
            FROM prediction_history
            {where_sql}
            ORDER BY created_at DESC, prediction_id DESC
            LIMIT ? OFFSET ?
            """,
            tuple([*params, int(limit), int(offset)]),
        ).fetchall()
    finally:
        conn.close()

    items: list[dict[str, Any]] = []
    for row in rows:
        warnings = _parse_json(row["warnings_json"], [])
        items.append(
            {
                "prediction_id": row["prediction_id"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "dataset_id": row["dataset_id"],
                "dataset_name": row["dataset_name"],
                "dataset_version": int(row["dataset_version"]),
                "model_id": row["model_id"],
                "model_name": row["model_name"],
                "model_version": row["model_version"],
                "algorithm": row["algorithm"],
                "is_baseline": bool(row["is_baseline"]),
                "prediction_type": row["prediction_type"],
                "target_column": row["target_column"],
                "positive_label": row["positive_label"],
                "negative_label": row["negative_label"],
                "predicted_class": row["predicted_class"],
                "predicted_label": row["predicted_label"],
                "normal_probability": float(row["normal_probability"]),
                "failure_probability": float(row["failure_probability"]),
                "classification_threshold": float(row["classification_threshold"]),
                "input_status": row["input_status"],
                "out_of_distribution": bool(row["out_of_distribution"]),
                "warning_count": len(warnings) if isinstance(warnings, list) else 0,
                "shap_supported": bool(row["shap_supported"]),
                "has_shap": bool(row["has_shap"]),
                "shap_generated_at": row["shap_generated_at"],
                "failure_modes_supported": bool(row["failure_modes_supported"]),
                "has_failure_modes": bool(row["has_failure_modes"]),
                "failure_modes_generated_at": row["failure_modes_generated_at"],
            }
        )

    return {
        "items": items,
        "total": total,
        "limit": int(limit),
        "offset": int(offset),
        "has_more": (int(offset) + len(items)) < total,
    }


def get_history_filter_options(db_path: Path) -> dict[str, Any]:
    """Return distinct models and datasets present in saved prediction history."""
    conn = get_connection(db_path)
    try:
        model_rows = conn.execute(
            """
            SELECT DISTINCT model_id, model_name, model_version, is_baseline
            FROM prediction_history
            ORDER BY is_baseline DESC, model_name ASC, model_version ASC
            """
        ).fetchall()
        dataset_rows = conn.execute(
            """
            SELECT DISTINCT dataset_id, dataset_name, dataset_version, is_baseline
            FROM prediction_history
            ORDER BY is_baseline DESC, dataset_name ASC, dataset_version ASC
            """
        ).fetchall()
    finally:
        conn.close()

    return {
        "models": [
            {
                "model_id": r["model_id"],
                "model_name": r["model_name"],
                "model_version": r["model_version"],
                "is_baseline": bool(r["is_baseline"]),
            }
            for r in model_rows
        ],
        "datasets": [
            {
                "dataset_id": r["dataset_id"],
                "dataset_name": r["dataset_name"],
                "dataset_version": int(r["dataset_version"]),
                "is_baseline": bool(r["is_baseline"]),
            }
            for r in dataset_rows
        ],
    }


def get_history_detail(
    db_path: Path,
    storage_root: Path,
    *,
    prediction_id: str,
    active_model_id: str | None,
    baseline_model_loaded: bool,
) -> dict[str, Any] | None:
    """Return the immutable saved prediction snapshot without loading ML pipelines."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM prediction_history WHERE prediction_id = ?",
            (prediction_id,),
        ).fetchone()
        if row is None:
            return None

        record = dict(row)
        model_is_active = bool(
            active_model_id is not None and str(record["model_id"]) == str(active_model_id)
        )

        if bool(record["is_baseline"]):
            model_artifact_available = bool(baseline_model_loaded)
        else:
            model_row = conn.execute(
                "SELECT status, artifact_path FROM models WHERE model_id = ?",
                (record["model_id"],),
            ).fetchone()
            model_artifact_available = False
            if (
                model_row is not None
                and model_row["status"] == "completed"
                and model_row["artifact_path"]
            ):
                try:
                    resolved = resolve_managed_path(storage_root, str(model_row["artifact_path"]))
                    model_artifact_available = resolved.is_file()
                except (ValueError, OSError):
                    model_artifact_available = False
    finally:
        conn.close()

    inputs = _parse_json(record.get("inputs_json"), {})
    warnings = _parse_json(record.get("warnings_json"), [])
    shap_explanation = _parse_json(record.get("shap_json"), None)
    failure_modes = _parse_json(record.get("failure_modes_json"), None)

    return {
        "prediction_id": record["prediction_id"],
        "created_at": record["created_at"],
        "updated_at": record["updated_at"],
        "dataset_id": record["dataset_id"],
        "dataset_name": record["dataset_name"],
        "dataset_version": int(record["dataset_version"]),
        "model_id": record["model_id"],
        "model_name": record["model_name"],
        "model_version": record["model_version"],
        "algorithm": record["algorithm"],
        "is_baseline": bool(record["is_baseline"]),
        "prediction_type": record["prediction_type"],
        "target_column": record["target_column"],
        "positive_label": record["positive_label"],
        "negative_label": record["negative_label"],
        "predicted_class": record["predicted_class"],
        "predicted_label": record["predicted_label"],
        "normal_probability": float(record["normal_probability"]),
        "failure_probability": float(record["failure_probability"]),
        "classification_threshold": float(record["classification_threshold"]),
        "input_status": record["input_status"],
        "out_of_distribution": bool(record["out_of_distribution"]),
        "inputs": inputs if isinstance(inputs, dict) else {},
        "warnings": warnings if isinstance(warnings, list) else [],
        "shap_supported": bool(record["shap_supported"]),
        "has_shap": shap_explanation is not None,
        "shap_explanation": shap_explanation,
        "shap_generated_at": record.get("shap_generated_at"),
        "failure_modes_supported": bool(record["failure_modes_supported"]),
        "has_failure_modes": failure_modes is not None,
        "failure_modes": failure_modes,
        "failure_modes_generated_at": record.get("failure_modes_generated_at"),
        "model_is_currently_active": model_is_active,
        "model_artifact_available": model_artifact_available,
    }


def delete_history_record(db_path: Path, prediction_id: str) -> bool:
    """Atomically delete one prediction snapshot and its embedded analyses from SQLite."""
    conn = get_connection(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        cursor = conn.execute(
            "DELETE FROM prediction_history WHERE prediction_id = ?",
            (prediction_id,),
        )
        conn.commit()
        return cursor.rowcount > 0
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
