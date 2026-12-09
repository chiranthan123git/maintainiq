"""Dynamic inference, OOD inspection, and Overview payload builders for active models."""

from __future__ import annotations

import json
import math
from typing import Any, Literal

import numpy as np
import pandas as pd

from backend.dataset_service import canonical_label
from backend.registry import BASELINE_DATASET_ID, BASELINE_MODEL_ID
from backend.schemas import (
    FeatureContribution,
    InputWarning,
    PredictResponse,
)

BASELINE_AI4I_FEATURE_MAP: list[tuple[str, str]] = [
    ("Air temperature [K]", "air_temp"),
    ("Process temperature [K]", "process_temp"),
    ("Rotational speed [rpm]", "rotational_speed"),
    ("Torque [Nm]", "torque"),
    ("Tool wear [min]", "tool_wear"),
    ("Type", "product_type"),
]

BASELINE_INPUT_KEY_TO_COLUMN: dict[str, str] = {
    "air_temp": "Air temperature [K]",
    "process_temp": "Process temperature [K]",
    "rotational_speed": "Rotational speed [rpm]",
    "torque": "Torque [Nm]",
    "tool_wear": "Tool wear [min]",
    "product_type": "Type",
}

FAILURE_MODES_UNSUPPORTED_REASON = (
    "Multi-label failure-mode prediction (HDF, PWF, OSF, TWF, RNF) is restricted "
    "strictly to the preserved AI4I 2020 baseline dataset and is disabled for custom datasets."
)


def _parse_json_field(raw: Any, default: Any) -> Any:
    if raw is None:
        return default
    if isinstance(raw, str):
        text = raw.strip()
        return json.loads(text) if text else default
    return raw


def _resolve_positive_negative_indices(
    pipeline: Any,
    *,
    positive_int: int = 1,
    negative_int: int = 0,
) -> tuple[int, int]:
    classes = None
    if hasattr(pipeline, "named_steps") and "classifier" in pipeline.named_steps:
        classes = getattr(pipeline.named_steps["classifier"], "classes_", None)
    if classes is None:
        classes = getattr(pipeline, "classes_", None)
    if classes is None:
        return 0, 1

    class_list = [int(c) for c in classes]
    if negative_int not in class_list or positive_int not in class_list:
        raise RuntimeError(f"Unexpected binary classifier classes: {class_list}")
    return class_list.index(negative_int), class_list.index(positive_int)


def normalize_baseline_inputs_dict(raw_inputs: dict[str, Any]) -> dict[str, Any]:
    """Translate dynamic AI4I column names into PredictRequest keys when baseline is active."""
    if not isinstance(raw_inputs, dict):
        raise ValueError("'inputs' must be a JSON object mapping feature names to values.")

    normalized: dict[str, Any] = {}
    for col_name, req_key in BASELINE_AI4I_FEATURE_MAP:
        if col_name in raw_inputs:
            normalized[req_key] = raw_inputs[col_name]
        elif req_key in raw_inputs:
            normalized[req_key] = raw_inputs[req_key]
    return normalized


def _validate_finite_signed_float(value: Any, feature_name: str) -> float:
    """Validate finite signed floats for custom models (reject bool, blank, null, NaN, Inf)."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"Feature '{feature_name}' must be a valid finite number.")

    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"Feature '{feature_name}' is required and cannot be blank.")
        try:
            numeric = float(stripped)
        except ValueError as exc:
            raise ValueError(f"Feature '{feature_name}' must be a valid finite number.") from exc
    elif isinstance(value, (int, float)):
        numeric = float(value)
    else:
        raise ValueError(f"Feature '{feature_name}' must be a valid finite number.")

    if not math.isfinite(numeric):
        raise ValueError(
            f"Feature '{feature_name}' must be finite (NaN and Infinity are not allowed)."
        )
    return numeric


def validate_dynamic_inputs(
    raw_inputs: dict[str, Any],
    feature_schema: list[dict[str, Any]],
) -> tuple[dict[str, Any], pd.DataFrame, bool, Literal["nominal", "out_of_distribution"], list[InputWarning]]:
    """Validate and inspect dynamic prediction inputs against registered feature_schema."""
    if not isinstance(raw_inputs, dict):
        raise ValueError("'inputs' must be a JSON object mapping feature names to values.")

    expected_names = [str(item["name"]) for item in feature_schema]
    expected_set = set(expected_names)
    unexpected = sorted(key for key in raw_inputs.keys() if key not in expected_set)
    if unexpected:
        raise ValueError(f"Unexpected input feature(s) for active model: {unexpected}.")

    missing = [name for name in expected_names if name not in raw_inputs]
    if missing:
        raise ValueError(f"Missing required input feature(s): {missing}.")

    validated_inputs: dict[str, Any] = {}
    row_dict: dict[str, Any] = {}
    warnings: list[InputWarning] = []

    for schema_entry in feature_schema:
        feat_name = str(schema_entry["name"])
        kind = str(schema_entry.get("kind", "numeric"))
        raw_val = raw_inputs[feat_name]

        if kind == "numeric":
            num_val = _validate_finite_signed_float(raw_val, feat_name)
            validated_inputs[feat_name] = num_val
            row_dict[feat_name] = float(num_val)

            min_val = schema_entry.get("min")
            max_val = schema_entry.get("max")
            if (
                min_val is not None
                and max_val is not None
                and (num_val < float(min_val) or num_val > float(max_val))
            ):
                warnings.append(
                    InputWarning(
                        field=feat_name,
                        code="OUT_OF_OBSERVED_RANGE",
                        message=(
                            f"{feat_name} ({num_val:g}) is outside the observed training range "
                            f"[{float(min_val):g}, {float(max_val):g}]."
                        ),
                        observed_range=f"{float(min_val):g}–{float(max_val):g}",
                    )
                )
        else:
            if raw_val is None:
                raise ValueError(f"Categorical feature '{feat_name}' is required and cannot be null.")
            cat_val = canonical_label(raw_val)
            if not cat_val or cat_val == "__MISSING__":
                raise ValueError(f"Categorical feature '{feat_name}' cannot be empty.")

            validated_inputs[feat_name] = cat_val
            row_dict[feat_name] = cat_val

            allowed_categories = schema_entry.get("categories") or []
            if allowed_categories and cat_val not in allowed_categories:
                warnings.append(
                    InputWarning(
                        field=feat_name,
                        code="UNSEEN_CATEGORY_INPUT",
                        message=(
                            f"{feat_name} ('{cat_val}') was not observed during training "
                            f"(observed: {', '.join(allowed_categories[:8])}"
                            f"{'...' if len(allowed_categories) > 8 else ''}). "
                            "OneHotEncoder will safely encode it as unknown."
                        ),
                        observed_range=", ".join(allowed_categories),
                    )
                )

    row_df = pd.DataFrame([row_dict], columns=expected_names)
    for schema_entry in feature_schema:
        feat_name = str(schema_entry["name"])
        if str(schema_entry.get("kind")) == "numeric":
            row_df[feat_name] = pd.to_numeric(row_df[feat_name], errors="coerce").astype("float64")
        else:
            row_df[feat_name] = row_df[feat_name].astype(object)

    out_of_distribution = len(warnings) > 0
    input_status: Literal["nominal", "out_of_distribution"] = (
        "out_of_distribution" if out_of_distribution else "nominal"
    )
    return validated_inputs, row_df, out_of_distribution, input_status, warnings


def predict_custom_observation(
    pipeline: Any,
    *,
    model_record: dict[str, Any],
    dataset_record: dict[str, Any],
    raw_inputs: dict[str, Any],
    threshold: float = 0.5,
) -> PredictResponse:
    """Validate inputs against registered custom model schema and run single-pass inference."""
    feature_schema = _parse_json_field(model_record.get("feature_schema_json"), [])
    validated_inputs, row_df, out_of_distribution, input_status, warnings = validate_dynamic_inputs(
        raw_inputs, feature_schema
    )

    probabilities = pipeline.predict_proba(row_df)[0]
    neg_idx, pos_idx = _resolve_positive_negative_indices(pipeline)

    prob_neg_raw = float(probabilities[neg_idx])
    prob_pos_raw = float(probabilities[pos_idx])
    if not (math.isfinite(prob_neg_raw) and math.isfinite(prob_pos_raw)):
        raise RuntimeError("Model returned non-finite probability values.")

    pos_label = str(model_record["positive_label"])
    neg_label = str(model_record["negative_label"])
    is_positive = prob_pos_raw >= threshold
    predicted_label = pos_label if is_positive else neg_label

    return PredictResponse(
        product_type=None,
        predicted_class="Failure" if is_positive else "Normal",
        predicted_label=predicted_label,
        normal_probability=round(prob_neg_raw * 100.0, 2),
        failure_probability=round(prob_pos_raw * 100.0, 2),
        threshold_used=threshold,
        out_of_distribution=out_of_distribution,
        input_status=input_status,
        warnings=warnings,
        model_id=str(model_record["model_id"]),
        model_name=str(model_record["name"]),
        model_version=str(model_record["version"]),
        dataset_id=str(dataset_record["dataset_id"]),
        dataset_name=str(dataset_record["name"]),
        dataset_version=int(dataset_record["version"]),
        is_baseline=False,
        target_column=str(model_record["target_column"]),
        positive_label=pos_label,
        negative_label=neg_label,
        inputs=validated_inputs,
    )


def enrich_baseline_predict_response(
    response: PredictResponse,
    request_inputs: dict[str, Any],
) -> PredictResponse:
    """Attach active baseline metadata additively without altering legacy response fields."""
    return response.model_copy(
        update={
            "predicted_label": response.predicted_class,
            "model_id": BASELINE_MODEL_ID,
            "model_name": "ai4i_rf_baseline",
            "model_version": "v1.0-baseline",
            "dataset_id": BASELINE_DATASET_ID,
            "dataset_name": "ai4i2020",
            "dataset_version": 1,
            "is_baseline": True,
            "target_column": "Machine failure",
            "positive_label": "Failure",
            "negative_label": "Normal",
            "inputs": dict(request_inputs),
        }
    )


def build_active_context_payload(
    *,
    dataset_record: dict[str, Any],
    model_record: dict[str, Any],
    updated_at: str | None = None,
    active_model_error: str | None = None,
    shap_loaded: bool = True,
    shap_runtime_error: str | None = None,
    failure_modes_loaded: bool = True,
) -> dict[str, Any]:
    """Build unified GET /active-model payload from registered SQLite records."""
    is_baseline = bool(model_record.get("is_baseline"))
    feature_columns = _parse_json_field(model_record.get("feature_columns_json"), [])
    feature_schema = _parse_json_field(model_record.get("feature_schema_json"), [])
    metrics = _parse_json_field(model_record.get("metrics_json"), None)
    confusion_matrix = _parse_json_field(model_record.get("confusion_matrix_json"), None)
    split_metadata = _parse_json_field(model_record.get("split_metadata_json"), None)
    warnings = _parse_json_field(model_record.get("warnings_json"), [])

    db_shap_supported = bool(model_record.get("shap_supported"))
    shap_supported = db_shap_supported and shap_loaded
    shap_reason = model_record.get("shap_unsupported_reason")
    if db_shap_supported and not shap_loaded:
        shap_reason = shap_runtime_error or "SHAP explainer failed to initialize for the active model."

    db_fm_supported = bool(model_record.get("failure_modes_supported"))
    failure_modes_supported = is_baseline and db_fm_supported and failure_modes_loaded
    fm_reason = None if failure_modes_supported else FAILURE_MODES_UNSUPPORTED_REASON
    if is_baseline and not failure_modes_loaded:
        fm_reason = "Failure-mode classifiers are currently unavailable on the backend."

    return {
        "model_id": str(model_record["model_id"]),
        "model_name": str(model_record["name"]),
        "model_version": str(model_record["version"]),
        "dataset_id": str(dataset_record["dataset_id"]),
        "dataset_name": str(dataset_record["name"]),
        "dataset_version": int(dataset_record["version"]),
        "is_baseline": is_baseline,
        "storage_scope": "baseline" if is_baseline else "custom",
        "algorithm": str(model_record["algorithm"]),
        "target_column": str(model_record["target_column"]),
        "positive_label": "Failure" if is_baseline else str(model_record["positive_label"]),
        "negative_label": "Normal" if is_baseline else str(model_record["negative_label"]),
        "row_count": int(dataset_record["row_count"]),
        "column_count": int(dataset_record["column_count"]),
        "shap_supported": shap_supported,
        "shap_unsupported_reason": shap_reason,
        "failure_modes_supported": failure_modes_supported,
        "failure_modes_unsupported_reason": fm_reason,
        "active_model_error": active_model_error,
        "feature_columns": list(feature_columns),
        "feature_schema": list(feature_schema),
        "metrics": metrics,
        "confusion_matrix": confusion_matrix,
        "split_metadata": split_metadata,
        "warnings": list(warnings),
        "updated_at": updated_at,
    }


def _compute_dataset_class_counts(
    *,
    dataset_record: dict[str, Any],
    model_record: dict[str, Any],
    split_metadata: dict[str, Any],
) -> tuple[int, int, int, int]:
    """Derive exact total/usable positive and negative counts for active dataset+target."""
    total_records = int(dataset_record["row_count"])
    if bool(model_record.get("is_baseline")):
        train_dist = split_metadata.get("train_class_distribution", {})
        test_dist = split_metadata.get("test_class_distribution", {})
        pos = int(train_dist.get("1", 0)) + int(test_dist.get("1", 0))
        neg = int(train_dist.get("0", 0)) + int(test_dist.get("0", 0))
        usable = pos + neg if (pos + neg) > 0 else total_records
        return total_records, usable, pos, neg

    pos_label = str(model_record["positive_label"])
    neg_label = str(model_record["negative_label"])
    train_dist = split_metadata.get("train_class_distribution", {})
    test_dist = split_metadata.get("test_class_distribution", {})
    pos_records = int(train_dist.get(pos_label, 0)) + int(test_dist.get(pos_label, 0))
    neg_records = int(train_dist.get(neg_label, 0)) + int(test_dist.get(neg_label, 0))
    usable_records = pos_records + neg_records
    if usable_records <= 0:
        usable_records = int(split_metadata.get("total_record_count", total_records))
    return total_records, usable_records, pos_records, neg_records


def build_overview_payload(
    *,
    dataset_record: dict[str, Any],
    model_record: dict[str, Any],
    shap_loaded: bool = True,
    shap_runtime_error: str | None = None,
    failure_modes_loaded: bool = True,
) -> dict[str, Any]:
    """Compute GET /overview payload strictly from the active dataset and model."""
    is_baseline = bool(model_record.get("is_baseline"))
    metrics = _parse_json_field(model_record.get("metrics_json"), {}) or {}
    confusion_matrix = _parse_json_field(model_record.get("confusion_matrix_json"), {}) or {}
    split_metadata = _parse_json_field(model_record.get("split_metadata_json"), {}) or {}
    warnings = _parse_json_field(model_record.get("warnings_json"), []) or []

    pos_display = "Failure" if is_baseline else str(model_record["positive_label"])
    neg_display = "Normal" if is_baseline else str(model_record["negative_label"])

    total_records, usable_records, positive_records, negative_records = _compute_dataset_class_counts(
        dataset_record=dataset_record,
        model_record=model_record,
        split_metadata=split_metadata,
    )

    denom = max(usable_records, 1)
    pos_pct = round((positive_records / denom) * 100.0, 2)
    neg_pct = round((negative_records / denom) * 100.0, 2)

    distribution = [
        {
            "name": neg_display,
            "value": negative_records,
            "percentage": neg_pct,
            "color": "#10b981",
        },
        {
            "name": pos_display,
            "value": positive_records,
            "percentage": pos_pct,
            "color": "#f59e0b",
        },
    ]

    shap_supported = bool(model_record.get("shap_supported")) and shap_loaded
    shap_reason = model_record.get("shap_unsupported_reason")
    if bool(model_record.get("shap_supported")) and not shap_loaded:
        shap_reason = shap_runtime_error

    return {
        "model_id": str(model_record["model_id"]),
        "model_name": str(model_record["name"]),
        "model_version": str(model_record["version"]),
        "dataset_id": str(dataset_record["dataset_id"]),
        "dataset_name": str(dataset_record["name"]),
        "dataset_version": int(dataset_record["version"]),
        "is_baseline": is_baseline,
        "storage_scope": "baseline" if is_baseline else "custom",
        "algorithm": str(model_record["algorithm"]),
        "target_column": str(model_record["target_column"]),
        "positive_label": pos_display,
        "negative_label": neg_display,
        "total_records": total_records,
        "usable_records": usable_records,
        "positive_records": positive_records,
        "negative_records": negative_records,
        "positive_percentage": pos_pct,
        "negative_percentage": neg_pct,
        "distribution": distribution,
        "shap_supported": shap_supported,
        "shap_unsupported_reason": shap_reason,
        "failure_modes_supported": is_baseline and bool(model_record.get("failure_modes_supported")) and failure_modes_loaded,
        "metrics": metrics,
        "confusion_matrix": confusion_matrix,
        "split_metadata": split_metadata,
        "warnings": list(warnings),
    }


def extract_custom_feature_contributions(
    *,
    feature_names: list[str],
    feature_kinds: dict[str, str],
    input_values: dict[str, Any],
    grouped_shap_values: list[float],
) -> tuple[list[FeatureContribution], list[str], list[str]]:
    """Build ranked FeatureContribution objects for a custom model explanation."""
    contributions: list[FeatureContribution] = []
    for feat_name, value in zip(feature_names, grouped_shap_values):
        phi = float(value)
        if phi > 1e-7:
            direction: Literal["increases_failure_risk", "decreases_failure_risk", "neutral"] = "increases_failure_risk"
        elif phi < -1e-7:
            direction = "decreases_failure_risk"
        else:
            direction = "neutral"

        unit = "category" if feature_kinds.get(feat_name) == "categorical" else ""
        contributions.append(
            FeatureContribution(
                feature=feat_name,
                display_name=feat_name,
                input_value=input_values[feat_name],
                unit=unit,
                shap_value=round(phi, 6),
                direction=direction,
            )
        )

    contributions.sort(key=lambda item: abs(item.shap_value), reverse=True)
    top_positive = [
        c.display_name for c in contributions if c.direction == "increases_failure_risk"
    ]
    top_negative = [
        c.display_name for c in contributions if c.direction == "decreases_failure_risk"
    ]
    return contributions, top_positive, top_negative
