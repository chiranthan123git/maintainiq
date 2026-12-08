"""Business logic, dataset caching, OOD checks, and inference services."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from backend.schemas import InputWarning, PredictRequest, PredictResponse

NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
CATEGORICAL_FEATURE = "Type"

# Exact min/max ranges verified directly from data/ai4i2020.csv (10,000 rows).
# These are empirical dataset bounds, NOT physical safety thresholds.
AI4I_OBSERVED_RANGES: dict[str, tuple[str, float, float, str]] = {
    "air_temp": ("Air temperature [K]", 295.3, 304.5, "K"),
    "process_temp": ("Process temperature [K]", 305.7, 313.8, "K"),
    "rotational_speed": ("Rotational speed [rpm]", 1168.0, 2886.0, "rpm"),
    "torque": ("Torque [Nm]", 3.8, 76.6, "Nm"),
    "tool_wear": ("Tool wear [min]", 0.0, 253.0, "min"),
}
AI4I_TEMP_DIFF_MIN_K = 7.6
AI4I_TEMP_DIFF_MAX_K = 12.1

ANALYTICS_REQUIRED_COLUMNS = [
    "Type",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
    *NUMERIC_FEATURES,
]


def inspect_input_ranges(
    request: PredictRequest,
) -> tuple[
    bool,
    Literal["nominal", "out_of_distribution", "physically_inconsistent"],
    list[InputWarning],
]:
    """Compare incoming features against observed AI4I 2020 dataset bounds."""
    warnings: list[InputWarning] = []

    for field_name, (label, min_val, max_val, unit) in AI4I_OBSERVED_RANGES.items():
        value = getattr(request, field_name)
        if value < min_val or value > max_val:
            warnings.append(
                InputWarning(
                    field=field_name,
                    code="OUT_OF_OBSERVED_RANGE",
                    message=(
                        f"{label} ({value:g} {unit}) is outside the observed AI4I 2020 "
                        f"dataset range [{min_val:g}, {max_val:g}] {unit}."
                    ),
                    observed_range=f"{min_val:g}–{max_val:g} {unit}",
                )
            )

    temp_diff = round(request.process_temp - request.air_temp, 6)
    if request.process_temp < request.air_temp:
        warnings.append(
            InputWarning(
                field="process_temp",
                code="INCONSISTENT_TEMPERATURE_RELATION",
                message=(
                    f"Process temperature ({request.process_temp:g} K) is lower than "
                    f"air temperature ({request.air_temp:g} K). This relationship is "
                    "outside the expected dataset relationship and physically "
                    "inconsistent for heated machining; treat the model prediction with caution."
                ),
                observed_range=f"Process - Air: {AI4I_TEMP_DIFF_MIN_K:g}–{AI4I_TEMP_DIFF_MAX_K:g} K",
            )
        )
    elif temp_diff < AI4I_TEMP_DIFF_MIN_K or temp_diff > AI4I_TEMP_DIFF_MAX_K:
        warnings.append(
            InputWarning(
                field="process_temp",
                code="OUT_OF_OBSERVED_TEMP_DIFFERENTIAL",
                message=(
                    f"Process-to-air temperature differential ({temp_diff:g} K) is "
                    f"outside the observed AI4I 2020 range [{AI4I_TEMP_DIFF_MIN_K:g}, "
                    f"{AI4I_TEMP_DIFF_MAX_K:g}] K."
                ),
                observed_range=f"Process - Air: {AI4I_TEMP_DIFF_MIN_K:g}–{AI4I_TEMP_DIFF_MAX_K:g} K",
            )
        )

    out_of_distribution = len(warnings) > 0
    if any(w.code == "INCONSISTENT_TEMPERATURE_RELATION" for w in warnings):
        input_status: Literal["nominal", "out_of_distribution", "physically_inconsistent"] = (
            "physically_inconsistent"
        )
    elif out_of_distribution:
        input_status = "out_of_distribution"
    else:
        input_status = "nominal"

    return out_of_distribution, input_status, warnings


def _resolve_binary_class_indices(pipeline: Any) -> tuple[int, int]:
    """Resolve column indices for Normal (0) and Failure (1) classes dynamically."""
    classes = None
    if hasattr(pipeline, "named_steps") and "classifier" in pipeline.named_steps:
        classes = getattr(pipeline.named_steps["classifier"], "classes_", None)
    if classes is None:
        classes = getattr(pipeline, "classes_", None)
    if classes is None:
        return 0, 1

    class_list = [int(c) for c in classes]
    if 0 not in class_list or 1 not in class_list:
        raise RuntimeError(f"Unexpected classifier classes: {class_list}")
    return class_list.index(0), class_list.index(1)


def predict_observation(pipeline: Any, request: PredictRequest) -> PredictResponse:
    """Run single-pass predict_proba inference and dataset-range inspection."""
    row = pd.DataFrame(
        [
            {
                "Air temperature [K]": request.air_temp,
                "Process temperature [K]": request.process_temp,
                "Rotational speed [rpm]": request.rotational_speed,
                "Torque [Nm]": request.torque,
                "Tool wear [min]": request.tool_wear,
                CATEGORICAL_FEATURE: request.product_type,
            }
        ]
    )

    probabilities = pipeline.predict_proba(row)[0]
    normal_idx, failure_idx = _resolve_binary_class_indices(pipeline)

    prob_normal_raw = float(probabilities[normal_idx])
    prob_failure_raw = float(probabilities[failure_idx])
    if not (math.isfinite(prob_normal_raw) and math.isfinite(prob_failure_raw)):
        raise RuntimeError("Model returned non-finite probability values.")

    is_failure = prob_failure_raw >= request.threshold
    out_of_distribution, input_status, warnings = inspect_input_ranges(request)

    return PredictResponse(
        product_type=request.product_type,
        predicted_class="Failure" if is_failure else "Normal",
        normal_probability=round(prob_normal_raw * 100.0, 2),
        failure_probability=round(prob_failure_raw * 100.0, 2),
        threshold_used=request.threshold,
        out_of_distribution=out_of_distribution,
        input_status=input_status,
        warnings=warnings,
    )


def compute_analytics(csv_path: Path) -> dict[str, Any]:
    """Compute descriptive analytics once from the AI4I 2020 dataset."""
    df = pd.read_csv(csv_path)
    missing = [col for col in ANALYTICS_REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    total_records = int(len(df))
    if total_records == 0:
        raise ValueError("Dataset contains zero records.")

    failure_records = int(df["Machine failure"].sum())
    normal_records = total_records - failure_records

    product_analysis = (
        df.groupby("Type")["Machine failure"]
        .agg(["count", "sum"])
        .reset_index()
    )

    product_data = [
        {
            "type": str(row["Type"]),
            "total": int(row["count"]),
            "failures": int(row["sum"]),
            "failure_rate": round((float(row["sum"]) / float(row["count"])) * 100.0, 2),
        }
        for _, row in product_analysis.iterrows()
    ]

    failure_modes = {
        "Tool Wear Failure": int(df["TWF"].sum()),
        "Heat Dissipation Failure": int(df["HDF"].sum()),
        "Power Failure": int(df["PWF"].sum()),
        "Overstrain Failure": int(df["OSF"].sum()),
        "Random Failure": int(df["RNF"].sum()),
    }

    operating_parameters: dict[str, dict[str, float]] = {}
    columns = {
        "Air Temperature": "Air temperature [K]",
        "Process Temperature": "Process temperature [K]",
        "Rotational Speed": "Rotational speed [rpm]",
        "Torque": "Torque [Nm]",
        "Tool Wear": "Tool wear [min]",
    }

    for label, column in columns.items():
        operating_parameters[label] = {
            "average": round(float(df[column].mean()), 2),
            "minimum": round(float(df[column].min()), 2),
            "maximum": round(float(df[column].max()), 2),
        }

    return {
        "total_records": total_records,
        "normal_records": normal_records,
        "failure_records": failure_records,
        "failure_percentage": round((failure_records / total_records) * 100.0, 2),
        "product_analysis": product_data,
        "failure_modes": failure_modes,
        "operating_parameters": operating_parameters,
    }


def load_evaluation_summary(eval_path: Path) -> dict[str, Any]:
    """Load precomputed structured evaluation metrics from disk."""
    with eval_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or "models" not in data:
        raise ValueError("Evaluation summary JSON is missing expected 'models' key.")
    return data
