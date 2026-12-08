"""SHAP explainability service for Random Forest failure predictions."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from backend.schemas import (
    ExplainResponse,
    FeatureContribution,
    PredictRequest,
)
from backend.services import (
    CATEGORICAL_FEATURE,
    NUMERIC_FEATURES,
    _resolve_binary_class_indices,
    inspect_input_ranges,
)

try:
    import shap
except Exception as exc:  # pragma: no cover - defensive import guard
    shap = None  # type: ignore[assignment]
    _SHAP_IMPORT_ERROR: str | None = str(exc)
else:
    _SHAP_IMPORT_ERROR = None

# Tight machine-precision additivity tolerance achieved by ExactExplainer
# evaluating the preserved scikit-learn pipeline directly on all 2^6 coalitions.
ADDITIVITY_TOLERANCE = 1e-9
SHAP_BACKGROUND_SIZE = 100
TRAIN_TEST_SPLIT_SEED = 42

EXPLAINABILITY_DISCLAIMER = (
    "SHAP explains how the model arrived at its prediction. These contributions "
    "describe model behaviour and do not establish physical causes of machine failure."
)

ORIGINAL_FEATURE_METADATA: list[tuple[str, str, str, str]] = [
    ("Air temperature [K]", "Air Temperature", "air_temp", "K"),
    ("Process temperature [K]", "Process Temperature", "process_temp", "K"),
    ("Rotational speed [rpm]", "Rotational Speed", "rotational_speed", "rpm"),
    ("Torque [Nm]", "Torque", "torque", "Nm"),
    ("Tool wear [min]", "Tool Wear", "tool_wear", "min"),
    ("Type", "Product Type", "product_type", "category"),
]

# Fixed integer encoding used solely for shap.maskers.Independent masking on the
# single categorical feature 'Type', then decoded back to original labels before
# calling the preserved pipeline.
TYPE_CATEGORIES = np.array(["H", "L", "M"], dtype=object)
TYPE_TO_CODE: dict[str, float] = {"H": 0.0, "L": 1.0, "M": 2.0}


def encode_raw_features(df: pd.DataFrame) -> np.ndarray:
    """Encode the 6 original features into a float64 array for Independent masking."""
    encoded = np.empty((len(df), len(ORIGINAL_FEATURE_METADATA)), dtype=np.float64)
    for idx, col in enumerate(NUMERIC_FEATURES):
        encoded[:, idx] = df[col].to_numpy(dtype=np.float64)
    type_codes = df[CATEGORICAL_FEATURE].map(TYPE_TO_CODE)
    if type_codes.isna().any():
        bad = df.loc[type_codes.isna(), CATEGORICAL_FEATURE].unique().tolist()
        raise ValueError(f"Unsupported Product Type value(s) for SHAP encoding: {bad}")
    encoded[:, len(NUMERIC_FEATURES)] = type_codes.to_numpy(dtype=np.float64)
    return encoded


def decode_raw_features(encoded: np.ndarray) -> pd.DataFrame:
    """Decode masked float64 arrays back into the exact pipeline DataFrame schema."""
    arr = np.asarray(encoded, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    type_indices = np.rint(arr[:, len(NUMERIC_FEATURES)]).astype(int)
    if np.any((type_indices < 0) | (type_indices >= len(TYPE_CATEGORIES))):
        raise ValueError(f"Decoded invalid Type category index: {type_indices.tolist()}")

    data: dict[str, Any] = {
        col: arr[:, idx] for idx, col in enumerate(NUMERIC_FEATURES)
    }
    data[CATEGORICAL_FEATURE] = TYPE_CATEGORIES[type_indices]
    return pd.DataFrame(data)


def build_stratified_background(
    csv_path: Path,
    n_samples: int = SHAP_BACKGROUND_SIZE,
) -> np.ndarray:
    """Sample a stratified background subset strictly from the training split."""
    df = pd.read_csv(csv_path)
    feature_cols = [*NUMERIC_FEATURES, CATEGORICAL_FEATURE]
    missing = [col for col in [*feature_cols, "Machine failure"] if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns for SHAP background: {missing}")

    X = df[feature_cols].copy()
    y = df["Machine failure"].astype(int).values
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=TRAIN_TEST_SPLIT_SEED
    )

    sample_size = min(n_samples, len(X_train))
    _, X_bg, _, _ = train_test_split(
        X_train,
        y_train,
        test_size=sample_size,
        stratify=y_train,
        random_state=TRAIN_TEST_SPLIT_SEED,
    )
    return encode_raw_features(X_bg)


class ShapExplainerService:
    """Cached exact interventional SHAP explainer over the 6 original input features."""

    def __init__(self, pipeline: Any, csv_path: Path) -> None:
        if shap is None:
            raise RuntimeError(f"SHAP library is unavailable: {_SHAP_IMPORT_ERROR}")
        if not hasattr(pipeline, "named_steps"):
            raise ValueError("Expected scikit-learn Pipeline with 'preprocessor' and 'classifier'.")
        if "preprocessor" not in pipeline.named_steps or "classifier" not in pipeline.named_steps:
            raise ValueError("Pipeline is missing required 'preprocessor' or 'classifier' step.")

        self.pipeline = pipeline
        self.normal_idx, self.failure_idx = _resolve_binary_class_indices(pipeline)

        background_encoded = build_stratified_background(csv_path)
        self.background_sample_size = int(background_encoded.shape[0])

        bg_probs = self._predict_failure_probability_encoded(background_encoded)
        self.base_value = float(np.mean(bg_probs))
        if not math.isfinite(self.base_value):
            raise RuntimeError("SHAP background baseline probability is not finite.")

        masker = shap.maskers.Independent(
            background_encoded, max_samples=self.background_sample_size
        )
        # ExactExplainer enumerates all 2^6 = 64 interventional coalitions directly
        # through the preserved pipeline, avoiding _cext float32/float64 threshold
        # mismatches and avoiding invalid [1, 1, 0] one-hot Type coalitions.
        self.explainer = shap.Explainer(
            self._predict_failure_probability_encoded,
            masker,
            algorithm="exact",
        )

    def _predict_failure_probability_encoded(self, encoded: np.ndarray) -> np.ndarray:
        df = decode_raw_features(encoded)
        probs = self.pipeline.predict_proba(df)
        return np.asarray(probs[:, self.failure_idx], dtype=np.float64)

    def explain(self, request: PredictRequest) -> ExplainResponse:
        """Compute exact 6-feature SHAP contributions for Failure (class 1) probability."""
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

        probabilities = self.pipeline.predict_proba(row)[0]
        prob_normal_raw = float(probabilities[self.normal_idx])
        prob_failure_raw = float(probabilities[self.failure_idx])
        if not (math.isfinite(prob_normal_raw) and math.isfinite(prob_failure_raw)):
            raise RuntimeError("Model returned non-finite probabilities.")

        encoded_row = encode_raw_features(row)
        explanation = self.explainer(encoded_row, silent=True)

        base_value = float(np.asarray(explanation.base_values, dtype=np.float64).reshape(-1)[0])
        shap_vector = np.asarray(explanation.values, dtype=np.float64).reshape(-1)
        if len(shap_vector) != len(ORIGINAL_FEATURE_METADATA):
            raise RuntimeError(
                f"Expected {len(ORIGINAL_FEATURE_METADATA)} SHAP values, got {len(shap_vector)}."
            )
        if not (math.isfinite(base_value) and np.all(np.isfinite(shap_vector))):
            raise RuntimeError("Non-finite SHAP values encountered.")

        reconstructed_raw = base_value + float(np.sum(shap_vector))
        additivity_error = abs(reconstructed_raw - prob_failure_raw)
        additivity_verified = additivity_error <= ADDITIVITY_TOLERANCE
        if not additivity_verified:
            raise RuntimeError(
                f"SHAP additivity check failed: base+sum={reconstructed_raw:.12f}, "
                f"predicted={prob_failure_raw:.12f}, error={additivity_error:.3e} > {ADDITIVITY_TOLERANCE}."
            )

        contributions: list[FeatureContribution] = []
        for (orig_name, display_name, attr_name, unit), value in zip(
            ORIGINAL_FEATURE_METADATA, shap_vector
        ):
            phi = float(value)
            if phi > 1e-7:
                direction: Literal[
                    "increases_failure_risk", "decreases_failure_risk", "neutral"
                ] = "increases_failure_risk"
            elif phi < -1e-7:
                direction = "decreases_failure_risk"
            else:
                direction = "neutral"

            contributions.append(
                FeatureContribution(
                    feature=orig_name,
                    display_name=display_name,
                    input_value=getattr(request, attr_name),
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

        out_of_distribution, input_status, warnings = inspect_input_ranges(request)
        is_failure = prob_failure_raw >= request.threshold

        return ExplainResponse(
            product_type=request.product_type,
            predicted_class="Failure" if is_failure else "Normal",
            normal_probability=round(prob_normal_raw * 100.0, 2),
            failure_probability=round(prob_failure_raw * 100.0, 2),
            threshold_used=request.threshold,
            out_of_distribution=out_of_distribution,
            input_status=input_status,
            warnings=warnings,
            explainer_method=(
                "ExactExplainer (interventional Shapley over 6 original features, "
                "raw probability output)"
            ),
            explained_class="Failure (1)",
            output_scale="probability",
            background_sample_size=self.background_sample_size,
            base_value=round(base_value, 6),
            predicted_failure_probability_raw=round(prob_failure_raw, 6),
            reconstructed_probability=round(reconstructed_raw, 6),
            additivity_error=float(f"{additivity_error:.3e}"),
            additivity_tolerance=ADDITIVITY_TOLERANCE,
            additivity_verified=additivity_verified,
            contributions=contributions,
            top_positive_drivers=top_positive,
            top_negative_drivers=top_negative,
            disclaimer=EXPLAINABILITY_DISCLAIMER,
        )
