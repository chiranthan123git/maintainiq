"""SHAP explainability service for Random Forest failure predictions."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from backend.custom_inference import (
    _resolve_positive_negative_indices,
    extract_custom_feature_contributions,
    validate_dynamic_inputs,
)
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

CUSTOM_SHAP_ADDITIVITY_TOLERANCE = 1e-4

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


def _extract_feature_group_slices(
    preprocessor: Any,
    expected_width: int,
) -> dict[str, slice]:
    """Map transformed ColumnTransformer column indices back to original feature names."""
    groups: dict[str, slice] = {}
    offset = 0

    for name, transformer, cols in getattr(preprocessor, "transformers_", []):
        if transformer == "drop" or cols is None or len(cols) == 0:
            continue
        col_names = [str(c) for c in cols]
        if name == "num":
            for col in col_names:
                groups[col] = slice(offset, offset + 1)
                offset += 1
        elif name == "cat":
            encoder = (
                transformer.named_steps.get("encoder")
                if hasattr(transformer, "named_steps")
                else transformer
            )
            categories = getattr(encoder, "categories_", [])
            if len(categories) != len(col_names):
                raise RuntimeError("OneHotEncoder category metadata mismatch.")
            for col, cats in zip(col_names, categories):
                width = int(len(cats))
                groups[col] = slice(offset, offset + width)
                offset += width
        else:
            raise RuntimeError(f"Unsupported ColumnTransformer branch '{name}' for custom SHAP.")

    if offset != expected_width:
        raise RuntimeError(
            f"Transformed feature width mismatch for SHAP grouping: mapped {offset}, expected {expected_width}."
        )
    return groups


class CustomShapExplainerService:
    """Cached interventional TreeExplainer service for registered custom Random Forest pipelines."""

    def __init__(
        self,
        pipeline: Any,
        *,
        model_record: dict[str, Any],
        dataset_record: dict[str, Any],
        background_df: pd.DataFrame,
    ) -> None:
        if shap is None:
            raise RuntimeError(f"SHAP library is unavailable: {_SHAP_IMPORT_ERROR}")
        if not hasattr(pipeline, "named_steps"):
            raise ValueError("Expected scikit-learn Pipeline with 'preprocessor' and 'classifier'.")
        if "preprocessor" not in pipeline.named_steps or "classifier" not in pipeline.named_steps:
            raise ValueError("Pipeline is missing required 'preprocessor' or 'classifier' step.")

        self.pipeline = pipeline
        self.preprocessor = pipeline.named_steps["preprocessor"]
        self.classifier = pipeline.named_steps["classifier"]
        self.model_record = dict(model_record)
        self.dataset_record = dict(dataset_record)

        raw_schema = model_record.get("feature_schema_json")
        self.feature_schema: list[dict[str, Any]] = (
            json.loads(raw_schema) if isinstance(raw_schema, str) else list(raw_schema or [])
        )
        self.feature_names = [str(item["name"]) for item in self.feature_schema]
        self.feature_kinds = {
            str(item["name"]): str(item.get("kind", "numeric")) for item in self.feature_schema
        }
        self.neg_idx, self.pos_idx = _resolve_positive_negative_indices(pipeline)

        bg_ordered = background_df[self.feature_names].copy()
        bg_transformed = np.asarray(self.preprocessor.transform(bg_ordered), dtype=np.float32)
        self.background_sample_size = int(bg_transformed.shape[0])
        self.feature_groups = _extract_feature_group_slices(
            self.preprocessor, expected_width=int(bg_transformed.shape[1])
        )
        missing_groups = [name for name in self.feature_names if name not in self.feature_groups]
        if missing_groups:
            raise RuntimeError(f"Custom SHAP grouping missing feature(s): {missing_groups}")

        self.explainer = shap.TreeExplainer(
            self.classifier,
            data=bg_transformed,
            feature_perturbation="interventional",
            model_output="probability",
        )

    def explain(
        self,
        *,
        raw_inputs: dict[str, Any],
        threshold: float = 0.5,
    ) -> ExplainResponse:
        """Compute grouped probability-scale SHAP contributions for the positive target class."""
        validated_inputs, row_df, out_of_distribution, input_status, warnings = (
            validate_dynamic_inputs(raw_inputs, self.feature_schema)
        )

        probabilities = self.pipeline.predict_proba(row_df)[0]
        prob_neg_raw = float(probabilities[self.neg_idx])
        prob_pos_raw = float(probabilities[self.pos_idx])
        if not (math.isfinite(prob_neg_raw) and math.isfinite(prob_pos_raw)):
            raise RuntimeError("Model returned non-finite probabilities.")

        encoded_row = np.asarray(self.preprocessor.transform(row_df), dtype=np.float32)
        shap_raw = self.explainer.shap_values(encoded_row)
        if isinstance(shap_raw, list):
            vec = np.asarray(shap_raw[self.pos_idx], dtype=np.float64).reshape(-1)
        else:
            arr = np.asarray(shap_raw, dtype=np.float64)
            if arr.ndim == 3:
                vec = arr[0, :, self.pos_idx]
            elif arr.ndim == 2:
                vec = arr[0]
            else:
                vec = arr.reshape(-1)

        ev = np.asarray(self.explainer.expected_value, dtype=np.float64).reshape(-1)
        base_value = float(ev[self.pos_idx] if len(ev) > 1 else ev[0])
        if not (math.isfinite(base_value) and np.all(np.isfinite(vec))):
            raise RuntimeError("Non-finite SHAP values encountered.")

        grouped_values = [
            float(np.sum(vec[self.feature_groups[feat_name]]))
            for feat_name in self.feature_names
        ]
        reconstructed_raw = base_value + float(sum(grouped_values))
        additivity_error = abs(reconstructed_raw - prob_pos_raw)
        additivity_verified = additivity_error <= CUSTOM_SHAP_ADDITIVITY_TOLERANCE
        if not additivity_verified:
            raise RuntimeError(
                f"Custom SHAP additivity check failed: base+sum={reconstructed_raw:.12f}, "
                f"predicted={prob_pos_raw:.12f}, error={additivity_error:.3e} > "
                f"{CUSTOM_SHAP_ADDITIVITY_TOLERANCE}."
            )

        contributions, top_positive, top_negative = extract_custom_feature_contributions(
            feature_names=self.feature_names,
            feature_kinds=self.feature_kinds,
            input_values=validated_inputs,
            grouped_shap_values=grouped_values,
        )

        pos_label = str(self.model_record["positive_label"])
        neg_label = str(self.model_record["negative_label"])
        is_positive = prob_pos_raw >= threshold

        return ExplainResponse(
            product_type=None,
            predicted_class="Failure" if is_positive else "Normal",
            predicted_label=pos_label if is_positive else neg_label,
            normal_probability=round(prob_neg_raw * 100.0, 2),
            failure_probability=round(prob_pos_raw * 100.0, 2),
            threshold_used=threshold,
            out_of_distribution=out_of_distribution,
            input_status=input_status,
            warnings=warnings,
            explainer_method=(
                f"TreeExplainer (interventional Shapley grouped across {len(self.feature_names)} "
                "original features, raw probability output)"
            ),
            explained_class=f"{self.model_record['target_column']} = {pos_label} (positive)",
            output_scale="probability",
            background_sample_size=self.background_sample_size,
            base_value=round(base_value, 6),
            predicted_failure_probability_raw=round(prob_pos_raw, 6),
            reconstructed_probability=round(reconstructed_raw, 6),
            additivity_error=float(f"{additivity_error:.3e}"),
            additivity_tolerance=CUSTOM_SHAP_ADDITIVITY_TOLERANCE,
            additivity_verified=additivity_verified,
            contributions=contributions,
            top_positive_drivers=top_positive,
            top_negative_drivers=top_negative,
            disclaimer=EXPLAINABILITY_DISCLAIMER,
            model_id=str(self.model_record["model_id"]),
            model_name=str(self.model_record["name"]),
            model_version=str(self.model_record["version"]),
            dataset_id=str(self.dataset_record["dataset_id"]),
            dataset_name=str(self.dataset_record["name"]),
            dataset_version=int(self.dataset_record["version"]),
            is_baseline=False,
            positive_label=pos_label,
            negative_label=neg_label,
        )
