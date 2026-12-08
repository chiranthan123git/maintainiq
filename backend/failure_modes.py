"""Multi-label failure-mode inference service for AI4I 2020 (HDF, PWF, OSF, TWF, RNF)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd

from backend.schemas import (
    FailureModePrediction,
    FailureModesResponse,
    PredictRequest,
)
from backend.services import (
    CATEGORICAL_FEATURE,
    NUMERIC_FEATURES,
    _resolve_binary_class_indices,
    inspect_input_ranges,
)

FAILURE_MODE_CODES = ["HDF", "PWF", "OSF", "TWF", "RNF"]
EXPECTED_FEATURE_ORDER = [*NUMERIC_FEATURES, CATEGORICAL_FEATURE]
FORBIDDEN_LEAKAGE_COLUMNS = {
    "UDI",
    "Product ID",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
}


class FailureModeService:
    """Loads and serves the five independent binary failure-mode pipelines."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        eval_path = models_dir / "evaluation.json"
        if not eval_path.exists():
            raise FileNotFoundError(
                f"Failure-mode evaluation metadata not found at {eval_path}. "
                "Run train_multilabel.py to generate multi-label artifacts."
            )

        with eval_path.open("r", encoding="utf-8") as handle:
            self.evaluation: dict[str, Any] = json.load(handle)

        eval_features = self.evaluation.get("feature_columns")
        if eval_features != EXPECTED_FEATURE_ORDER:
            raise ValueError(
                f"Unexpected failure-mode feature order {eval_features}; "
                f"expected {EXPECTED_FEATURE_ORDER}."
            )
        if not set(eval_features).isdisjoint(FORBIDDEN_LEAKAGE_COLUMNS):
            raise ValueError("Failure-mode feature schema contains forbidden target/ID columns.")

        modes_meta = self.evaluation.get("modes", {})
        self.pipelines: dict[str, Any] = {}

        for code in FAILURE_MODE_CODES:
            if code not in modes_meta:
                raise ValueError(f"Evaluation metadata missing failure mode '{code}'.")
            artifact_file = modes_meta[code].get(
                "artifact_file", f"{code.lower()}_pipeline.joblib"
            )
            artifact_path = models_dir / artifact_file
            if not artifact_path.exists():
                raise FileNotFoundError(
                    f"Missing failure-mode artifact for {code} at {artifact_path}."
                )

            pipe = joblib.load(artifact_path)
            self._validate_pipeline_features(code, pipe)
            self.pipelines[code] = pipe

    @staticmethod
    def _validate_pipeline_features(code: str, pipeline: Any) -> None:
        if not hasattr(pipeline, "named_steps") or "preprocessor" not in pipeline.named_steps:
            raise ValueError(f"Failure-mode pipeline '{code}' is missing 'preprocessor' step.")
        pre = pipeline.named_steps["preprocessor"]
        feat_in = list(getattr(pre, "feature_names_in_", []))
        if feat_in != EXPECTED_FEATURE_ORDER:
            raise ValueError(
                f"Failure-mode pipeline '{code}' feature_names_in_={feat_in} "
                f"does not match {EXPECTED_FEATURE_ORDER}."
            )
        if not set(feat_in).isdisjoint(FORBIDDEN_LEAKAGE_COLUMNS):
            raise ValueError(f"Leakage detected in pipeline '{code}' input features.")

    def predict(self, request: PredictRequest) -> FailureModesResponse:
        """Run five independent binary predictions without normalizing probabilities."""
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

        modes_meta = self.evaluation["modes"]
        predictions: list[FailureModePrediction] = []

        for code in FAILURE_MODE_CODES:
            pipe = self.pipelines[code]
            meta = modes_meta[code]
            threshold = float(meta["selected_threshold"])

            probabilities = pipe.predict_proba(row)[0]
            _, pos_idx = _resolve_binary_class_indices(pipe)
            prob_raw = float(probabilities[pos_idx])
            if not math.isfinite(prob_raw):
                raise RuntimeError(f"Non-finite probability returned for failure mode '{code}'.")

            is_predicted = prob_raw >= threshold
            reliability: Literal["strong", "weak", "unreliable"] = meta["reliability"]
            warning_msg = (
                meta["evidence_note"]
                if reliability in {"weak", "unreliable"}
                else None
            )

            test_metrics = meta["metrics_at_selected_threshold"]
            sample_counts = meta["sample_counts"]

            predictions.append(
                FailureModePrediction(
                    code=code,
                    name=meta["name"],
                    probability=round(prob_raw * 100.0, 2),
                    threshold=round(threshold, 2),
                    predicted=is_predicted,
                    reliability=reliability,
                    warning=warning_msg,
                    evidence_note=meta["evidence_note"],
                    test_pr_auc=float(meta["pr_auc"]),
                    test_precision=float(test_metrics["precision"]),
                    test_recall=float(test_metrics["recall"]),
                    test_f1=float(test_metrics["f1_score"]),
                    test_positive_count=int(sample_counts["test_positive"]),
                )
            )

        predicted_modes = [p.code for p in predictions if p.predicted]
        out_of_distribution, input_status, input_warnings = inspect_input_ranges(request)

        return FailureModesResponse(
            product_type=request.product_type,
            predictions=predictions,
            predicted_modes=predicted_modes,
            active_predicted_count=len(predicted_modes),
            out_of_distribution=out_of_distribution,
            input_status=input_status,
            warnings=input_warnings,
            coexistence_note=self.evaluation["notes"]["non_exclusivity"],
            synthetic_disclaimer=self.evaluation["notes"]["synthetic_labels"],
        )
