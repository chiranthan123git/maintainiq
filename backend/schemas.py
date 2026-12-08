"""Pydantic v2 request and response schemas for the MAINTAINIQ API."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

VALID_CATEGORIES = ["H", "L", "M"]


def _validate_finite_numeric(value: Any) -> float:
    """Reject booleans, strings, null, NaN, and positive/negative infinity."""
    if isinstance(value, bool):
        raise ValueError("Boolean values are not valid for numerical parameters.")
    if not isinstance(value, (int, float)):
        raise ValueError("Input must be a valid finite number.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError("Input must be finite (NaN and Infinity are not allowed).")
    return numeric


class PredictRequest(BaseModel):
    """Operating parameters for a single machine observation."""

    model_config = ConfigDict(allow_inf_nan=False)

    product_type: str = Field(..., description="Product Type (H, L, or M)")
    air_temp: float = Field(..., ge=0, description="Air temperature [K]")
    process_temp: float = Field(..., ge=0, description="Process temperature [K]")
    rotational_speed: float = Field(..., ge=0, description="Rotational speed [rpm]")
    torque: float = Field(..., ge=0, description="Torque [Nm]")
    tool_wear: float = Field(..., ge=0, description="Tool wear [min]")
    threshold: float = Field(
        default=0.5,
        gt=0.0,
        lt=1.0,
        description="Optional classification decision threshold in (0, 1).",
    )

    @field_validator("product_type", mode="before")
    @classmethod
    def validate_product_type(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError(
                f"Invalid product type '{value}'. Expected one of {VALID_CATEGORIES}."
            )
        normalised = value.strip().upper()
        if normalised not in VALID_CATEGORIES:
            raise ValueError(
                f"Invalid product type '{value}'. Expected one of {VALID_CATEGORIES}."
            )
        return normalised

    @field_validator(
        "air_temp",
        "process_temp",
        "rotational_speed",
        "torque",
        "tool_wear",
        "threshold",
        mode="before",
    )
    @classmethod
    def validate_numeric_fields(cls, value: Any) -> float:
        return _validate_finite_numeric(value)


class InputWarning(BaseModel):
    """Structured warning for out-of-distribution or physically inconsistent inputs."""

    field: str
    code: str
    message: str
    observed_range: str | None = None


class PredictResponse(BaseModel):
    """Prediction result returned to the frontend."""

    product_type: str
    predicted_class: Literal["Normal", "Failure"]
    normal_probability: float
    failure_probability: float
    threshold_used: float
    out_of_distribution: bool
    input_status: Literal["nominal", "out_of_distribution", "physically_inconsistent"]
    warnings: list[InputWarning] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Health-check response."""

    status: Literal["ok", "error"]
    model_loaded: bool
    model_path: str
    model_error: str | None = None
    analytics_loaded: bool = False
    analytics_error: str | None = None
    evaluation_loaded: bool = False
    evaluation_error: str | None = None
    explainer_loaded: bool = False
    explainer_error: str | None = None
    failure_modes_loaded: bool = False
    failure_modes_count: int = 0
    failure_modes_error: str | None = None
    scikit_learn_version: str | None = None
    shap_version: str | None = None


class FailureModePrediction(BaseModel):
    """Independent binary prediction for one AI4I 2020 failure mode."""

    code: Literal["HDF", "PWF", "OSF", "TWF", "RNF"]
    name: str
    probability: float
    threshold: float
    predicted: bool
    reliability: Literal["strong", "weak", "unreliable"]
    warning: str | None = None
    evidence_note: str
    test_pr_auc: float
    test_precision: float
    test_recall: float
    test_f1: float
    test_positive_count: int


class FailureModesResponse(BaseModel):
    """Multi-label failure-mode prediction response (probabilities do not sum to 100%)."""

    product_type: str
    predictions: list[FailureModePrediction]
    predicted_modes: list[str]
    active_predicted_count: int
    out_of_distribution: bool
    input_status: Literal["nominal", "out_of_distribution", "physically_inconsistent"]
    warnings: list[InputWarning] = Field(default_factory=list)
    coexistence_note: str
    synthetic_disclaimer: str


class FailureModesEvaluationResponse(BaseModel):
    """Structured evaluation report across all five independent failure-mode models."""

    schema_version: str
    generated_at_utc: str
    scikit_learn_version: str
    model_architecture: str
    feature_columns: list[str]
    excluded_columns: list[str]
    split: dict[str, Any]
    dataset_label_facts: dict[str, int]
    notes: dict[str, str]
    modes: dict[str, Any]


class FeatureContribution(BaseModel):
    """SHAP contribution of one original input feature on the probability scale."""

    feature: str
    display_name: str
    input_value: float | str
    unit: str
    shap_value: float
    direction: Literal["increases_failure_risk", "decreases_failure_risk", "neutral"]


class ExplainResponse(BaseModel):
    """SHAP explanation for a single machine observation (Failure class 1)."""

    product_type: str
    predicted_class: Literal["Normal", "Failure"]
    normal_probability: float
    failure_probability: float
    threshold_used: float
    out_of_distribution: bool
    input_status: Literal["nominal", "out_of_distribution", "physically_inconsistent"]
    warnings: list[InputWarning] = Field(default_factory=list)
    explainer_method: str
    explained_class: str
    output_scale: Literal["probability"]
    background_sample_size: int
    base_value: float
    predicted_failure_probability_raw: float
    reconstructed_probability: float
    additivity_error: float
    additivity_tolerance: float
    additivity_verified: bool
    contributions: list[FeatureContribution]
    top_positive_drivers: list[str]
    top_negative_drivers: list[str]
    disclaimer: str


class ProductAnalysisItem(BaseModel):
    type: str
    total: int
    failures: int
    failure_rate: float


class ParameterSummary(BaseModel):
    average: float
    minimum: float
    maximum: float


class AnalyticsResponse(BaseModel):
    """Descriptive analytics derived from the AI4I 2020 dataset."""

    total_records: int
    normal_records: int
    failure_records: int
    failure_percentage: float
    product_analysis: list[ProductAnalysisItem]
    failure_modes: dict[str, int]
    operating_parameters: dict[str, ParameterSummary]


class FeatureRangeSummary(BaseModel):
    min: float
    max: float
    mean: float
    std: float


class EvaluationDatasetMetadata(BaseModel):
    name: str
    total_rows: int
    train_rows: int
    test_rows: int
    train_failures: int
    test_failures: int
    failure_rate: float
    split_strategy: str
    feature_columns: list[str]
    excluded_columns: list[str]
    target_column: str
    observed_feature_ranges: dict[str, FeatureRangeSummary]


class ModelMetricsSummary(BaseModel):
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    pr_auc: float


class ConfusionMatrixSummary(BaseModel):
    tn: int
    fp: int
    fn: int
    tp: int
    matrix: list[list[int]]
    false_positive_rate: float
    false_negative_rate: float


class RocCurvePoint(BaseModel):
    fpr: float
    tpr: float
    threshold: float | None = None


class RocCurveData(BaseModel):
    points: list[RocCurvePoint]
    raw_point_count: int
    downsampled: bool


class PrCurvePoint(BaseModel):
    recall: float
    precision: float
    threshold: float | None = None


class PrCurveData(BaseModel):
    points: list[PrCurvePoint]
    raw_point_count: int
    downsampled: bool


class ThresholdSweepPoint(BaseModel):
    threshold: float
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    tn: int
    fp: int
    fn: int
    tp: int
    predicted_positives: int
    false_positive_rate: float
    false_negative_rate: float


class ModelEvaluationEntry(BaseModel):
    model_key: str
    display_name: str
    source: str
    default_threshold: float
    metrics: ModelMetricsSummary
    confusion_matrix: ConfusionMatrixSummary
    roc_curve: RocCurveData
    pr_curve: PrCurveData
    threshold_sweep: list[ThresholdSweepPoint]
    best_f1_threshold: ThresholdSweepPoint


class EvaluationResponse(BaseModel):
    """Structured model evaluation report served from models/evaluation_summary.json."""

    schema_version: str
    generated_at_utc: str
    scikit_learn_version: str
    dataset: EvaluationDatasetMetadata
    models: dict[str, ModelEvaluationEntry]
    notes: dict[str, str]
