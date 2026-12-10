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
    """Prediction result returned to the frontend (AI4I baseline and custom models)."""

    product_type: str | None = None
    predicted_class: str
    predicted_label: str | None = None
    normal_probability: float
    failure_probability: float
    threshold_used: float
    out_of_distribution: bool
    input_status: Literal["nominal", "out_of_distribution", "physically_inconsistent"]
    warnings: list[InputWarning] = Field(default_factory=list)
    model_id: str | None = None
    model_name: str | None = None
    model_version: str | None = None
    dataset_id: str | None = None
    dataset_name: str | None = None
    dataset_version: int | None = None
    is_baseline: bool = True
    target_column: str | None = None
    positive_label: str | None = None
    negative_label: str | None = None
    inputs: dict[str, Any] | None = None
    prediction_id: str | None = None
    history_saved: bool = False
    history_error: str | None = None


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
    storage_ready: bool = False
    database_ok: bool = False
    storage_error: str | None = None
    active_dataset_id: str | None = None
    active_model_id: str | None = None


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
    prediction_id: str | None = None
    history_attached: bool = False
    history_error: str | None = None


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
    """SHAP explanation for a single machine observation (positive failure/target class)."""

    product_type: str | None = None
    predicted_class: str
    predicted_label: str | None = None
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
    model_id: str | None = None
    model_name: str | None = None
    model_version: str | None = None
    dataset_id: str | None = None
    dataset_name: str | None = None
    dataset_version: int | None = None
    is_baseline: bool = True
    positive_label: str | None = None
    negative_label: str | None = None
    prediction_id: str | None = None
    history_attached: bool = False
    history_error: str | None = None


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


# ---------------------------------------------------------------------------
# Stage 2A — Custom Dataset Lab, Training & Model Registry Schemas
# ---------------------------------------------------------------------------


def _reject_bool_int(value: Any) -> Any:
    """Prevent Python/JSON booleans from silently coercing to integer fields."""
    if isinstance(value, bool):
        raise ValueError("Boolean values are not valid for integer parameters.")
    return value


class ValidationIssue(BaseModel):
    """Structured error, warning, or informational issue from inspection or validation."""

    code: str
    severity: Literal["error", "warning", "info"]
    message: str
    column: str | None = None


class NumericColumnStats(BaseModel):
    """Summary statistics for a numeric column (finite values only)."""

    min: float | None = None
    max: float | None = None
    mean: float | None = None
    median: float | None = None
    std: float | None = None


class CategoryCount(BaseModel):
    """Top observed category frequency entry."""

    value: str
    count: int


class ColumnProfile(BaseModel):
    """Per-column structural and statistical profile from dataset inspection."""

    name: str
    inferred_dtype: str
    kind: Literal["numeric", "categorical", "datetime", "other"]
    missing_count: int
    missing_pct: float
    non_finite_count: int
    unique_count: int
    cardinality: int
    numeric_stats: NumericColumnStats | None = None
    top_categories: list[CategoryCount] | None = None
    is_binary_candidate: bool
    is_constant: bool
    is_identifier_like: bool
    exceeds_categorical_cardinality: bool
    high_missing: bool
    all_null: bool
    warnings: list[str] = Field(default_factory=list)


class DatasetInspectionPayload(BaseModel):
    """Full dataset inspection profile (no OS filesystem paths)."""

    record_count: int
    column_count: int
    duplicate_rows: int
    columns: list[ColumnProfile]
    target_candidates: list[str]
    suggested_features: list[str]
    dataset_warnings: list[ValidationIssue] = Field(default_factory=list)


class TargetClassEntry(BaseModel):
    """Observed class count and percentage for a target column."""

    label: str
    count: int
    percentage: float


class TargetDistributionSummary(BaseModel):
    """Class distribution summary for a candidate binary target column."""

    total_rows: int
    usable_rows: int
    missing_target_rows: int
    class_count: int
    is_binary: bool
    minority_class: str | None = None
    minority_count: int
    classes: list[TargetClassEntry]


class DatasetSummary(BaseModel):
    """Summary metadata for a registered dataset (zero OS path fields)."""

    dataset_id: str
    name: str
    original_filename: str
    version: int
    is_baseline: bool
    storage_scope: Literal["baseline", "custom"]
    file_size_bytes: int
    sha256: str
    row_count: int
    column_count: int
    duplicate_count: int
    created_at: str


class DatasetDetailResponse(DatasetSummary):
    """Detailed dataset metadata including full column inspection."""

    inspection: DatasetInspectionPayload


class DatasetListResponse(BaseModel):
    """List of registered datasets."""

    datasets: list[DatasetSummary]
    total: int


class DatasetInspectionResponse(BaseModel):
    """Dataset inspection payload with optional target class distribution."""

    dataset_id: str
    name: str
    version: int
    inspection: DatasetInspectionPayload
    target_distribution: TargetDistributionSummary | None = None


class ValidateSelectionRequest(BaseModel):
    """Target and feature selection validation request."""

    model_config = ConfigDict(allow_inf_nan=False)

    target_column: str
    positive_label: str | None = None
    selected_features: list[str]


class ValidateSelectionResponse(BaseModel):
    """Actionable target/feature validation result with leakage and cardinality checks."""

    valid: bool
    dataset_id: str
    target_column: str
    positive_label: str | None = None
    negative_label: str | None = None
    errors: list[ValidationIssue]
    warnings: list[ValidationIssue]
    target_distribution: TargetDistributionSummary | None = None
    feature_schema: list[dict[str, Any]]
    excluded_columns: list[dict[str, Any]]


class TrainModelRequest(BaseModel):
    """Synchronous custom Random Forest binary classification training request."""

    model_config = ConfigDict(allow_inf_nan=False)

    dataset_id: str
    target_column: str
    positive_label: str | None = None
    selected_features: list[str]
    model_name: str | None = None
    test_size: float = Field(default=0.20, ge=0.10, le=0.40)
    n_estimators: int = Field(default=150, ge=10, le=300)
    min_samples_leaf: int = Field(default=2, ge=1, le=20)
    random_state: int = Field(default=42, ge=0, le=2147483647)
    class_weight: Literal["balanced", "balanced_subsample"] = "balanced"

    @field_validator("test_size", mode="before")
    @classmethod
    def validate_test_size(cls, value: Any) -> float:
        return _validate_finite_numeric(value)

    @field_validator("n_estimators", "min_samples_leaf", "random_state", mode="before")
    @classmethod
    def validate_int_hyperparams(cls, value: Any) -> Any:
        return _reject_bool_int(value)


class ModelSummary(BaseModel):
    """Summary metadata for a registered model version (zero OS path fields)."""

    model_id: str
    dataset_id: str
    name: str
    version: str
    version_num: int
    is_baseline: bool
    storage_scope: Literal["baseline", "custom"]
    status: Literal["running", "completed", "failed"]
    algorithm: str
    target_column: str
    positive_label: str
    negative_label: str
    shap_supported: bool
    failure_modes_supported: bool
    artifact_available: bool
    created_at: str
    completed_at: str | None = None


class ModelDetailResponse(ModelSummary):
    """Detailed model metadata, held-out metrics, split stats, and SHAP compatibility."""

    feature_columns: list[str]
    feature_schema: list[dict[str, Any]]
    excluded_columns: list[dict[str, Any]]
    hyperparameters: dict[str, Any]
    shap_unsupported_reason: str | None = None
    encoded_feature_count: int | None = None
    has_shap_background: bool = False
    metrics: dict[str, Any] | None = None
    confusion_matrix: dict[str, Any] | None = None
    split_metadata: dict[str, Any] | None = None
    warnings: list[ValidationIssue] = Field(default_factory=list)
    error_message: str | None = None


class ModelListResponse(BaseModel):
    """List of registered model versions."""

    models: list[ModelSummary]
    total: int


# ---------------------------------------------------------------------------
# Stage 2B — Active Model Switching & Dynamic Overview/Prediction Schemas
# ---------------------------------------------------------------------------


class DynamicPredictRequest(BaseModel):
    """Dynamic prediction request mapped to active model feature_schema."""

    model_config = ConfigDict(allow_inf_nan=False)

    inputs: dict[str, Any]
    threshold: float = Field(
        default=0.5,
        gt=0.0,
        lt=1.0,
        description="Optional classification decision threshold in (0, 1).",
    )

    @field_validator("threshold", mode="before")
    @classmethod
    def validate_threshold(cls, value: Any) -> float:
        return _validate_finite_numeric(value)


class ActivateModelRequest(BaseModel):
    """Request to switch active dataset/model in SQLite app_state."""

    model_id: str = Field(..., min_length=3, max_length=64)


class ActiveContextResponse(BaseModel):
    """Unified active dataset + active model capability state for the UI."""

    model_id: str
    model_name: str
    model_version: str
    dataset_id: str
    dataset_name: str
    dataset_version: int
    is_baseline: bool
    storage_scope: Literal["baseline", "custom"]
    algorithm: str
    target_column: str
    positive_label: str
    negative_label: str
    row_count: int
    column_count: int
    shap_supported: bool
    shap_unsupported_reason: str | None = None
    failure_modes_supported: bool
    failure_modes_unsupported_reason: str | None = None
    active_model_error: str | None = None
    feature_columns: list[str]
    feature_schema: list[dict[str, Any]]
    metrics: dict[str, Any] | None = None
    confusion_matrix: dict[str, Any] | None = None
    split_metadata: dict[str, Any] | None = None
    warnings: list[ValidationIssue] = Field(default_factory=list)
    updated_at: str | None = None


class ActivateModelResponse(BaseModel):
    """Confirmation of atomic model activation."""

    activated: bool
    message: str
    active_context: ActiveContextResponse


class OverviewDistributionItem(BaseModel):
    """One slice in the Overview class distribution donut chart."""

    name: str
    value: int
    percentage: float
    color: str


class OverviewResponse(BaseModel):
    """Dynamic Overview metrics and class breakdown computed strictly from active model/dataset."""

    model_id: str
    model_name: str
    model_version: str
    dataset_id: str
    dataset_name: str
    dataset_version: int
    is_baseline: bool
    storage_scope: Literal["baseline", "custom"]
    algorithm: str
    target_column: str
    positive_label: str
    negative_label: str
    total_records: int
    usable_records: int
    positive_records: int
    negative_records: int
    positive_percentage: float
    negative_percentage: float
    distribution: list[OverviewDistributionItem]
    shap_supported: bool
    shap_unsupported_reason: str | None = None
    failure_modes_supported: bool
    metrics: dict[str, Any]
    confusion_matrix: dict[str, Any]
    split_metadata: dict[str, Any]
    warnings: list[ValidationIssue] = Field(default_factory=list)


class HistorySummaryItem(BaseModel):
    """Lightweight paginated prediction history row (omits bulky analysis payloads)."""

    prediction_id: str
    created_at: str
    updated_at: str
    dataset_id: str
    dataset_name: str
    dataset_version: int
    model_id: str
    model_name: str
    model_version: str
    algorithm: str
    is_baseline: bool
    prediction_type: Literal["baseline_ai4i", "custom_binary"]
    target_column: str
    positive_label: str
    negative_label: str
    predicted_class: str
    predicted_label: str
    normal_probability: float
    failure_probability: float
    classification_threshold: float
    input_status: Literal["nominal", "out_of_distribution", "physically_inconsistent"]
    out_of_distribution: bool
    warning_count: int = 0
    shap_supported: bool = False
    has_shap: bool = False
    shap_generated_at: str | None = None
    failure_modes_supported: bool = False
    has_failure_modes: bool = False
    failure_modes_generated_at: str | None = None


class HistoryListResponse(BaseModel):
    """Server-paginated chronological list of persistent prediction records."""

    items: list[HistorySummaryItem]
    total: int
    limit: int
    offset: int
    has_more: bool


class HistoryModelFilterOption(BaseModel):
    """Model identity filter option derived from stored history records."""

    model_id: str
    model_name: str
    model_version: str
    is_baseline: bool


class HistoryDatasetFilterOption(BaseModel):
    """Dataset identity filter option derived from stored history records."""

    dataset_id: str
    dataset_name: str
    dataset_version: int
    is_baseline: bool


class HistoryFilterOptionsResponse(BaseModel):
    """Distinct historical model and dataset identities for filter controls."""

    models: list[HistoryModelFilterOption]
    datasets: list[HistoryDatasetFilterOption]


class HistoryDetailResponse(BaseModel):
    """Complete immutable snapshot of a saved prediction and optional analyses."""

    prediction_id: str
    created_at: str
    updated_at: str
    dataset_id: str
    dataset_name: str
    dataset_version: int
    model_id: str
    model_name: str
    model_version: str
    algorithm: str
    is_baseline: bool
    prediction_type: Literal["baseline_ai4i", "custom_binary"]
    target_column: str
    positive_label: str
    negative_label: str
    predicted_class: str
    predicted_label: str
    normal_probability: float
    failure_probability: float
    classification_threshold: float
    input_status: Literal["nominal", "out_of_distribution", "physically_inconsistent"]
    out_of_distribution: bool
    inputs: dict[str, Any]
    warnings: list[InputWarning] = Field(default_factory=list)
    shap_supported: bool = False
    has_shap: bool = False
    shap_explanation: ExplainResponse | None = None
    shap_generated_at: str | None = None
    failure_modes_supported: bool = False
    has_failure_modes: bool = False
    failure_modes: FailureModesResponse | None = None
    failure_modes_generated_at: str | None = None
    model_is_currently_active: bool = False
    model_artifact_available: bool = False


class DeleteHistoryResponse(BaseModel):
    """Confirmation returned after deleting a single prediction history record."""

    deleted: bool
    prediction_id: str
    message: str


class GenerateAnalyticsRequest(BaseModel):
    """Request options for on-demand active dataset analytics."""

    force_refresh: bool = False


class AnalyticsClassItem(BaseModel):
    key: Literal["negative", "positive"]
    label: str
    count: int
    percentage: float
    color: str


class AnalyticsCategoryItem(BaseModel):
    value: str
    label: str
    total: int
    normal_count: int
    failure_count: int
    failure_rate: float


class AnalyticsCategoricalBreakdown(BaseModel):
    feature: str
    display_name: str
    category_count: int
    categories: list[AnalyticsCategoryItem]


class AnalyticsHistogramBin(BaseModel):
    range: str
    min_edge: float | None = None
    max_edge: float | None = None
    count: int
    normal_count: int
    failure_count: int
    percentage: float


class AnalyticsNumericFeature(BaseModel):
    feature: str
    display_name: str
    unit: str
    count: int
    missing_count: int
    minimum: float | None = None
    maximum: float | None = None
    average: float | None = None
    median: float | None = None
    std: float | None = None
    normal_count: int
    normal_average: float | None = None
    normal_median: float | None = None
    failure_count: int
    failure_average: float | None = None
    failure_median: float | None = None
    mean_difference: float | None = None
    target_correlation: float | None = None
    bins: list[AnalyticsHistogramBin]


class AnalyticsFailureModeItem(BaseModel):
    code: str
    name: str
    count: int
    share_of_events: float
    share_of_failures: float


class GeneratedAnalyticsResponse(BaseModel):
    """On-demand analytics computed dynamically from the active model's dataset."""

    dataset_id: str
    dataset_name: str
    dataset_version: int
    dataset_sha256: str
    model_id: str
    model_name: str
    model_version: str
    is_baseline: bool
    algorithm: str
    target_column: str
    positive_label: str
    negative_label: str
    computed_at: str
    cached: bool = False
    total_records: int
    usable_records: int
    dropped_target_rows: int
    duplicate_rows: int
    normal_records: int
    failure_records: int
    normal_percentage: float
    failure_percentage: float
    class_distribution: list[AnalyticsClassItem]
    categorical_breakdowns: list[AnalyticsCategoricalBreakdown]
    numeric_features: list[AnalyticsNumericFeature]
    failure_modes: list[AnalyticsFailureModeItem] | None = None
    total_mode_events: int | None = None
    insights: list[str]
