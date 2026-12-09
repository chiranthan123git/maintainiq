"""Leakage-safe model training, held-out evaluation, SHAP compatibility, and payload formatting."""

from __future__ import annotations

import json
import logging
import math
import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.database import (
    atomic_write_joblib,
    atomic_write_text,
    resolve_managed_path,
    sanitize_error_message,
)
from backend.dataset_service import (
    canonical_label,
    load_registered_dataset_dataframe,
    validate_dataset_selection,
)
from backend.registry import (
    BASELINE_MODEL_ID,
    complete_training_model_record,
    create_training_model_record,
    fail_training_model_record,
    normalize_resource_name,
)

try:
    import shap
except Exception as exc:  # pragma: no cover - defensive import guard
    shap = None  # type: ignore[assignment]
    _SHAP_IMPORT_ERROR: str | None = str(exc)
else:
    _SHAP_IMPORT_ERROR = None

logger = logging.getLogger(__name__)

MAX_SHAP_ENCODED_FEATURES = 60
SHAP_BACKGROUND_SIZE = 100

MIN_TEST_SIZE = 0.10
MAX_TEST_SIZE = 0.40
MIN_N_ESTIMATORS = 10
MAX_N_ESTIMATORS = 300
MIN_SAMPLES_LEAF_LOWER = 1
MIN_SAMPLES_LEAF_UPPER = 20
MIN_RANDOM_STATE = 0
MAX_RANDOM_STATE = 2**31 - 1
ALLOWED_CLASS_WEIGHTS = ("balanced", "balanced_subsample")
STATISTICALLY_LIMITED_MIN_TEST_MINORITY = 10
SEVERE_IMBALANCE_THRESHOLD = 0.10


class TrainingValidationError(Exception):
    """Raised when dataset selection or training configuration fails pre-training validation."""

    def __init__(self, detail: dict[str, Any]) -> None:
        self.detail = detail
        super().__init__(str(detail.get("message", "Training validation failed.")))


class TrainingExecutionError(Exception):
    """Raised when model training, evaluation, or artifact persistence fails."""

    def __init__(self, model_id: str, message: str) -> None:
        self.model_id = model_id
        self.message = message
        super().__init__(message)


def _finite_float(value: Any, *, decimals: int | None = None) -> float | None:
    """Convert numeric scalar to a finite Python float, returning None if NaN/inf."""
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    if decimals is not None:
        return round(numeric, decimals)
    return numeric


def _sanitize_json_value(value: Any) -> Any:
    """Recursively ensure all floats are finite before JSON serialization."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (np.floating,)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(item) for item in value]
    return value


def _parse_json_field(raw: Any, *, default: Any) -> Any:
    """Parse a SQLite *_json string cleanly, returning default when null/empty."""
    if raw is None:
        return default
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return default
        return json.loads(stripped)
    return raw


def _validate_hyperparameters(
    *,
    test_size: float,
    n_estimators: int,
    min_samples_leaf: int,
    random_state: int,
    class_weight: str,
) -> dict[str, Any]:
    """Validate training hyperparameters against Stage 2A safety bounds."""
    errors: list[dict[str, Any]] = []

    if isinstance(test_size, bool) or not isinstance(test_size, (int, float)) or not math.isfinite(float(test_size)):
        errors.append(
            {
                "code": "INVALID_HYPERPARAMETER",
                "severity": "error",
                "message": "test_size must be a finite number between 0.10 and 0.40.",
                "column": None,
            }
        )
    elif not (MIN_TEST_SIZE <= float(test_size) <= MAX_TEST_SIZE):
        errors.append(
            {
                "code": "INVALID_HYPERPARAMETER",
                "severity": "error",
                "message": f"test_size must be between {MIN_TEST_SIZE:.2f} and {MAX_TEST_SIZE:.2f}.",
                "column": None,
            }
        )

    if isinstance(n_estimators, bool) or not isinstance(n_estimators, int):
        errors.append(
            {
                "code": "INVALID_HYPERPARAMETER",
                "severity": "error",
                "message": f"n_estimators must be an integer between {MIN_N_ESTIMATORS} and {MAX_N_ESTIMATORS}.",
                "column": None,
            }
        )
    elif not (MIN_N_ESTIMATORS <= n_estimators <= MAX_N_ESTIMATORS):
        errors.append(
            {
                "code": "INVALID_HYPERPARAMETER",
                "severity": "error",
                "message": f"n_estimators must be between {MIN_N_ESTIMATORS} and {MAX_N_ESTIMATORS}.",
                "column": None,
            }
        )

    if isinstance(min_samples_leaf, bool) or not isinstance(min_samples_leaf, int):
        errors.append(
            {
                "code": "INVALID_HYPERPARAMETER",
                "severity": "error",
                "message": (
                    f"min_samples_leaf must be an integer between {MIN_SAMPLES_LEAF_LOWER} "
                    f"and {MIN_SAMPLES_LEAF_UPPER}."
                ),
                "column": None,
            }
        )
    elif not (MIN_SAMPLES_LEAF_LOWER <= min_samples_leaf <= MIN_SAMPLES_LEAF_UPPER):
        errors.append(
            {
                "code": "INVALID_HYPERPARAMETER",
                "severity": "error",
                "message": (
                    f"min_samples_leaf must be between {MIN_SAMPLES_LEAF_LOWER} "
                    f"and {MIN_SAMPLES_LEAF_UPPER}."
                ),
                "column": None,
            }
        )

    if isinstance(random_state, bool) or not isinstance(random_state, int):
        errors.append(
            {
                "code": "INVALID_HYPERPARAMETER",
                "severity": "error",
                "message": f"random_state must be an integer between {MIN_RANDOM_STATE} and {MAX_RANDOM_STATE}.",
                "column": None,
            }
        )
    elif not (MIN_RANDOM_STATE <= random_state <= MAX_RANDOM_STATE):
        errors.append(
            {
                "code": "INVALID_HYPERPARAMETER",
                "severity": "error",
                "message": f"random_state must be between {MIN_RANDOM_STATE} and {MAX_RANDOM_STATE}.",
                "column": None,
            }
        )

    if class_weight not in ALLOWED_CLASS_WEIGHTS:
        errors.append(
            {
                "code": "INVALID_HYPERPARAMETER",
                "severity": "error",
                "message": f"class_weight must be one of {list(ALLOWED_CLASS_WEIGHTS)}.",
                "column": None,
            }
        )

    if errors:
        raise TrainingValidationError(
            {
                "message": "Invalid training hyperparameters.",
                "errors": errors,
                "warnings": [],
            }
        )

    return {
        "test_size": float(test_size),
        "n_estimators": int(n_estimators),
        "min_samples_leaf": int(min_samples_leaf),
        "random_state": int(random_state),
        "class_weight": str(class_weight),
        "n_jobs": 1,
    }


def _extract_feature_kinds(
    validation: dict[str, Any],
    selected_features: list[str],
) -> tuple[list[str], list[str]]:
    """Extract ordered numeric and categorical feature lists from validation output."""
    if "numeric_features" in validation and "categorical_features" in validation:
        numeric_set = set(validation["numeric_features"])
        categorical_set = set(validation["categorical_features"])
        numeric_features = [col for col in selected_features if col in numeric_set]
        categorical_features = [col for col in selected_features if col in categorical_set]
    else:
        schema_by_name = {
            item["name"]: item["kind"]
            for item in validation.get("feature_schema", [])
            if isinstance(item, dict) and "name" in item and "kind" in item
        }
        numeric_features = [col for col in selected_features if schema_by_name.get(col) == "numeric"]
        categorical_features = [col for col in selected_features if schema_by_name.get(col) == "categorical"]

    return numeric_features, categorical_features


def _normalize_features_elementwise(
    df: pd.DataFrame,
    *,
    numeric_features: list[str],
    categorical_features: list[str],
) -> pd.DataFrame:
    """Apply stateless elementwise type normalization without computing split statistics."""
    normalized = df.copy()
    for col in numeric_features:
        series = pd.to_numeric(normalized[col], errors="coerce").astype("float64")
        normalized[col] = series.replace([np.inf, -np.inf], np.nan)

    for col in categorical_features:
        raw_col = normalized[col]
        normalized[col] = pd.Series(
            [np.nan if pd.isna(val) else canonical_label(val) for val in raw_col],
            index=raw_col.index,
            dtype=object,
        )

    return normalized


def _compute_train_feature_schema(
    X_train: pd.DataFrame,
    *,
    selected_features: list[str],
    numeric_features: list[str],
    categorical_features: list[str],
) -> list[dict[str, Any]]:
    """Compute feature schema strictly from the training split."""
    numeric_set = set(numeric_features)
    categorical_set = set(categorical_features)
    schema: list[dict[str, Any]] = []

    for col in selected_features:
        if col in numeric_set:
            non_null = X_train[col].dropna()
            schema.append(
                {
                    "name": col,
                    "kind": "numeric",
                    "min": _finite_float(non_null.min()) if len(non_null) > 0 else None,
                    "max": _finite_float(non_null.max()) if len(non_null) > 0 else None,
                    "median": _finite_float(non_null.median()) if len(non_null) > 0 else None,
                    "categories": None,
                }
            )
        elif col in categorical_set:
            categories = sorted({canonical_label(val) for val in X_train[col].dropna().tolist()})
            schema.append(
                {
                    "name": col,
                    "kind": "categorical",
                    "min": None,
                    "max": None,
                    "median": None,
                    "categories": categories,
                }
            )

    return schema


def _build_training_pipeline(
    *,
    numeric_features: list[str],
    categorical_features: list[str],
    n_estimators: int,
    min_samples_leaf: int,
    class_weight: str,
    random_state: int,
) -> Pipeline:
    """Construct the leakage-safe scikit-learn preprocessing and RandomForest pipeline."""
    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if numeric_features:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        )

    if categorical_features:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            )
        )

    if not transformers:
        raise ValueError("At least one numeric or categorical feature is required for training.")

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    classifier = RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=1,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def _evaluate_on_test_split(
    pipeline: Pipeline,
    *,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate a fitted pipeline strictly on the held-out test split."""
    y_pred = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)
    classes = list(pipeline.named_steps["classifier"].classes_)
    if 1 not in classes:
        raise ValueError("Positive class (1) is missing from fitted classifier classes.")
    pos_idx = classes.index(1)
    y_prob = proba[:, pos_idx]

    accuracy = _finite_float(accuracy_score(y_test, y_pred), decimals=6)
    precision = _finite_float(precision_score(y_test, y_pred, zero_division=0), decimals=6)
    recall = _finite_float(recall_score(y_test, y_pred, zero_division=0), decimals=6)
    f1_val = _finite_float(f1_score(y_test, y_pred, zero_division=0), decimals=6)

    if len(np.unique(y_test)) == 2:
        roc_auc = _finite_float(roc_auc_score(y_test, y_prob), decimals=6)
        roc_auc_note = None if roc_auc is not None else "ROC-AUC is undefined for the held-out test split."
        pr_auc = _finite_float(average_precision_score(y_test, y_prob), decimals=6)
        pr_auc_note = None if pr_auc is not None else "PR-AUC is undefined for the held-out test split."
    else:
        roc_auc = None
        roc_auc_note = "ROC-AUC is undefined because the held-out test split contains fewer than 2 classes."
        pr_auc = None
        pr_auc_note = "PR-AUC is undefined because the held-out test split contains fewer than 2 classes."

    metrics = {
        "accuracy": 0.0 if accuracy is None else accuracy,
        "precision": 0.0 if precision is None else precision,
        "recall": 0.0 if recall is None else recall,
        "f1_score": 0.0 if f1_val is None else f1_val,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "roc_auc_note": roc_auc_note,
        "pr_auc_note": pr_auc_note,
    }

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    confusion_matrix_dict = {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "matrix": [[tn, fp], [fn, tp]],
    }
    return metrics, confusion_matrix_dict


def _assess_shap_compatibility(
    pipeline: Pipeline,
    *,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    selected_features: list[str],
    random_state: int,
    storage_root: Path,
    project_root: Path,
) -> tuple[bool, str | None, int, dict[str, Any] | None]:
    """Check encoded feature count and TreeExplainer compatibility without blocking training."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    sample_count = min(10, len(X_train))
    transformed_probe = preprocessor.transform(X_train.iloc[:sample_count])
    encoded_feature_count = int(transformed_probe.shape[1])

    if encoded_feature_count > MAX_SHAP_ENCODED_FEATURES:
        return (
            False,
            (
                f"Transformed feature count ({encoded_feature_count}) exceeds the Stage 2A "
                f"SHAP compatibility limit of {MAX_SHAP_ENCODED_FEATURES} encoded features."
            ),
            encoded_feature_count,
            None,
        )

    if len(X_train) <= SHAP_BACKGROUND_SIZE:
        X_bg_raw = X_train.copy()
    else:
        try:
            _, X_bg_raw, _, _ = train_test_split(
                X_train,
                y_train,
                test_size=SHAP_BACKGROUND_SIZE,
                stratify=y_train,
                random_state=random_state,
            )
            X_bg_raw = X_bg_raw.copy()
        except ValueError:
            X_bg_raw = X_train.sample(n=SHAP_BACKGROUND_SIZE, random_state=random_state).copy()

    try:
        if shap is None:
            raise RuntimeError(f"SHAP library is unavailable: {_SHAP_IMPORT_ERROR}")

        X_bg_transformed = preprocessor.transform(X_bg_raw)
        explainer = shap.TreeExplainer(
            classifier,
            data=X_bg_transformed,
            feature_perturbation="interventional",
            model_output="probability",
        )
        one_row_transformed = preprocessor.transform(X_train.iloc[:1])
        shap_values = explainer.shap_values(one_row_transformed)
        if shap_values is None:
            raise RuntimeError("SHAP TreeExplainer returned empty values.")
    except Exception as exc:
        safe_reason = sanitize_error_message(
            f"SHAP TreeExplainer compatibility check failed: {exc}",
            storage_root=storage_root,
            project_root=project_root,
        )
        return False, safe_reason, encoded_feature_count, None

    shap_bg_payload = {
        "background_df": X_bg_raw,
        "feature_columns": list(selected_features),
        "encoded_feature_count": encoded_feature_count,
    }
    return True, None, encoded_feature_count, shap_bg_payload


def train_custom_model(
    db_path: Path,
    storage_root: Path,
    *,
    project_root: Path,
    dataset_id: str,
    target_column: str,
    selected_features: list[str],
    positive_label: str | None = None,
    model_name: str | None = None,
    test_size: float = 0.20,
    n_estimators: int = 150,
    min_samples_leaf: int = 2,
    random_state: int = 42,
    class_weight: str = "balanced",
) -> dict[str, Any]:
    """Train, evaluate, SHAP-assess, and atomically persist a custom binary RandomForest model."""
    hyperparameters = _validate_hyperparameters(
        test_size=test_size,
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        class_weight=class_weight,
    )

    dataset_record, df = load_registered_dataset_dataframe(
        db_path,
        storage_root,
        dataset_id,
        project_root=project_root,
    )

    validation = validate_dataset_selection(
        df,
        target_column=target_column,
        selected_features=selected_features,
        positive_label=positive_label,
    )
    if not validation.get("valid", False):
        raise TrainingValidationError(
            {
                "message": "Dataset selection failed validation.",
                "dataset_id": dataset_id,
                "target_column": target_column,
                "errors": validation.get("errors", []),
                "warnings": validation.get("warnings", []),
                "validation": validation,
            }
        )

    resolved_positive_label = str(validation["positive_label"])
    resolved_negative_label = str(validation["negative_label"])
    initial_feature_schema = list(validation.get("feature_schema", []))
    excluded_columns = list(validation.get("excluded_columns", []))
    validation_warnings = [
        {
            "code": str(item.get("code", "VALIDATION_WARNING")),
            "severity": str(item.get("severity", "warning")),
            "message": str(item.get("message", "")),
            "column": item.get("column"),
        }
        for item in validation.get("warnings", [])
        if isinstance(item, dict)
    ]

    numeric_features, categorical_features = _extract_feature_kinds(validation, selected_features)

    model_id = f"mdl_{uuid.uuid4().hex[:12]}"
    raw_model_name = (
        model_name.strip()
        if isinstance(model_name, str) and model_name.strip()
        else f"{dataset_record['name']}_rf"
    )
    resolved_model_name = normalize_resource_name(raw_model_name, fallback="custom_rf")

    create_training_model_record(
        db_path,
        model_id=model_id,
        dataset_id=dataset_id,
        name=resolved_model_name,
        target_column=target_column,
        positive_label=resolved_positive_label,
        negative_label=resolved_negative_label,
        feature_columns=list(selected_features),
        feature_schema=initial_feature_schema,
        excluded_columns=excluded_columns,
        hyperparameters=hyperparameters,
    )

    try:
        if len(numeric_features) + len(categorical_features) != len(selected_features):
            raise ValueError("Selected features contain unsupported feature types.")

        df_clean = df[df[target_column].notna()].copy()
        y = (
            df_clean[target_column].map(canonical_label) == resolved_positive_label
        ).astype(int).to_numpy()
        X_raw = df_clean[selected_features].copy()
        X = _normalize_features_elementwise(
            X_raw,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
        )

        # Stratified train/test split strictly BEFORE any imputation, scaling, or encoding.
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=hyperparameters["test_size"],
            stratify=y,
            random_state=hyperparameters["random_state"],
        )

        # Post-split sanity check: ensure no feature became all-NaN inside X_train.
        for col in selected_features:
            if not X_train[col].notna().any():
                raise ValueError(
                    f"Selected feature '{col}' contains only missing values in the training split."
                )

        pipeline = _build_training_pipeline(
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            n_estimators=hyperparameters["n_estimators"],
            min_samples_leaf=hyperparameters["min_samples_leaf"],
            class_weight=hyperparameters["class_weight"],
            random_state=hyperparameters["random_state"],
        )
        pipeline.fit(X_train, y_train)

        train_feature_schema = _compute_train_feature_schema(
            X_train,
            selected_features=selected_features,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
        )

        metrics, confusion_matrix_dict = _evaluate_on_test_split(
            pipeline,
            X_test=X_test,
            y_test=y_test,
        )

        train_neg = int((y_train == 0).sum())
        train_pos = int((y_train == 1).sum())
        test_neg = int((y_test == 0).sum())
        test_pos = int((y_test == 1).sum())
        test_minority_count = int(min(test_neg, test_pos))

        split_metadata = {
            "total_record_count": int(len(df_clean)),
            "train_record_count": int(len(y_train)),
            "test_record_count": int(len(y_test)),
            "test_size": hyperparameters["test_size"],
            "stratified": True,
            "train_class_distribution": {
                resolved_negative_label: train_neg,
                resolved_positive_label: train_pos,
            },
            "test_class_distribution": {
                resolved_negative_label: test_neg,
                resolved_positive_label: test_pos,
            },
            "test_minority_count": test_minority_count,
        }

        warnings = list(validation_warnings)
        if test_minority_count < STATISTICALLY_LIMITED_MIN_TEST_MINORITY:
            warnings.append(
                {
                    "code": "STATISTICALLY_LIMITED_EVALUATION",
                    "severity": "warning",
                    "message": (
                        f"Held-out test set contains only {test_minority_count} minority-class "
                        "samples (< 10). Evaluation metrics are statistically limited and subject to high variance."
                    ),
                    "column": None,
                }
            )

        train_minority_count = int(min(train_neg, train_pos))
        train_minority_rate = train_minority_count / max(len(y_train), 1)
        if train_minority_rate < SEVERE_IMBALANCE_THRESHOLD:
            warnings.append(
                {
                    "code": "SEVERE_CLASS_IMBALANCE",
                    "severity": "info",
                    "message": (
                        f"Training split exhibits severe class imbalance ({train_minority_rate * 100:.2f}% "
                        "minority class). Accuracy can be misleading under imbalance; inspect PR-AUC, "
                        "recall, and precision carefully."
                    ),
                    "column": None,
                }
            )

        (
            shap_supported,
            shap_unsupported_reason,
            encoded_feature_count,
            shap_bg_payload,
        ) = _assess_shap_compatibility(
            pipeline,
            X_train=X_train,
            y_train=y_train,
            selected_features=selected_features,
            random_state=hyperparameters["random_state"],
            storage_root=storage_root,
            project_root=project_root,
        )

        artifact_rel = f"models/{model_id}/pipeline.joblib"
        eval_rel = f"models/{model_id}/eval.json"
        shap_bg_rel = f"models/{model_id}/shap_bg.joblib" if shap_bg_payload is not None else None

        artifact_abs = resolve_managed_path(storage_root, artifact_rel)
        eval_abs = resolve_managed_path(storage_root, eval_rel)

        artifact_sha256 = atomic_write_joblib(artifact_abs, pipeline)

        eval_payload = _sanitize_json_value(
            {
                "model_id": model_id,
                "dataset_id": dataset_id,
                "algorithm": "RandomForestClassifier",
                "target_column": target_column,
                "positive_label": resolved_positive_label,
                "negative_label": resolved_negative_label,
                "feature_columns": list(selected_features),
                "feature_schema": train_feature_schema,
                "excluded_columns": excluded_columns,
                "hyperparameters": hyperparameters,
                "shap_supported": shap_supported,
                "shap_unsupported_reason": shap_unsupported_reason,
                "encoded_feature_count": encoded_feature_count,
                "metrics": metrics,
                "confusion_matrix": confusion_matrix_dict,
                "split_metadata": split_metadata,
                "warnings": warnings,
            }
        )
        atomic_write_text(eval_abs, json.dumps(eval_payload, indent=2, allow_nan=False))

        if shap_bg_payload is not None and shap_bg_rel is not None:
            shap_bg_abs = resolve_managed_path(storage_root, shap_bg_rel)
            atomic_write_joblib(shap_bg_abs, shap_bg_payload)

        return complete_training_model_record(
            db_path,
            model_id=model_id,
            feature_schema=_sanitize_json_value(train_feature_schema),
            artifact_path=artifact_rel,
            artifact_sha256=artifact_sha256,
            eval_path=eval_rel,
            shap_bg_path=shap_bg_rel,
            shap_supported=shap_supported,
            shap_unsupported_reason=shap_unsupported_reason,
            encoded_feature_count=encoded_feature_count,
            metrics=_sanitize_json_value(metrics),
            confusion_matrix=_sanitize_json_value(confusion_matrix_dict),
            split_metadata=_sanitize_json_value(split_metadata),
            warnings=_sanitize_json_value(warnings),
        )
    except Exception as exc:
        try:
            model_dir = resolve_managed_path(storage_root, f"models/{model_id}")
            shutil.rmtree(model_dir, ignore_errors=True)
        except Exception:
            pass

        safe_msg = sanitize_error_message(
            exc,
            storage_root=storage_root,
            project_root=project_root,
        )
        try:
            fail_training_model_record(db_path, model_id=model_id, error_message=safe_msg)
        except Exception:
            logger.exception("Failed to update model %s failure status in SQLite", model_id)

        raise TrainingExecutionError(model_id=model_id, message=safe_msg) from exc


def _check_artifact_available(
    record: dict[str, Any],
    storage_root: Path,
    *,
    project_root: Path,
) -> bool:
    """Check whether the registered model artifact exists safely without exposing paths."""
    if str(record.get("status")) != "completed":
        return False
    rel_path = record.get("artifact_path")
    if not isinstance(rel_path, str) or not rel_path.strip():
        return False

    try:
        if bool(record.get("is_baseline")):
            resolved_root = project_root.resolve()
            candidate = (resolved_root / rel_path).resolve()
            if not candidate.is_relative_to(resolved_root):
                return False
            return candidate.is_file()

        candidate = resolve_managed_path(storage_root, rel_path)
        return candidate.is_file()
    except Exception:
        return False


def _check_has_shap_background(record: dict[str, Any], storage_root: Path) -> bool:
    """Check whether a custom model has an existing managed SHAP background artifact."""
    if bool(record.get("is_baseline")) or str(record.get("model_id")) == BASELINE_MODEL_ID:
        return False

    shap_bg_rel = record.get("shap_bg_path")
    if not isinstance(shap_bg_rel, str) or not shap_bg_rel.strip():
        return False

    try:
        candidate = resolve_managed_path(storage_root, shap_bg_rel)
        return candidate.is_file()
    except Exception:
        return False


def to_model_summary_payload(
    record: dict[str, Any],
    storage_root: Path,
    *,
    project_root: Path,
) -> dict[str, Any]:
    """Convert a SQLite models row into a ModelSummary response dict without OS paths."""
    is_baseline = bool(record.get("is_baseline"))
    return {
        "model_id": str(record["model_id"]),
        "dataset_id": str(record["dataset_id"]),
        "name": str(record["name"]),
        "version": str(record["version"]),
        "version_num": int(record["version_num"]),
        "is_baseline": is_baseline,
        "storage_scope": "baseline" if is_baseline else "custom",
        "status": str(record["status"]),
        "algorithm": str(record["algorithm"]),
        "target_column": str(record["target_column"]),
        "positive_label": str(record["positive_label"]),
        "negative_label": str(record["negative_label"]),
        "shap_supported": bool(record["shap_supported"]),
        "failure_modes_supported": bool(record["failure_modes_supported"]),
        "artifact_available": _check_artifact_available(
            record,
            storage_root,
            project_root=project_root,
        ),
        "created_at": str(record["created_at"]),
        "completed_at": record.get("completed_at"),
    }


def to_model_detail_payload(
    record: dict[str, Any],
    storage_root: Path,
    *,
    project_root: Path,
) -> dict[str, Any]:
    """Convert a SQLite models row into a ModelDetailResponse dict without OS paths."""
    summary = to_model_summary_payload(
        record,
        storage_root,
        project_root=project_root,
    )
    raw_error = record.get("error_message")
    safe_error = (
        sanitize_error_message(
            raw_error,
            storage_root=storage_root,
            project_root=project_root,
        )
        if raw_error
        else None
    )

    encoded_count = record.get("encoded_feature_count")
    return {
        **summary,
        "feature_columns": _parse_json_field(record.get("feature_columns_json"), default=[]),
        "feature_schema": _parse_json_field(record.get("feature_schema_json"), default=[]),
        "excluded_columns": _parse_json_field(record.get("excluded_columns_json"), default=[]),
        "hyperparameters": _parse_json_field(record.get("hyperparameters_json"), default={}),
        "shap_unsupported_reason": record.get("shap_unsupported_reason"),
        "encoded_feature_count": int(encoded_count) if encoded_count is not None else None,
        "has_shap_background": _check_has_shap_background(record, storage_root),
        "metrics": _parse_json_field(record.get("metrics_json"), default=None),
        "confusion_matrix": _parse_json_field(record.get("confusion_matrix_json"), default=None),
        "split_metadata": _parse_json_field(record.get("split_metadata_json"), default=None),
        "warnings": _parse_json_field(record.get("warnings_json"), default=[]),
        "error_message": safe_error,
    }
