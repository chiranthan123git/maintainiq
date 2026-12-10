"""
FastAPI backend for the Predictive Maintenance System.

Serves the preserved Random Forest pipeline (models/rf_pipeline.joblib), cached
AI4I 2020 dataset analytics, and structured evaluation metrics to the React
frontend.

Endpoints:
    GET  /health      -> API + startup artifact readiness status (200 or 503)
    POST /predict     -> predicted class + probabilities + dataset-range warnings
    GET  /analytics   -> cached descriptive analytics from data/ai4i2020.csv
    GET  /evaluation  -> cached model evaluation metrics, curves & threshold sweep
"""

from __future__ import annotations

import json
import logging
import math
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import sklearn
from fastapi import Body, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import ValidationError

from backend.analytics_service import (
    AnalyticsValidationError,
    generate_active_dataset_analytics,
    resolve_active_analytics_source,
)
from backend.custom_inference import (
    BASELINE_AI4I_FEATURE_MAP,
    FAILURE_MODES_UNSUPPORTED_REASON,
    build_active_context_payload,
    build_overview_payload,
    enrich_baseline_predict_response,
    normalize_baseline_inputs_dict,
    predict_custom_observation,
    validate_dynamic_inputs,
)
from backend.history import (
    HistoryAssociationError,
    HistoryNotFoundError,
    attach_failure_modes_to_record,
    attach_shap_to_record,
    create_prediction_record,
    delete_history_record,
    get_history_detail,
    get_history_filter_options,
    get_history_record_raw,
    list_history_records,
    verify_history_association,
)
from backend.database import (
    ensure_storage_layout,
    init_database,
    resolve_storage_dir,
    sanitize_error_message,
    validate_safe_id,
)
from backend.dataset_service import (
    DatasetNotFoundError,
    DatasetUploadError,
    ingest_and_register_csv,
    inspect_target_distribution,
    load_registered_dataset_dataframe,
    read_bounded_upload_bytes,
    to_dataset_detail_payload,
    to_dataset_summary_payload,
    validate_dataset_selection,
    validate_upload_content_type,
    validate_upload_filename,
)
from backend.failure_modes import FailureModeService
from backend.report_service import generate_prediction_report_pdf
from backend.registry import (
    BASELINE_DATASET_ID,
    BASELINE_MODEL_ID,
    get_app_state,
    get_dataset,
    get_model,
    list_datasets,
    list_models,
    load_registered_model_artifact,
    load_registered_shap_background,
    seed_baseline_registry,
    set_active_model,
)
from backend.schemas import (
    ActivateModelRequest,
    ActivateModelResponse,
    ActiveContextResponse,
    AnalyticsResponse,
    DatasetDetailResponse,
    DatasetInspectionResponse,
    DatasetListResponse,
    DeleteHistoryResponse,
    DynamicPredictRequest,
    EvaluationResponse,
    ExplainResponse,
    FailureModesEvaluationResponse,
    FailureModesResponse,
    GenerateAnalyticsRequest,
    GeneratedAnalyticsResponse,
    HealthResponse,
    HistoryDetailResponse,
    HistoryFilterOptionsResponse,
    HistoryListResponse,
    ModelDetailResponse,
    ModelListResponse,
    OverviewResponse,
    PredictRequest,
    PredictResponse,
    TrainModelRequest,
    ValidateSelectionRequest,
    ValidateSelectionResponse,
)
from backend.services import (
    compute_analytics,
    load_evaluation_summary,
    predict_observation,
)
from backend.training_service import (
    TrainingExecutionError,
    TrainingValidationError,
    to_model_detail_payload,
    to_model_summary_payload,
    train_custom_model,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "rf_pipeline.joblib"
DEFAULT_CSV_PATH = PROJECT_ROOT / "data" / "ai4i2020.csv"
DEFAULT_EVAL_PATH = PROJECT_ROOT / "models" / "evaluation_summary.json"
DEFAULT_FAILURE_MODES_DIR = PROJECT_ROOT / "models" / "failure_modes"

ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://localhost:5174",
    "https://frontend-sooty-five-28.vercel.app",
]


def _sanitize_for_json(value: Any) -> Any:
    """Convert non-finite floats or Exception values inside validation errors to strings."""
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        return {k: _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(item) for item in value]
    if isinstance(value, Exception):
        return str(value)
    return value


def _activate_model_in_state(
    app: FastAPI,
    *,
    db_path: Path,
    storage_root: Path,
    model_id: str,
    persist: bool,
) -> dict[str, Any]:
    """Load, verify, optionally persist, and atomically activate a registered model."""
    safe_model_id = validate_safe_id(model_id, kind="model_id")
    model_row = get_model(db_path, safe_model_id)
    if model_row is None:
        raise KeyError(f"Model '{safe_model_id}' was not found.")
    if str(model_row["status"]) != "completed":
        raise ValueError(
            f"Model '{safe_model_id}' cannot be activated because its status is '{model_row['status']}'."
        )

    dataset_id = str(model_row["dataset_id"])
    dataset_row = get_dataset(db_path, dataset_id)
    if dataset_row is None:
        raise KeyError(f"Dataset '{dataset_id}' for model '{safe_model_id}' was not found.")

    is_baseline = bool(model_row.get("is_baseline"))
    if is_baseline:
        if not bool(getattr(app.state, "model_loaded", False)) or app.state.pipeline is None:
            raise RuntimeError(
                f"Baseline ML model is unavailable: {getattr(app.state, 'model_error', 'not loaded')}"
            )
        new_pipeline = None
        new_explainer = None
        new_explainer_err = getattr(app.state, "explainer_error", None)
    else:
        from backend.explainer import CustomShapExplainerService

        # Load and integrity-check artifacts BEFORE modifying app_state or app.state pointers.
        new_pipeline = load_registered_model_artifact(db_path, storage_root, safe_model_id)
        new_explainer = None
        new_explainer_err = model_row.get("shap_unsupported_reason")
        if bool(model_row.get("shap_supported")):
            try:
                bg_payload = load_registered_shap_background(db_path, storage_root, safe_model_id)
                new_explainer = CustomShapExplainerService(
                    new_pipeline,
                    model_record=model_row,
                    dataset_record=dataset_row,
                    background_df=bg_payload["background_df"],
                )
                new_explainer_err = None
            except Exception as exc:
                logger.exception("Failed to initialize SHAP explainer for custom model %s", safe_model_id)
                new_explainer = None
                new_explainer_err = sanitize_error_message(
                    f"Custom SHAP explainer failed to load: {exc}",
                    storage_root=storage_root,
                    project_root=PROJECT_ROOT,
                )

    state_row = (
        set_active_model(db_path, safe_model_id)
        if persist
        else get_app_state(db_path)
    )

    app.state.active_model_id = safe_model_id
    app.state.active_dataset_id = dataset_id
    app.state.active_model_record = model_row
    app.state.active_dataset_record = dataset_row
    app.state.active_pipeline = new_pipeline
    app.state.active_explainer = new_explainer
    app.state.active_explainer_error = new_explainer_err
    app.state.active_model_error = None
    app.state.active_updated_at = state_row.get("updated_at") if state_row else None

    return build_active_context_payload(
        dataset_record=dataset_row,
        model_record=model_row,
        updated_at=app.state.active_updated_at,
        active_model_error=None,
        shap_loaded=(
            bool(getattr(app.state, "explainer_loaded", False))
            if is_baseline
            else (new_explainer is not None)
        ),
        shap_runtime_error=new_explainer_err,
        failure_modes_loaded=bool(getattr(app.state, "failure_modes_loaded", False)),
    )


def _initialize_app_state(
    app: FastAPI,
    *,
    model_path: Path,
    csv_path: Path,
    eval_path: Path,
    failure_modes_dir: Path,
    storage_dir: Path | None = None,
) -> None:
    """Load ML pipeline, dataset analytics, evaluation JSON, and Stage 2A storage into app.state."""
    app.state.model_path = str(model_path)
    app.state.csv_path = str(csv_path)
    app.state.eval_path = str(eval_path)
    app.state.generated_analytics_cache = {}

    # 1. Preserved Random Forest pipeline
    try:
        if not model_path.exists():
            raise FileNotFoundError(f"Model artifact not found at {model_path}")
        app.state.pipeline = joblib.load(model_path)
        app.state.model_loaded = True
        app.state.model_error = None
    except Exception as exc:
        logger.exception("Failed to load Random Forest pipeline from %s", model_path)
        app.state.pipeline = None
        app.state.model_loaded = False
        app.state.model_error = str(exc)

    # 2. Cached AI4I 2020 dataset analytics
    try:
        if not csv_path.exists():
            raise FileNotFoundError(f"AI4I 2020 dataset not found at {csv_path}")
        app.state.analytics_cache = compute_analytics(csv_path)
        app.state.analytics_loaded = True
        app.state.analytics_error = None
    except Exception as exc:
        logger.exception("Failed to compute cached analytics from %s", csv_path)
        app.state.analytics_cache = None
        app.state.analytics_loaded = False
        app.state.analytics_error = str(exc)

    # 3. Cached structured model evaluation summary
    try:
        if not eval_path.exists():
            raise FileNotFoundError(
                f"Evaluation summary not found at {eval_path}. Run evaluate_models.py to generate it."
            )
        app.state.evaluation_cache = load_evaluation_summary(eval_path)
        app.state.evaluation_loaded = True
        app.state.evaluation_error = None
    except Exception as exc:
        logger.exception("Failed to load evaluation summary from %s", eval_path)
        app.state.evaluation_cache = None
        app.state.evaluation_loaded = False
        app.state.evaluation_error = str(exc)

    # 4. Cached SHAP TreeExplainer service (requires model + background dataset)
    if app.state.model_loaded and app.state.pipeline is not None and csv_path.exists():
        try:
            from backend import explainer as explainer_module

            app.state.explainer = explainer_module.ShapExplainerService(
                app.state.pipeline, csv_path
            )
            app.state.explainer_loaded = True
            app.state.explainer_error = None
            app.state.shap_version = (
                explainer_module.shap.__version__
                if explainer_module.shap is not None
                else None
            )
        except Exception as exc:
            logger.exception("Failed to initialize SHAP TreeExplainer")
            app.state.explainer = None
            app.state.explainer_loaded = False
            app.state.explainer_error = str(exc)
            app.state.shap_version = None
    else:
        app.state.explainer = None
        app.state.explainer_loaded = False
        app.state.explainer_error = (
            app.state.model_error
            if not app.state.model_loaded
            else f"Background dataset unavailable at {csv_path}"
        )
        app.state.shap_version = None

    # 5. Multi-label failure-mode pipelines (HDF, PWF, OSF, TWF, RNF)
    try:
        app.state.failure_modes = FailureModeService(failure_modes_dir)
        app.state.failure_modes_loaded = True
        app.state.failure_modes_count = len(app.state.failure_modes.pipelines)
        app.state.failure_modes_error = None
    except Exception as exc:
        logger.exception("Failed to load multi-label failure-mode models from %s", failure_modes_dir)
        app.state.failure_modes = None
        app.state.failure_modes_loaded = False
        app.state.failure_modes_count = 0
        app.state.failure_modes_error = str(exc)

    # 6. Persistent Stage 2A storage layout, SQLite database & baseline registry
    resolved_storage_root: Path | None = None
    try:
        resolved_storage_root = resolve_storage_dir(storage_dir)
        layout = ensure_storage_layout(resolved_storage_root)
        db_path = layout["db_path"]
        init_database(db_path)
        seed_baseline_registry(
            db_path,
            csv_path=csv_path,
            model_path=model_path,
            eval_path=eval_path,
        )
        app_state_row = get_app_state(db_path)
        app.state.storage_root = resolved_storage_root
        app.state.db_path = db_path
        app.state.storage_ready = True
        app.state.database_ok = True
        app.state.storage_error = None

        target_model_id = (
            str(app_state_row["active_model_id"])
            if app_state_row is not None and app_state_row.get("active_model_id")
            else BASELINE_MODEL_ID
        )
        try:
            _activate_model_in_state(
                app,
                db_path=db_path,
                storage_root=resolved_storage_root,
                model_id=target_model_id,
                persist=False,
            )
        except Exception as active_exc:
            logger.exception("Failed to hydrate persisted active model %s; attempting AI4I fallback", target_model_id)
            safe_active_err = sanitize_error_message(
                active_exc,
                storage_root=resolved_storage_root,
                project_root=PROJECT_ROOT,
            )
            if target_model_id != BASELINE_MODEL_ID and app.state.model_loaded:
                try:
                    _activate_model_in_state(
                        app,
                        db_path=db_path,
                        storage_root=resolved_storage_root,
                        model_id=BASELINE_MODEL_ID,
                        persist=True,
                    )
                    app.state.active_model_error = (
                        f"Previously active model '{target_model_id}' could not be loaded ({safe_active_err}); "
                        "restored the preserved AI4I 2020 baseline fallback."
                    )
                except Exception:
                    app.state.active_dataset_id = BASELINE_DATASET_ID if app.state.model_loaded else None
                    app.state.active_model_id = BASELINE_MODEL_ID if app.state.model_loaded else None
                    app.state.active_model_record = None
                    app.state.active_dataset_record = None
                    app.state.active_pipeline = None
                    app.state.active_explainer = None
                    app.state.active_explainer_error = None
                    app.state.active_model_error = safe_active_err
                    app.state.active_updated_at = None
            else:
                app.state.active_dataset_id = (
                    app_state_row["active_dataset_id"] if app_state_row is not None else None
                )
                app.state.active_model_id = (
                    app_state_row["active_model_id"] if app_state_row is not None else None
                )
                app.state.active_model_record = None
                app.state.active_dataset_record = None
                app.state.active_pipeline = None
                app.state.active_explainer = None
                app.state.active_explainer_error = None
                app.state.active_model_error = safe_active_err
                app.state.active_updated_at = None
    except Exception as exc:
        logger.exception("Failed to initialize Stage 2A persistent storage or SQLite registry")
        app.state.storage_root = resolved_storage_root
        app.state.db_path = None
        app.state.storage_ready = False
        app.state.database_ok = False
        app.state.storage_error = sanitize_error_message(
            exc,
            storage_root=resolved_storage_root,
            project_root=PROJECT_ROOT,
        )
        app.state.active_dataset_id = None
        app.state.active_model_id = None
        app.state.active_model_record = None
        app.state.active_dataset_record = None
        app.state.active_pipeline = None
        app.state.active_explainer = None
        app.state.active_explainer_error = None
        app.state.active_model_error = None
        app.state.active_updated_at = None

    app.state.initialized = True


def create_app(
    *,
    model_path: Path = DEFAULT_MODEL_PATH,
    csv_path: Path = DEFAULT_CSV_PATH,
    eval_path: Path = DEFAULT_EVAL_PATH,
    failure_modes_dir: Path = DEFAULT_FAILURE_MODES_DIR,
    storage_dir: Path | None = None,
) -> FastAPI:
    """Application factory supporting isolated path overrides in tests."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        _initialize_app_state(
            application,
            model_path=model_path,
            csv_path=csv_path,
            eval_path=eval_path,
            failure_modes_dir=failure_modes_dir,
            storage_dir=storage_dir,
        )
        yield

    application = FastAPI(
        title="Predictive Maintenance System API",
        version="1.1.0",
        description="FastAPI backend wrapping the trained Random Forest pipeline.",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Disposition", "X-Report-ID"],
    )

    def _ensure_initialized() -> None:
        if not getattr(application.state, "initialized", False):
            _initialize_app_state(
                application,
                model_path=model_path,
                csv_path=csv_path,
                eval_path=eval_path,
                failure_modes_dir=failure_modes_dir,
                storage_dir=storage_dir,
            )

    def _require_storage() -> tuple[Path, Path]:
        _ensure_initialized()
        storage_root = getattr(application.state, "storage_root", None)
        db_path = getattr(application.state, "db_path", None)
        if (
            not getattr(application.state, "storage_ready", False)
            or not getattr(application.state, "database_ok", False)
            or storage_root is None
            or db_path is None
        ):
            storage_err = getattr(application.state, "storage_error", None) or "Storage is not initialized."
            raise HTTPException(
                status_code=503,
                detail=f"Persistent storage unavailable: {storage_err}",
            )
        return storage_root, db_path

    def _validate_id_or_400(identifier: str, kind: str) -> str:
        try:
            return validate_safe_id(identifier, kind=kind)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _active_identity_info() -> tuple[str, str, bool, bool, bool]:
        model_rec = getattr(application.state, "active_model_record", None)
        if model_rec is None:
            is_base = True
            return (
                BASELINE_MODEL_ID,
                "v1.0-baseline",
                True,
                bool(getattr(application.state, "explainer_loaded", False)),
                bool(getattr(application.state, "failure_modes_loaded", False)),
            )
        is_base = bool(model_rec.get("is_baseline"))
        shap_ok = (
            bool(getattr(application.state, "explainer_loaded", False))
            if is_base
            else (
                bool(model_rec.get("shap_supported"))
                and getattr(application.state, "active_explainer", None) is not None
            )
        )
        fm_ok = is_base and bool(getattr(application.state, "failure_modes_loaded", False))
        return (
            str(model_rec["model_id"]),
            str(model_rec["version"]),
            is_base,
            shap_ok,
            fm_ok,
        )

    def _persist_prediction_safely(response: PredictResponse) -> PredictResponse:
        storage_root = getattr(application.state, "storage_root", None)
        db_path = getattr(application.state, "db_path", None)
        if (
            not getattr(application.state, "storage_ready", False)
            or not getattr(application.state, "database_ok", False)
            or db_path is None
        ):
            err_msg = sanitize_error_message(
                getattr(application.state, "storage_error", None)
                or "Persistent history storage is unavailable.",
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            return response.model_copy(
                update={
                    "prediction_id": None,
                    "history_saved": False,
                    "history_error": err_msg,
                }
            )

        _, _, _, shap_ok, fm_ok = _active_identity_info()
        try:
            pred_id = create_prediction_record(
                db_path,
                response=response,
                model_record=getattr(application.state, "active_model_record", None),
                dataset_record=getattr(application.state, "active_dataset_record", None),
                shap_supported=shap_ok,
                failure_modes_supported=fm_ok,
            )
            return response.model_copy(
                update={
                    "prediction_id": pred_id,
                    "history_saved": True,
                    "history_error": None,
                }
            )
        except Exception as exc:
            logger.exception("Prediction succeeded, but failed to persist history record")
            safe_err = sanitize_error_message(
                f"Prediction succeeded, but saving to history failed: {exc}",
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            return response.model_copy(
                update={
                    "prediction_id": None,
                    "history_saved": False,
                    "history_error": safe_err,
                }
            )

    def _verify_record_association(
        safe_prediction_id: str,
        *,
        candidate_inputs: dict[str, Any],
        expected_threshold: float | None,
        require_baseline: bool,
    ) -> dict[str, Any]:
        storage_root, db_path = _require_storage()
        record = get_history_record_raw(db_path, safe_prediction_id)
        if record is None:
            raise HTTPException(
                status_code=404,
                detail=f"Prediction record '{safe_prediction_id}' was not found.",
            )
        active_model_id, active_model_version, _, _, _ = _active_identity_info()
        try:
            verify_history_association(
                record,
                active_model_id=active_model_id,
                active_model_version=active_model_version,
                candidate_inputs=candidate_inputs,
                expected_threshold=expected_threshold,
                require_baseline=require_baseline,
            )
        except HistoryAssociationError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=422, detail=safe_detail) from exc
        return record

    def _compute_baseline_shap(parsed: PredictRequest) -> ExplainResponse:
        return application.state.explainer.explain(parsed)

    def _compute_custom_shap(raw_inputs: dict[str, Any], threshold: float) -> ExplainResponse:
        active_explainer = getattr(application.state, "active_explainer", None)
        return active_explainer.explain(raw_inputs=raw_inputs, threshold=threshold)

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        sanitized_errors = _sanitize_for_json(exc.errors())
        return JSONResponse(status_code=422, content={"detail": sanitized_errors})

    @application.get(
        "/health",
        response_model=HealthResponse,
        responses={503: {"model": HealthResponse}},
    )
    async def health() -> JSONResponse:
        """Confirm API readiness and startup artifact status."""
        _ensure_initialized()
        model_loaded = bool(application.state.model_loaded)
        payload = HealthResponse(
            status="ok" if model_loaded else "error",
            model_loaded=model_loaded,
            model_path=application.state.model_path,
            model_error=application.state.model_error,
            analytics_loaded=bool(application.state.analytics_loaded),
            analytics_error=application.state.analytics_error,
            evaluation_loaded=bool(application.state.evaluation_loaded),
            evaluation_error=application.state.evaluation_error,
            explainer_loaded=bool(application.state.explainer_loaded),
            explainer_error=application.state.explainer_error,
            failure_modes_loaded=bool(application.state.failure_modes_loaded),
            failure_modes_count=int(application.state.failure_modes_count),
            failure_modes_error=application.state.failure_modes_error,
            scikit_learn_version=sklearn.__version__,
            shap_version=application.state.shap_version,
            storage_ready=bool(getattr(application.state, "storage_ready", False)),
            database_ok=bool(getattr(application.state, "database_ok", False)),
            storage_error=getattr(application.state, "storage_error", None),
            active_dataset_id=getattr(application.state, "active_dataset_id", None),
            active_model_id=getattr(application.state, "active_model_id", None),
        )
        return JSONResponse(
            status_code=200 if model_loaded else 503,
            content=payload.model_dump(),
        )

    def _active_model_is_baseline() -> bool:
        record = getattr(application.state, "active_model_record", None)
        if record is None:
            return True
        return bool(record.get("is_baseline"))

    def _build_current_active_context() -> dict[str, Any]:
        storage_root, db_path = _require_storage()
        model_record = getattr(application.state, "active_model_record", None)
        dataset_record = getattr(application.state, "active_dataset_record", None)
        if model_record is None or dataset_record is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    getattr(application.state, "active_model_error", None)
                    or getattr(application.state, "model_error", None)
                    or "No active ML model is loaded."
                ),
            )
        is_baseline = bool(model_record.get("is_baseline"))
        shap_loaded = (
            bool(getattr(application.state, "explainer_loaded", False))
            if is_baseline
            else (getattr(application.state, "active_explainer", None) is not None)
        )
        shap_err = (
            getattr(application.state, "explainer_error", None)
            if is_baseline
            else getattr(application.state, "active_explainer_error", None)
        )
        return build_active_context_payload(
            dataset_record=dataset_record,
            model_record=model_record,
            updated_at=getattr(application.state, "active_updated_at", None),
            active_model_error=getattr(application.state, "active_model_error", None),
            shap_loaded=shap_loaded,
            shap_runtime_error=shap_err,
            failure_modes_loaded=bool(getattr(application.state, "failure_modes_loaded", False)),
        )

    async def _read_json_dict(raw_request: Request) -> dict[str, Any]:
        try:
            body = await raw_request.json()
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail=[{"msg": "Request body must be valid JSON.", "type": "json_invalid"}],
            ) from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=422,
                detail=[{"msg": "Request body must be a JSON object.", "type": "dict_type"}],
            )
        return body

    @application.get("/active-model", response_model=ActiveContextResponse)
    async def active_model_context() -> dict[str, Any]:
        """Return active dataset/model metadata, feature_schema, and capability flags."""
        _ensure_initialized()
        return _build_current_active_context()

    @application.get("/overview", response_model=OverviewResponse)
    async def active_overview() -> dict[str, Any]:
        """Return Overview KPIs, class distribution, held-out metrics, and confusion matrix."""
        _ensure_initialized()
        _require_storage()
        model_record = getattr(application.state, "active_model_record", None)
        dataset_record = getattr(application.state, "active_dataset_record", None)
        if model_record is None or dataset_record is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    getattr(application.state, "active_model_error", None)
                    or getattr(application.state, "model_error", None)
                    or "No active ML model is loaded."
                ),
            )
        is_baseline = bool(model_record.get("is_baseline"))
        shap_loaded = (
            bool(getattr(application.state, "explainer_loaded", False))
            if is_baseline
            else (getattr(application.state, "active_explainer", None) is not None)
        )
        shap_err = (
            getattr(application.state, "explainer_error", None)
            if is_baseline
            else getattr(application.state, "active_explainer_error", None)
        )
        return build_overview_payload(
            dataset_record=dataset_record,
            model_record=model_record,
            shap_loaded=shap_loaded,
            shap_runtime_error=shap_err,
            failure_modes_loaded=bool(getattr(application.state, "failure_modes_loaded", False)),
        )

    @application.post("/predict", response_model=PredictResponse)
    async def predict(raw_request: Request) -> PredictResponse | JSONResponse:
        """Predict failure/positive probability using the currently active baseline or custom model."""
        _ensure_initialized()
        body = await _read_json_dict(raw_request)

        if _active_model_is_baseline():
            if not application.state.model_loaded or application.state.pipeline is None:
                raise HTTPException(
                    status_code=503,
                    detail=f"ML model is not loaded: {application.state.model_error}",
                )

            try:
                if "inputs" in body:
                    dyn_req = DynamicPredictRequest.model_validate(body)
                    mapped = normalize_baseline_inputs_dict(dyn_req.inputs)
                    mapped["threshold"] = dyn_req.threshold
                    parsed = PredictRequest.model_validate(mapped)
                else:
                    parsed = PredictRequest.model_validate(body)
            except ValidationError as exc:
                return JSONResponse(
                    status_code=422,
                    content={"detail": _sanitize_for_json(exc.errors())},
                )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

            try:
                base_resp = predict_observation(application.state.pipeline, parsed)
                baseline_inputs = {
                    col: getattr(parsed, attr) for col, attr in BASELINE_AI4I_FEATURE_MAP
                }
                enriched = enrich_baseline_predict_response(base_resp, baseline_inputs)
            except Exception as exc:
                logger.exception("Unexpected model inference failure")
                raise HTTPException(
                    status_code=500,
                    detail="Internal model inference error.",
                ) from exc
            return _persist_prediction_safely(enriched)

        # Active model is custom
        if "inputs" not in body:
            model_rec = application.state.active_model_record
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Active model '{model_rec['name']}' ({model_rec['version']}) uses a custom "
                    "dataset schema, not the AI4I baseline. Submit feature values inside 'inputs'."
                ),
            )

        try:
            dyn_req = DynamicPredictRequest.model_validate(body)
        except ValidationError as exc:
            return JSONResponse(
                status_code=422,
                content={"detail": _sanitize_for_json(exc.errors())},
            )

        active_pipeline = getattr(application.state, "active_pipeline", None)
        model_rec = getattr(application.state, "active_model_record", None)
        dataset_rec = getattr(application.state, "active_dataset_record", None)
        if active_pipeline is None or model_rec is None or dataset_rec is None:
            raise HTTPException(
                status_code=503,
                detail="Active custom ML pipeline is not loaded.",
            )

        try:
            custom_resp = predict_custom_observation(
                active_pipeline,
                model_record=model_rec,
                dataset_record=dataset_rec,
                raw_inputs=dyn_req.inputs,
                threshold=dyn_req.threshold,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Unexpected custom model inference failure")
            raise HTTPException(
                status_code=500,
                detail="Internal model inference error.",
            ) from exc
        return _persist_prediction_safely(custom_resp)

    @application.post("/explain", response_model=ExplainResponse)
    async def explain(
        raw_request: Request,
        prediction_id: str | None = Query(default=None),
    ) -> ExplainResponse | JSONResponse:
        """Compute SHAP feature contributions for the active model, optionally attaching to history."""
        _ensure_initialized()
        safe_prediction_id = (
            _validate_id_or_400(prediction_id, "prediction_id")
            if prediction_id is not None
            else None
        )
        body = await _read_json_dict(raw_request)

        if _active_model_is_baseline():
            if not application.state.model_loaded or application.state.pipeline is None:
                raise HTTPException(
                    status_code=503,
                    detail=f"ML model is not loaded: {application.state.model_error}",
                )
            if not application.state.explainer_loaded or application.state.explainer is None:
                raise HTTPException(
                    status_code=503,
                    detail=f"SHAP explainer is unavailable: {application.state.explainer_error}",
                )

            try:
                if "inputs" in body:
                    dyn_req = DynamicPredictRequest.model_validate(body)
                    mapped = normalize_baseline_inputs_dict(dyn_req.inputs)
                    mapped["threshold"] = dyn_req.threshold
                    parsed = PredictRequest.model_validate(mapped)
                else:
                    parsed = PredictRequest.model_validate(body)
            except ValidationError as exc:
                return JSONResponse(
                    status_code=422,
                    content={"detail": _sanitize_for_json(exc.errors())},
                )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

            if safe_prediction_id is not None:
                candidate_inputs = {
                    col: getattr(parsed, attr) for col, attr in BASELINE_AI4I_FEATURE_MAP
                }
                _verify_record_association(
                    safe_prediction_id,
                    candidate_inputs=candidate_inputs,
                    expected_threshold=float(parsed.threshold),
                    require_baseline=False,
                )

            try:
                expl_resp = _compute_baseline_shap(parsed)
            except Exception as exc:
                logger.exception("SHAP explanation computation failed")
                raise HTTPException(
                    status_code=500,
                    detail=f"SHAP explanation computation failed: {exc}",
                ) from exc

            if safe_prediction_id is None:
                return expl_resp

            storage_root = getattr(application.state, "storage_root", None)
            db_path = getattr(application.state, "db_path", None)
            try:
                return attach_shap_to_record(
                    db_path,
                    prediction_id=safe_prediction_id,
                    explain_response=expl_resp,
                )
            except Exception as exc:
                logger.exception("SHAP computed, but attachment to %s failed", safe_prediction_id)
                safe_err = sanitize_error_message(
                    f"SHAP explanation succeeded, but attaching to history failed: {exc}",
                    storage_root=storage_root,
                    project_root=PROJECT_ROOT,
                )
                return expl_resp.model_copy(
                    update={
                        "prediction_id": safe_prediction_id,
                        "history_attached": False,
                        "history_error": safe_err,
                    }
                )

        # Active model is custom
        model_rec = getattr(application.state, "active_model_record", None)
        active_explainer = getattr(application.state, "active_explainer", None)
        if model_rec is None:
            raise HTTPException(status_code=503, detail="Active custom model metadata unavailable.")
        if not bool(model_rec.get("shap_supported")) or active_explainer is None:
            reason = (
                getattr(application.state, "active_explainer_error", None)
                or model_rec.get("shap_unsupported_reason")
                or "SHAP explanations are unsupported for the active custom model."
            )
            raise HTTPException(status_code=409, detail=reason)

        if "inputs" not in body:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Active model '{model_rec['name']}' ({model_rec['version']}) uses a custom "
                    "dataset schema. Submit feature values inside 'inputs'."
                ),
            )

        try:
            dyn_req = DynamicPredictRequest.model_validate(body)
        except ValidationError as exc:
            return JSONResponse(
                status_code=422,
                content={"detail": _sanitize_for_json(exc.errors())},
            )

        feature_schema = json.loads(model_rec.get("feature_schema_json") or "[]")
        try:
            validated_inputs, _, _, _, _ = validate_dynamic_inputs(dyn_req.inputs, feature_schema)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        if safe_prediction_id is not None:
            _verify_record_association(
                safe_prediction_id,
                candidate_inputs=validated_inputs,
                expected_threshold=float(dyn_req.threshold),
                require_baseline=False,
            )

        try:
            expl_resp = _compute_custom_shap(validated_inputs, float(dyn_req.threshold))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            storage_root = getattr(application.state, "storage_root", None)
            safe_detail = sanitize_error_message(
                f"SHAP explanation computation failed: {exc}",
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            logger.exception("Custom SHAP explanation computation failed")
            raise HTTPException(status_code=500, detail=safe_detail) from exc

        if safe_prediction_id is None:
            return expl_resp

        storage_root = getattr(application.state, "storage_root", None)
        db_path = getattr(application.state, "db_path", None)
        try:
            return attach_shap_to_record(
                db_path,
                prediction_id=safe_prediction_id,
                explain_response=expl_resp,
            )
        except Exception as exc:
            logger.exception("Custom SHAP computed, but attachment to %s failed", safe_prediction_id)
            safe_err = sanitize_error_message(
                f"SHAP explanation succeeded, but attaching to history failed: {exc}",
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            return expl_resp.model_copy(
                update={
                    "prediction_id": safe_prediction_id,
                    "history_attached": False,
                    "history_error": safe_err,
                }
            )

    @application.post("/predict-failure-modes", response_model=FailureModesResponse)
    async def predict_failure_modes(
        request: PredictRequest,
        prediction_id: str | None = Query(default=None),
    ) -> FailureModesResponse:
        """Predict independent probabilities for TWF, HDF, PWF, OSF, and RNF (AI4I baseline only)."""
        _ensure_initialized()
        safe_prediction_id = (
            _validate_id_or_400(prediction_id, "prediction_id")
            if prediction_id is not None
            else None
        )
        if not _active_model_is_baseline():
            raise HTTPException(status_code=409, detail=FAILURE_MODES_UNSUPPORTED_REASON)

        if (
            not application.state.failure_modes_loaded
            or application.state.failure_modes is None
        ):
            raise HTTPException(
                status_code=503,
                detail=(
                    "Failure-mode prediction models are unavailable: "
                    f"{application.state.failure_modes_error}"
                ),
            )

        if safe_prediction_id is not None:
            candidate_inputs = {
                col: getattr(request, attr) for col, attr in BASELINE_AI4I_FEATURE_MAP
            }
            _verify_record_association(
                safe_prediction_id,
                candidate_inputs=candidate_inputs,
                expected_threshold=None,
                require_baseline=True,
            )

        try:
            fm_resp = application.state.failure_modes.predict(request)
        except Exception as exc:
            logger.exception("Failure-mode inference failed")
            raise HTTPException(
                status_code=500,
                detail=f"Failure-mode inference failed: {exc}",
            ) from exc

        if safe_prediction_id is None:
            return fm_resp

        storage_root = getattr(application.state, "storage_root", None)
        db_path = getattr(application.state, "db_path", None)
        try:
            return attach_failure_modes_to_record(
                db_path,
                prediction_id=safe_prediction_id,
                failure_modes_response=fm_resp,
            )
        except Exception as exc:
            logger.exception("Failure-mode analysis succeeded, but attachment to %s failed", safe_prediction_id)
            safe_err = sanitize_error_message(
                f"Failure-mode analysis succeeded, but attaching to history failed: {exc}",
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            return fm_resp.model_copy(
                update={
                    "prediction_id": safe_prediction_id,
                    "history_attached": False,
                    "history_error": safe_err,
                }
            )

    @application.get(
        "/failure-modes/evaluation",
        response_model=FailureModesEvaluationResponse,
    )
    async def failure_modes_evaluation() -> dict[str, Any]:
        """Return cached evaluation comparison for all five failure-mode classifiers."""
        _ensure_initialized()
        if (
            not application.state.failure_modes_loaded
            or application.state.failure_modes is None
        ):
            raise HTTPException(
                status_code=503,
                detail=(
                    "Failure-mode evaluation metadata unavailable: "
                    f"{application.state.failure_modes_error}"
                ),
            )
        return application.state.failure_modes.evaluation

    @application.get("/analytics", response_model=AnalyticsResponse)
    async def analytics() -> dict[str, Any]:
        """Return cached descriptive analytics from the AI4I 2020 dataset."""
        _ensure_initialized()
        if not application.state.analytics_loaded or application.state.analytics_cache is None:
            status = 404 if not Path(application.state.csv_path).exists() else 503
            raise HTTPException(
                status_code=status,
                detail=f"Dataset analytics unavailable: {application.state.analytics_error}",
            )
        return application.state.analytics_cache

    @application.post("/analytics/generate", response_model=GeneratedAnalyticsResponse)
    async def analytics_generate(
        request: GenerateAnalyticsRequest = Body(default_factory=GenerateAnalyticsRequest),
    ) -> dict[str, Any]:
        """Compute active dataset analytics on demand, cached by (dataset_id, model_id, sha256)."""
        storage_root, _db_path = _require_storage()
        force_refresh = bool(request.force_refresh)
        model_rec = getattr(application.state, "active_model_record", None)
        dataset_rec = getattr(application.state, "active_dataset_record", None)
        if model_rec is None or dataset_rec is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    getattr(application.state, "active_model_error", None)
                    or getattr(application.state, "model_error", None)
                    or "No active dataset/model context is loaded."
                ),
            )

        csv_override = Path(getattr(application.state, "csv_path", DEFAULT_CSV_PATH))
        try:
            resolved_csv, live_sha256 = resolve_active_analytics_source(
                dataset_record=dataset_rec,
                storage_root=storage_root,
                csv_path=csv_override,
            )
        except FileNotFoundError as exc:
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=404, detail=safe_detail) from exc
        except ValueError as exc:
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=400, detail=safe_detail) from exc

        cache: dict[tuple[str, str, str], dict[str, Any]] = getattr(
            application.state, "generated_analytics_cache", {}
        )
        cache_key = (
            str(dataset_rec["dataset_id"]),
            str(model_rec["model_id"]),
            live_sha256,
        )
        if not force_refresh and cache_key in cache:
            return {**cache[cache_key], "cached": True}

        try:
            payload = generate_active_dataset_analytics(
                dataset_record=dataset_rec,
                model_record=model_rec,
                resolved_csv_path=resolved_csv,
                live_sha256=live_sha256,
            )
        except AnalyticsValidationError as exc:
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=exc.status_code, detail=safe_detail) from exc
        except Exception as exc:
            logger.exception("On-demand analytics generation failed")
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=500, detail=safe_detail) from exc

        if len(cache) >= 16:
            oldest_key = next(iter(cache))
            cache.pop(oldest_key, None)
        cache[cache_key] = payload
        application.state.generated_analytics_cache = cache
        return {**payload, "cached": False}

    @application.get("/evaluation", response_model=EvaluationResponse)
    async def evaluation() -> dict[str, Any]:
        """Return cached model evaluation metrics, curves, and threshold sweep."""
        _ensure_initialized()
        if not application.state.evaluation_loaded or application.state.evaluation_cache is None:
            raise HTTPException(
                status_code=503,
                detail=f"Model evaluation summary unavailable: {application.state.evaluation_error}",
            )
        return application.state.evaluation_cache

    # -----------------------------------------------------------------------
    # Stage 3 — Persistent Prediction History Endpoints
    # -----------------------------------------------------------------------

    @application.get("/history", response_model=HistoryListResponse)
    async def history_list(
        limit: int = Query(default=20, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        q: str | None = Query(default=None, max_length=120),
        predicted_class: Literal["Normal", "Failure"] | None = Query(default=None),
        prediction_type: Literal["baseline_ai4i", "custom_binary"] | None = Query(default=None),
        input_status: Literal["nominal", "out_of_distribution", "physically_inconsistent"] | None = Query(default=None),
        model_id: str | None = Query(default=None),
        dataset_id: str | None = Query(default=None),
        has_shap: bool | None = Query(default=None),
        has_failure_modes: bool | None = Query(default=None),
    ) -> dict[str, Any]:
        """List saved prediction history with pagination, search, and filters."""
        storage_root, db_path = _require_storage()
        safe_model_id = _validate_id_or_400(model_id, "model_id") if model_id is not None else None
        safe_dataset_id = _validate_id_or_400(dataset_id, "dataset_id") if dataset_id is not None else None
        try:
            return list_history_records(
                db_path,
                limit=limit,
                offset=offset,
                q=q,
                predicted_class=predicted_class,
                prediction_type=prediction_type,
                input_status=input_status,
                model_id=safe_model_id,
                dataset_id=safe_dataset_id,
                has_shap=has_shap,
                has_failure_modes=has_failure_modes,
            )
        except Exception as exc:
            logger.exception("Failed to list prediction history")
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=500, detail=safe_detail) from exc

    @application.get("/history/filters", response_model=HistoryFilterOptionsResponse)
    async def history_filters() -> dict[str, Any]:
        """Return distinct historical model and dataset identities for filter controls."""
        storage_root, db_path = _require_storage()
        try:
            return get_history_filter_options(db_path)
        except Exception as exc:
            logger.exception("Failed to query prediction history filter options")
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=500, detail=safe_detail) from exc

    @application.get("/history/{prediction_id}", response_model=HistoryDetailResponse)
    async def history_detail(prediction_id: str) -> dict[str, Any]:
        """Retrieve a complete immutable prediction snapshot without model recalculation."""
        storage_root, db_path = _require_storage()
        safe_prediction_id = _validate_id_or_400(prediction_id, "prediction_id")
        try:
            detail = get_history_detail(
                db_path,
                storage_root,
                prediction_id=safe_prediction_id,
                active_model_id=getattr(application.state, "active_model_id", None),
                baseline_model_loaded=bool(getattr(application.state, "model_loaded", False)),
            )
            if detail is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Prediction record '{safe_prediction_id}' was not found.",
                )
            return detail
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Failed to read prediction history detail %s", safe_prediction_id)
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=500, detail=safe_detail) from exc

    @application.get("/history/{prediction_id}/report")
    async def history_download_report(prediction_id: str) -> Response:
        """Generate and stream an in-memory PDF report from a saved prediction snapshot."""
        storage_root, db_path = _require_storage()
        safe_prediction_id = _validate_id_or_400(prediction_id, "prediction_id")
        try:
            detail = get_history_detail(
                db_path,
                storage_root,
                prediction_id=safe_prediction_id,
                active_model_id=getattr(application.state, "active_model_id", None),
                baseline_model_loaded=bool(getattr(application.state, "model_loaded", False)),
            )
            if detail is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Prediction record '{safe_prediction_id}' was not found.",
                )
            report_id, pdf_bytes = generate_prediction_report_pdf(detail)
            filename = f"prediction_report_{safe_prediction_id}.pdf"
            return Response(
                content=pdf_bytes,
                media_type="application/pdf",
                headers={
                    "Content-Disposition": f'attachment; filename="{filename}"',
                    "X-Report-ID": report_id,
                    "Cache-Control": "no-store",
                },
            )
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Failed to generate PDF report for %s", safe_prediction_id)
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(
                status_code=500,
                detail=f"PDF report generation failed: {safe_detail}",
            ) from exc

    @application.delete("/history/{prediction_id}", response_model=DeleteHistoryResponse)
    async def history_delete(prediction_id: str) -> dict[str, Any]:
        """Delete a single prediction history record and its associated analyses."""
        storage_root, db_path = _require_storage()
        safe_prediction_id = _validate_id_or_400(prediction_id, "prediction_id")
        try:
            deleted = delete_history_record(db_path, safe_prediction_id)
            if not deleted:
                raise HTTPException(
                    status_code=404,
                    detail=f"Prediction record '{safe_prediction_id}' was not found.",
                )
            return {
                "deleted": True,
                "prediction_id": safe_prediction_id,
                "message": f"Deleted prediction record '{safe_prediction_id}'.",
            }
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Failed to delete prediction history %s", safe_prediction_id)
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=500, detail=safe_detail) from exc

    @application.post("/history/{prediction_id}/shap", response_model=ExplainResponse)
    async def history_attach_shap(prediction_id: str) -> ExplainResponse:
        """Compute and attach server-side SHAP explanation to an existing history record."""
        storage_root, db_path = _require_storage()
        safe_prediction_id = _validate_id_or_400(prediction_id, "prediction_id")
        record = get_history_record_raw(db_path, safe_prediction_id)
        if record is None:
            raise HTTPException(
                status_code=404,
                detail=f"Prediction record '{safe_prediction_id}' was not found.",
            )

        stored_inputs = json.loads(record.get("inputs_json") or "{}")
        stored_threshold = float(record["classification_threshold"])
        _verify_record_association(
            safe_prediction_id,
            candidate_inputs=stored_inputs,
            expected_threshold=stored_threshold,
            require_baseline=False,
        )

        if _active_model_is_baseline():
            if not application.state.model_loaded or application.state.pipeline is None:
                raise HTTPException(
                    status_code=503,
                    detail=f"ML model is not loaded: {application.state.model_error}",
                )
            if not application.state.explainer_loaded or application.state.explainer is None:
                raise HTTPException(
                    status_code=503,
                    detail=f"SHAP explainer is unavailable: {application.state.explainer_error}",
                )
            mapped = normalize_baseline_inputs_dict(stored_inputs)
            mapped["threshold"] = stored_threshold
            parsed = PredictRequest.model_validate(mapped)
            try:
                expl_resp = _compute_baseline_shap(parsed)
            except Exception as exc:
                logger.exception("SHAP computation failed for history %s", safe_prediction_id)
                raise HTTPException(
                    status_code=500,
                    detail=f"SHAP explanation computation failed: {exc}",
                ) from exc
        else:
            model_rec = getattr(application.state, "active_model_record", None)
            active_explainer = getattr(application.state, "active_explainer", None)
            if model_rec is None:
                raise HTTPException(status_code=503, detail="Active custom model metadata unavailable.")
            if not bool(model_rec.get("shap_supported")) or active_explainer is None:
                reason = (
                    getattr(application.state, "active_explainer_error", None)
                    or model_rec.get("shap_unsupported_reason")
                    or "SHAP explanations are unsupported for the active custom model."
                )
                raise HTTPException(status_code=409, detail=reason)
            try:
                expl_resp = _compute_custom_shap(stored_inputs, stored_threshold)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            except Exception as exc:
                safe_detail = sanitize_error_message(
                    f"SHAP explanation computation failed: {exc}",
                    storage_root=storage_root,
                    project_root=PROJECT_ROOT,
                )
                logger.exception("Custom SHAP computation failed for history %s", safe_prediction_id)
                raise HTTPException(status_code=500, detail=safe_detail) from exc

        try:
            return attach_shap_to_record(
                db_path,
                prediction_id=safe_prediction_id,
                explain_response=expl_resp,
            )
        except HistoryNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Failed persisting SHAP to history %s", safe_prediction_id)
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=500, detail=safe_detail) from exc

    @application.post("/history/{prediction_id}/failure-modes", response_model=FailureModesResponse)
    async def history_attach_failure_modes(prediction_id: str) -> FailureModesResponse:
        """Compute and attach server-side AI4I failure-mode analysis to a history record."""
        storage_root, db_path = _require_storage()
        safe_prediction_id = _validate_id_or_400(prediction_id, "prediction_id")
        record = get_history_record_raw(db_path, safe_prediction_id)
        if record is None:
            raise HTTPException(
                status_code=404,
                detail=f"Prediction record '{safe_prediction_id}' was not found.",
            )

        if not _active_model_is_baseline():
            raise HTTPException(status_code=409, detail=FAILURE_MODES_UNSUPPORTED_REASON)

        if (
            not application.state.failure_modes_loaded
            or application.state.failure_modes is None
        ):
            raise HTTPException(
                status_code=503,
                detail=(
                    "Failure-mode prediction models are unavailable: "
                    f"{application.state.failure_modes_error}"
                ),
            )

        stored_inputs = json.loads(record.get("inputs_json") or "{}")
        _verify_record_association(
            safe_prediction_id,
            candidate_inputs=stored_inputs,
            expected_threshold=None,
            require_baseline=True,
        )

        mapped = normalize_baseline_inputs_dict(stored_inputs)
        mapped["threshold"] = float(record["classification_threshold"])
        parsed = PredictRequest.model_validate(mapped)
        try:
            fm_resp = application.state.failure_modes.predict(parsed)
        except Exception as exc:
            logger.exception("Failure-mode inference failed for history %s", safe_prediction_id)
            raise HTTPException(
                status_code=500,
                detail=f"Failure-mode inference failed: {exc}",
            ) from exc

        try:
            return attach_failure_modes_to_record(
                db_path,
                prediction_id=safe_prediction_id,
                failure_modes_response=fm_resp,
            )
        except HistoryNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Failed persisting failure-modes to history %s", safe_prediction_id)
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=500, detail=safe_detail) from exc

    # -----------------------------------------------------------------------
    # Stage 2A — Custom Dataset Lab, Training & Model Registry Endpoints
    # -----------------------------------------------------------------------

    @application.post(
        "/custom-lab/upload",
        status_code=201,
        response_model=DatasetDetailResponse,
    )
    async def custom_lab_upload(
        file: UploadFile = File(...),
        dataset_name: str | None = Form(default=None),
    ) -> dict[str, Any]:
        """Upload, validate, inspect, and persist a custom CSV dataset."""
        storage_root, db_path = _require_storage()
        try:
            validate_upload_filename(file.filename)
            validate_upload_content_type(file.content_type)
            raw_bytes = await read_bounded_upload_bytes(file)
            record = ingest_and_register_csv(
                db_path,
                storage_root,
                filename=file.filename,
                content_type=file.content_type,
                raw_bytes=raw_bytes,
                dataset_name=dataset_name,
            )
            return to_dataset_detail_payload(record)
        except DatasetUploadError as exc:
            safe_detail = sanitize_error_message(
                exc.detail,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=exc.status_code, detail=safe_detail) from exc
        except ValueError as exc:
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=400, detail=safe_detail) from exc
        except Exception as exc:
            logger.exception("Unexpected error during custom CSV upload")
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=500, detail=safe_detail) from exc

    @application.get("/custom-lab/datasets", response_model=DatasetListResponse)
    async def custom_lab_list_datasets() -> dict[str, Any]:
        """List all registered datasets (baseline and custom)."""
        storage_root, db_path = _require_storage()
        try:
            rows = list_datasets(db_path)
            datasets = [to_dataset_summary_payload(row) for row in rows]
            return {"datasets": datasets, "total": len(datasets)}
        except Exception as exc:
            logger.exception("Failed to list registered datasets")
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=500, detail=safe_detail) from exc

    @application.get(
        "/custom-lab/datasets/{dataset_id}",
        response_model=DatasetDetailResponse,
    )
    async def custom_lab_get_dataset(dataset_id: str) -> dict[str, Any]:
        """Retrieve metadata and stored inspection profile for a registered dataset."""
        storage_root, db_path = _require_storage()
        safe_dataset_id = _validate_id_or_400(dataset_id, "dataset_id")
        try:
            record = get_dataset(db_path, safe_dataset_id)
            if record is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Dataset '{safe_dataset_id}' was not found.",
                )
            return to_dataset_detail_payload(record)
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Failed to retrieve dataset %s", safe_dataset_id)
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=500, detail=safe_detail) from exc

    @application.get(
        "/custom-lab/datasets/{dataset_id}/inspect",
        response_model=DatasetInspectionResponse,
    )
    async def custom_lab_inspect_dataset(
        dataset_id: str,
        target_column: str | None = None,
    ) -> dict[str, Any]:
        """Return dataset column inspection and optional target class distribution."""
        storage_root, db_path = _require_storage()
        safe_dataset_id = _validate_id_or_400(dataset_id, "dataset_id")
        try:
            if target_column is None:
                record = get_dataset(db_path, safe_dataset_id)
                if record is None:
                    raise HTTPException(
                        status_code=404,
                        detail=f"Dataset '{safe_dataset_id}' was not found.",
                    )
                detail = to_dataset_detail_payload(record)
                target_distribution = None
            else:
                record, df = load_registered_dataset_dataframe(
                    db_path,
                    storage_root,
                    safe_dataset_id,
                    project_root=PROJECT_ROOT,
                )
                target_distribution = inspect_target_distribution(df, target_column)
                detail = to_dataset_detail_payload(record)

            return {
                "dataset_id": detail["dataset_id"],
                "name": detail["name"],
                "version": detail["version"],
                "inspection": detail["inspection"],
                "target_distribution": target_distribution,
            }
        except HTTPException:
            raise
        except DatasetNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except DatasetUploadError as exc:
            safe_detail = sanitize_error_message(
                exc.detail,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=exc.status_code, detail=safe_detail) from exc
        except Exception as exc:
            logger.exception("Failed to inspect dataset %s", safe_dataset_id)
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=500, detail=safe_detail) from exc

    @application.post(
        "/custom-lab/datasets/{dataset_id}/validate",
        response_model=ValidateSelectionResponse,
    )
    async def custom_lab_validate_selection(
        dataset_id: str,
        request: ValidateSelectionRequest,
    ) -> dict[str, Any]:
        """Validate target column, feature selections, and leakage guards."""
        storage_root, db_path = _require_storage()
        safe_dataset_id = _validate_id_or_400(dataset_id, "dataset_id")
        try:
            _, df = load_registered_dataset_dataframe(
                db_path,
                storage_root,
                safe_dataset_id,
                project_root=PROJECT_ROOT,
            )
            result = validate_dataset_selection(
                df,
                target_column=request.target_column,
                selected_features=request.selected_features,
                positive_label=request.positive_label,
            )
            return {
                **result,
                "dataset_id": safe_dataset_id,
            }
        except HTTPException:
            raise
        except DatasetNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except DatasetUploadError as exc:
            safe_detail = sanitize_error_message(
                exc.detail,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=exc.status_code, detail=safe_detail) from exc
        except Exception as exc:
            logger.exception("Failed to validate selection for dataset %s", safe_dataset_id)
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=500, detail=safe_detail) from exc

    @application.post(
        "/custom-lab/train",
        status_code=201,
        response_model=ModelDetailResponse,
    )
    async def custom_lab_train(request: TrainModelRequest) -> dict[str, Any]:
        """Train and register a custom supervised binary Random Forest classifier."""
        storage_root, db_path = _require_storage()
        safe_dataset_id = _validate_id_or_400(request.dataset_id, "dataset_id")
        try:
            record = train_custom_model(
                db_path,
                storage_root,
                project_root=PROJECT_ROOT,
                dataset_id=safe_dataset_id,
                target_column=request.target_column,
                selected_features=request.selected_features,
                positive_label=request.positive_label,
                model_name=request.model_name,
                test_size=request.test_size,
                n_estimators=request.n_estimators,
                min_samples_leaf=request.min_samples_leaf,
                random_state=request.random_state,
                class_weight=request.class_weight,
            )
            return to_model_detail_payload(
                record,
                storage_root,
                project_root=PROJECT_ROOT,
            )
        except HTTPException:
            raise
        except DatasetNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except DatasetUploadError as exc:
            safe_detail = sanitize_error_message(
                exc.detail,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=exc.status_code, detail=safe_detail) from exc
        except TrainingValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail=_sanitize_for_json(exc.detail),
            ) from exc
        except TrainingExecutionError as exc:
            safe_msg = sanitize_error_message(
                exc.message,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(
                status_code=500,
                detail={"message": safe_msg, "model_id": exc.model_id},
            ) from exc
        except Exception as exc:
            logger.exception("Unexpected error during custom model training")
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=500, detail=safe_detail) from exc

    @application.get("/custom-lab/models", response_model=ModelListResponse)
    async def custom_lab_list_models(dataset_id: str | None = None) -> dict[str, Any]:
        """List registered models, optionally filtered by dataset_id."""
        storage_root, db_path = _require_storage()
        safe_dataset_id: str | None = None
        if dataset_id is not None:
            safe_dataset_id = _validate_id_or_400(dataset_id, "dataset_id")
        try:
            rows = list_models(db_path, dataset_id=safe_dataset_id)
            models = [
                to_model_summary_payload(
                    row,
                    storage_root,
                    project_root=PROJECT_ROOT,
                )
                for row in rows
            ]
            return {"models": models, "total": len(models)}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Failed to list registered models")
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=500, detail=safe_detail) from exc

    @application.get("/custom-lab/models/{model_id}", response_model=ModelDetailResponse)
    async def custom_lab_get_model(model_id: str) -> dict[str, Any]:
        """Retrieve metadata, metrics, and artifact readiness for a registered model."""
        storage_root, db_path = _require_storage()
        safe_model_id = _validate_id_or_400(model_id, "model_id")
        try:
            record = get_model(db_path, safe_model_id)
            if record is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Model '{safe_model_id}' was not found.",
                )
            return to_model_detail_payload(
                record,
                storage_root,
                project_root=PROJECT_ROOT,
            )
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Failed to retrieve model %s", safe_model_id)
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=500, detail=safe_detail) from exc

    @application.post("/custom-lab/activate", response_model=ActivateModelResponse)
    async def custom_lab_activate_model(request: ActivateModelRequest) -> dict[str, Any]:
        """Atomically activate a completed custom model or restore the preserved AI4I baseline."""
        storage_root, db_path = _require_storage()
        safe_model_id = _validate_id_or_400(request.model_id, "model_id")
        try:
            active_context = _activate_model_in_state(
                application,
                db_path=db_path,
                storage_root=storage_root,
                model_id=safe_model_id,
                persist=True,
            )
            return {
                "activated": True,
                "message": (
                    f"Activated model '{active_context['model_name']}' ({active_context['model_version']}) "
                    f"for dataset '{active_context['dataset_name']}' (v{active_context['dataset_version']})."
                ),
                "active_context": active_context,
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=404, detail=safe_detail) from exc
        except ValueError as exc:
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=409, detail=safe_detail) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Unexpected error activating model %s", safe_model_id)
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=500, detail=safe_detail) from exc

    @application.get("/custom-lab/training/{model_id}", response_model=ModelDetailResponse)
    async def custom_lab_get_training_status(model_id: str) -> dict[str, Any]:
        """Retrieve training status, warnings, and evaluation results by model_id."""
        storage_root, db_path = _require_storage()
        safe_model_id = _validate_id_or_400(model_id, "model_id")
        try:
            record = get_model(db_path, safe_model_id)
            if record is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Model '{safe_model_id}' was not found.",
                )
            return to_model_detail_payload(
                record,
                storage_root,
                project_root=PROJECT_ROOT,
            )
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Failed to retrieve training status for model %s", safe_model_id)
            safe_detail = sanitize_error_message(
                exc,
                storage_root=storage_root,
                project_root=PROJECT_ROOT,
            )
            raise HTTPException(status_code=500, detail=safe_detail) from exc

    return application


app = create_app()
