"""
FastAPI backend for AI-Based Predictive Maintenance (MAINTAINIQ).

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

import logging
import math
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import sklearn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.failure_modes import FailureModeService
from backend.schemas import (
    AnalyticsResponse,
    EvaluationResponse,
    ExplainResponse,
    FailureModesEvaluationResponse,
    FailureModesResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)
from backend.services import (
    compute_analytics,
    load_evaluation_summary,
    predict_observation,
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


def _initialize_app_state(
    app: FastAPI,
    *,
    model_path: Path,
    csv_path: Path,
    eval_path: Path,
    failure_modes_dir: Path,
) -> None:
    """Load ML pipeline, dataset analytics, and evaluation JSON once into app.state."""
    app.state.model_path = str(model_path)
    app.state.csv_path = str(csv_path)
    app.state.eval_path = str(eval_path)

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

    app.state.initialized = True


def create_app(
    *,
    model_path: Path = DEFAULT_MODEL_PATH,
    csv_path: Path = DEFAULT_CSV_PATH,
    eval_path: Path = DEFAULT_EVAL_PATH,
    failure_modes_dir: Path = DEFAULT_FAILURE_MODES_DIR,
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
        )
        yield

    application = FastAPI(
        title="MAINTAINIQ Predictive Maintenance API",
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
    )

    def _ensure_initialized() -> None:
        if not getattr(application.state, "initialized", False):
            _initialize_app_state(
                application,
                model_path=model_path,
                csv_path=csv_path,
                eval_path=eval_path,
                failure_modes_dir=failure_modes_dir,
            )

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
        )
        return JSONResponse(
            status_code=200 if model_loaded else 503,
            content=payload.model_dump(),
        )

    @application.post("/predict", response_model=PredictResponse)
    async def predict(request: PredictRequest) -> PredictResponse:
        """Predict machine failure probability and inspect dataset-range compliance."""
        _ensure_initialized()
        if not application.state.model_loaded or application.state.pipeline is None:
            raise HTTPException(
                status_code=503,
                detail=f"ML model is not loaded: {application.state.model_error}",
            )

        try:
            return predict_observation(application.state.pipeline, request)
        except Exception as exc:
            logger.exception("Unexpected model inference failure")
            raise HTTPException(
                status_code=500,
                detail="Internal model inference error.",
            ) from exc

    @application.post("/explain", response_model=ExplainResponse)
    async def explain(request: PredictRequest) -> ExplainResponse:
        """Compute SHAP feature contributions for Failure (class 1) probability."""
        _ensure_initialized()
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
            return application.state.explainer.explain(request)
        except Exception as exc:
            logger.exception("SHAP explanation computation failed")
            raise HTTPException(
                status_code=500,
                detail=f"SHAP explanation computation failed: {exc}",
            ) from exc

    @application.post("/predict-failure-modes", response_model=FailureModesResponse)
    async def predict_failure_modes(request: PredictRequest) -> FailureModesResponse:
        """Predict independent probabilities for TWF, HDF, PWF, OSF, and RNF."""
        _ensure_initialized()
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

        try:
            return application.state.failure_modes.predict(request)
        except Exception as exc:
            logger.exception("Failure-mode inference failed")
            raise HTTPException(
                status_code=500,
                detail=f"Failure-mode inference failed: {exc}",
            ) from exc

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

    return application


app = create_app()
