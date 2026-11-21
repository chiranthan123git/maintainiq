"""
Stage 4 - FastAPI backend for AI-Based Predictive Maintenance.

Connects the existing React frontend to the trained Random Forest pipeline
(models/rf_pipeline.joblib). The model is loaded once at startup and reused
for every prediction.

Endpoints:
    GET  /health   -> API + model loading status
    POST /predict  -> predicted class (Normal / Failure) + probabilities

Feature contract (from train_model.py, not guessed):
    Numerical: Air temperature [K], Process temperature [K],
               Rotational speed [rpm], Torque [Nm], Tool wear [min]
    Categorical: Type (H / L / M)
    Class mapping: 0 = Normal, 1 = Failure
"""

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Resolve paths relative to this file so the API works from any CWD.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "rf_pipeline.joblib"

# React development server (Vite default port).
ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://localhost:5174",
    "https://frontend-sooty-five-28.vercel.app"
]

# ---------------------------------------------------------------------------
# Feature contract (exact names/order from train_model.py)
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
CATEGORICAL_FEATURE = "Type"
VALID_CATEGORIES = ["H", "L", "M"]

# Class mapping used by the saved RandomForestClassifier.
CLASS_NORMAL = 0
CLASS_FAILURE = 1

# ---------------------------------------------------------------------------
# Load the trained pipeline once at startup
# ---------------------------------------------------------------------------
try:
    pipeline = joblib.load(MODEL_PATH)
    model_loaded = True
    model_error = None
except Exception as exc:  # pragma: no cover - defensive
    pipeline = None
    model_loaded = False
    model_error = str(exc)

# ---------------------------------------------------------------------------
# FastAPI application + CORS
# ---------------------------------------------------------------------------
app = FastAPI(
    title="MAINTAINIQ Predictive Maintenance API",
    version="1.0.0",
    description="FastAPI backend wrapping the trained Random Forest pipeline.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    """Operating parameters for a single machine observation."""

    product_type: str = Field(..., description="Product Type (H, L, or M)")
    air_temp: float = Field(..., ge=0, description="Air temperature [K]")
    process_temp: float = Field(..., ge=0, description="Process temperature [K]")
    rotational_speed: float = Field(..., ge=0, description="Rotational speed [rpm]")
    torque: float = Field(..., ge=0, description="Torque [Nm]")
    tool_wear: float = Field(..., ge=0, description="Tool wear [min]")

    @field_validator("product_type")
    @classmethod
    def validate_product_type(cls, value: str) -> str:
        normalised = value.strip().upper()
        if normalised not in VALID_CATEGORIES:
            raise ValueError(
                f"Invalid product type '{value}'. Expected one of {VALID_CATEGORIES}."
            )
        return normalised


class PredictResponse(BaseModel):
    """Prediction result returned to the frontend."""

    product_type: str
    predicted_class: str
    normal_probability: float
    failure_probability: float


class HealthResponse(BaseModel):
    """Health-check response."""

    status: str
    model_loaded: bool
    model_path: str
    model_error: str | None = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Confirm the API is running and the model is loaded."""
    return HealthResponse(
        status="ok" if model_loaded else "error",
        model_loaded=model_loaded,
        model_path=str(MODEL_PATH),
        model_error=model_error,
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest) -> PredictResponse:
    """Predict machine failure probability for a single observation."""
    if not model_loaded:
        raise HTTPException(
            status_code=503,
            detail=f"ML model is not loaded: {model_error}",
        )

    # Build a single-row DataFrame in the exact feature order the pipeline
    # expects (numerical columns first, then the categorical column).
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

    try:
        prediction = int(pipeline.predict(row)[0])
        probabilities = pipeline.predict_proba(row)[0]
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Model inference failed: {exc}",
        )

    # Class order is [0 = Normal, 1 = Failure].
    normal_prob = float(probabilities[CLASS_NORMAL]) * 100.0
    failure_prob = float(probabilities[CLASS_FAILURE]) * 100.0

    return PredictResponse(
        product_type=request.product_type,
        predicted_class="Failure" if prediction == CLASS_FAILURE else "Normal",
        normal_probability=round(normal_prob, 2),
        failure_probability=round(failure_prob, 2),
    )


# ---------------------------------------------------------------------------
# Dataset analytics
# ---------------------------------------------------------------------------
CSV_PATH = PROJECT_ROOT / "data" / "ai4i2020.csv"


@app.get("/analytics")
async def analytics():
    """Return descriptive analytics calculated from the original dataset."""

    if not CSV_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="AI4I 2020 dataset not found."
        )

    try:
        df = pd.read_csv(CSV_PATH)

        total_records = len(df)
        failure_records = int(df["Machine failure"].sum())
        normal_records = total_records - failure_records

        product_analysis = (
            df.groupby("Type")["Machine failure"]
            .agg(["count", "sum"])
            .reset_index()
        )

        product_data = [
            {
                "type": row["Type"],
                "total": int(row["count"]),
                "failures": int(row["sum"]),
                "failure_rate": round(
                    (row["sum"] / row["count"]) * 100, 2
                )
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

        operating_parameters = {}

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
            "failure_percentage": round(
                (failure_records / total_records) * 100, 2
            ),
            "product_analysis": product_data,
            "failure_modes": failure_modes,
            "operating_parameters": operating_parameters,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Analytics calculation failed: {exc}"
        )
