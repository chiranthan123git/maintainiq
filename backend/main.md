FastAPI backend for AI-Based Predictive Maintenance (Stage 4).

Serves the trained Random Forest pipeline (models/rf_pipeline.joblib) to the React frontend.
Endpoints:
  GET  /health   -> API + model loaded status
  POST /predict  -> predicted class (normal/failure) + failure/normal probabilities

Feature contract (from train_model.py, do not guess):
  Numerical: Air temperature [K], Process temperature [K], Rotational speed [rpm],
             Torque [Nm], Tool wear [min]
  Categorical: Type (H / L / M)
  Class mapping: 0 = normal, 1 = failure
CORS: http://localhost:5173 (React dev server)