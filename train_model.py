#!/usr/bin/env python3
"""
Stage 2 - Baseline ML model development for AI-Based Predictive Maintenance.

Pipeline:
  1. Load data/ai4i2020.csv
  2. Target: 'Machine failure'
  3. Exclude UDI, Product ID, TWF, HDF, PWF, OSF, RNF from features
  4. Categorical: Type  -> OneHotEncoder(handle_unknown='ignore')
  5. Numerical: Air/Process temperature, Rotational speed, Torque, Tool wear
                -> StandardScaler (via ColumnTransformer)
  6. Stratified 80/20 split, random_state=42
  7. Logistic Regression baseline, class_weight='balanced'
  8. Random Forest Classifier, class_weight='balanced' (class imbalance strategy)
  9. Evaluate BOTH: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, confusion matrix
 10. Comparison table printed
 11. Save RF preprocessing + model pipeline to models/rf_pipeline.joblib via joblib

Constraints:
  - No failure-mode columns used as predictors
  - Test data never used during fitting
  - No SMOTE, no XGBoost/LightGBM
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    precision_recall_curve,
    auc,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

DATA_DIR = Path("data")
MODELS_DIR = Path("models")
PLOTS_DIR = Path("plots")
CSV_PATH = DATA_DIR / "ai4i2020.csv"

# ------------------------------------------------------------------
# Feature / target selection
# ------------------------------------------------------------------
EXCLUDED_FEATURES = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]

# Categorical feature
CATEGORICAL_COLS = ["Type"]

# Numerical features (operating parameters only)
NUMERIC_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS
TARGET_COL = "Machine failure"

# ------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------
print("=" * 78)
print("STAGE 2 - BASELINE MODEL DEVELOPMENT")
print("=" * 78)

df = pd.read_csv(CSV_PATH)
print(f"\nLoaded {df.shape[0]} rows x {df.shape[1]} columns.")
print(f"Feature columns selected for modeling: {FEATURE_COLS}")
print(f"Excluded features           : {EXCLUDED_FEATURES}")

X = df[FEATURE_COLS].copy()
y = df[TARGET_COL].astype(int).values

# ------------------------------------------------------------------
# Stratified 80/20 split (random_state=42)
# ------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

print("\nSplit details:")
print(f"  Train set : {X_train.shape[0]} rows ({y_train.mean():.3f} failure rate)")
print(f"  Test set  : {X_test.shape[0]} rows ({y_test.mean():.3f} failure rate)")

# ------------------------------------------------------------------
# Preprocessing with ColumnTransformer
#   - Type        -> OneHotEncoder(handle_unknown='ignore')
#   - Numerical   -> StandardScaler
# ------------------------------------------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            NUMERIC_COLS,
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            CATEGORICAL_COLS,
        ),
    ],
    remainder="drop",
)

print("\nPreprocessing strategy:")
print(f"  Numeric cols ({len(NUMERIC_COLS)}): StandardScaler")
print(f"  Categorical cols ({len(CATEGORICAL_COLS)}): OneHotEncoder(handle_unknown='ignore')")

# ------------------------------------------------------------------
# 8a. Logistic Regression baseline (class_weight='balanced')
# ------------------------------------------------------------------
logreg_pipe = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(class_weight="balanced", max_iter=5000)),
])

logreg_pipe.fit(X_train, y_train)
logreg_pred = logreg_pipe.predict(X_test)
logreg_proba = logreg_pipe.predict_proba(X_test)[:, 1]

# ------------------------------------------------------------------
# 8b. Random Forest Classifier (primary), class_weight='balanced'
#     Wrapped in the same preprocessing pipeline so the saved artifact
#     contains preprocessing + model together.
# ------------------------------------------------------------------
rf_pipe = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )),
])

rf_pipe.fit(X_train, y_train)
rf_pred = rf_pipe.predict(X_test)
rf_proba = rf_pipe.predict_proba(X_test)[:, 1]

# ------------------------------------------------------------------
# 9. Evaluation metrics for BOTH models (consistent across both)
# ------------------------------------------------------------------
def evaluate(name, preds, probs, y_true):
    acc = accuracy_score(y_true, preds)
    prec = precision_score(y_true, preds)
    rec = recall_score(y_true, preds)
    f1 = f1_score(y_true, preds)
    roc_auc = roc_auc_score(y_true, probs)
    pr_auc = average_precision_score(y_true, probs)
    cm = confusion_matrix(y_true, preds)
    return {
        "name": name,
        "acc": acc,
        "prec": prec,
        "rec": rec,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "cm": cm,
    }

results = {}
results["logreg"] = evaluate("Logistic Regression (baseline)", logreg_pred, logreg_proba, y_test)
results["rf"] = evaluate("Random Forest Classifier (primary)", rf_pred, rf_proba, y_test)

def format_cm(cm):
    """Return a readable string for a 2x2 confusion matrix."""
    tn, fp, fn, tp = cm.ravel()
    return (
        f"              Predicted\n"
        f"           | OK(0)  Fail(1)\n"
        f"Actual OK  | {tn:>6d}  {fp:>6d}\n"
        f"     Fail  | {fn:>6d}  {tp:>6d}\n"
    )

for key, r in results.items():
    rname = r["name"]
    print(f"\n{rname}:")
    print(f"  Accuracy   : {r['acc']:.4f}")
    print(f"  Precision  : {r['prec']:.4f}")
    print(f"  Recall     : {r['rec']:.4f}")
    print(f"  F1-score   : {r['f1']:.4f}")
    print(f"  ROC-AUC    : {r['roc_auc']:.4f}")
    print(f"  PR-AUC     : {r['pr_auc']:.4f}")
    print(f"  Confusion matrix:")
    print(format_cm(r["cm"]))

# ------------------------------------------------------------------
# 10. Comparison table
# ------------------------------------------------------------------
comparison_rows = []
for metric_name, attr in [
    ("Accuracy", "acc"),
    ("Precision", "prec"),
    ("Recall", "rec"),
    ("F1-score", "f1"),
    ("ROC-AUC", "roc_auc"),
    ("PR-AUC", "pr_auc"),
]:
    lg_val = results["logreg"][attr]
    rf_val = results["rf"][attr]
    comparison_rows.append((metric_name, f"{lg_val:.4f}", f"{rf_val:.4f}"))

print("\n--- Comparison Table ---")
print(f"{'Metric':<14s} | {'Logistic Regression':>20s} | {'Random Forest':>20s}")
print("-" * 62)
for metric_name, lg_val, rf_val in comparison_rows:
    print(f"{metric_name:<14s} | {lg_val:>20s} | {rf_val:>20s}")

# ------------------------------------------------------------------
# Plots (headless Agg backend)
# ------------------------------------------------------------------
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Precision-Recall curves
fig, ax = plt.subplots(figsize=(7, 5))
for label, probs in [
    ("Logistic Regression (baseline)", logreg_proba),
    ("Random Forest Classifier (primary)", rf_proba),
]:
    precision, recall, _ = precision_recall_curve(y_test, probs)
    pr_auc = average_precision_score(y_test, probs)
    ax.plot(recall, precision, linewidth=2,
            label=f"{label} (PR-AUC={pr_auc:.4f})")
ax.set_xlim([0.0, 1.0]); ax.set_ylim([0.0, 1.0])
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve"); ax.legend(loc="lower left")
fig.tight_layout(); fig.savefig(PLOTS_DIR / "pr_curves.png", dpi=150)
plt.close(fig)

# Confusion matrices (side by side)
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
targets = ["No failure (0)", "Failure (1)"]
for ax, (label, preds) in zip(axes, [
    ("Logistic Regression", logreg_pred),
    ("Random Forest Classifier", rf_pred),
]):
    cm = confusion_matrix(y_test, preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=targets, yticklabels=targets, ax=ax, cbar=False)
    ax.set_title(label); ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
fig.suptitle("Confusion Matrices Comparison")
fig.tight_layout(); fig.savefig(PLOTS_DIR / "confusion_matrices.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------
# 11. Save the Random Forest preprocessing + model pipeline
# ------------------------------------------------------------------
MODELS_DIR.mkdir(parents=True, exist_ok=True)
dump(rf_pipe, MODELS_DIR / "rf_pipeline.joblib")

# ------------------------------------------------------------------
# 12. Save evaluation report
# ------------------------------------------------------------------
RESULTS_PATH = MODELS_DIR / "evaluation_results.txt"
RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

lg = results["logreg"]; rf = results["rf"]

with open(RESULTS_PATH, "w", encoding="utf-8") as f:
    f.write("=" * 72 + "\n")
    f.write("AI4I 2020 - Predictive Maintenance Stage 2 Evaluation Report\n")
    f.write("=" * 72 + "\n")
    f.write(f"Dataset : {CSV_PATH.name} ({df.shape[0]} rows x {df.shape[1]} columns)\n")
    f.write(f"Features used as predictors: {FEATURE_COLS}\n")
    f.write(f"Excluded features          : {EXCLUDED_FEATURES}\n")
    f.write(f"Split                      : stratified 80/20 (random_state=42)\n")
    f.write(f"Train failures             : {int((y_train == 1).sum())} / {X_train.shape[0]} ({y_train.mean():.3f})\n")
    f.write(f"Test  failures             : {int((y_test == 1).sum())} / {X_test.shape[0]} ({y_test.mean():.3f})\n")
    f.write(f"\nPreprocessing\n")
    f.write("-" * 50 + "\n")
    f.write("- Categorical feature 'Type' encoded with OneHotEncoder(handle_unknown='ignore').\n")
    f.write("- Numerical features standardised with StandardScaler.\n")
    f.write("- Test set (~20% of records) was never seen during model fitting.\n\n")

    f.write("Training notes\n")
    f.write("-" * 50 + "\n")
    f.write("- Logistic Regression used class_weight='balanced'.\n")
    f.write("- Random Forest used class_weight='balanced' (native class-imbalance strategy).\n")
    f.write("- No SMOTE, no XGBoost/LightGBM.\n\n")

    f.write("Metrics comparison\n")
    f.write("-" * 50 + "\n")
    f.write(f"{'Metric':<14s} | {'Logistic Regression':>20s} | {'Random Forest':>20s}\n")
    f.write("-" * 62 + "\n")
    for metric_name, lg_val, rf_val in comparison_rows:
        f.write(f"{metric_name:<14s} | {lg_val:>20s} | {rf_val:>20s}\n")
    f.write("\n")

    f.write("Explanation of the results\n")
    f.write("-" * 50 + "\n")
    f.write(
        f"Because the dataset is highly imbalanced (only "
        f"{int((y == 1).sum())}/{len(y)} records are failures), accuracy alone can be "
        f"misleading. We report Precision, Recall, F1-score, ROC-AUC and PR-AUC "
        f"alongside accuracy to judge how well each model detects real failures "
        f"while limiting false alarms.\n\n"
    )
    f.write("Logistic Regression baseline:\n")
    f.write(f"  Precision: {lg['prec']:.4f}, Recall: {lg['rec']:.4f}, F1-score: {lg['f1']:.4f},\n")
    f.write(f"  ROC-AUC: {lg['roc_auc']:.4f}, PR-AUC: {lg['pr_auc']:.4f}.\n\n")
    f.write("Random Forest:\n")
    f.write(f"  Precision: {rf['prec']:.4f}, Recall: {rf['rec']:.4f}, F1-score: {rf['f1']:.4f},\n")
    f.write(f"  ROC-AUC: {rf['roc_auc']:.4f}, PR-AUC: {rf['pr_auc']:.4f}.\n\n")
    f.write(
        "The confusion matrix shows true negatives / false positives / false negatives /\n"
        "true positives. The diagonal cells are correct predictions; off-diagonal cells\n"
        "are errors (missed failures or false alarms).\n"
    )

print("\n\n--- SAVED FILES ---")
print(f"  Evaluation report : {RESULTS_PATH}")
print(f"  RF pipeline       : {MODELS_DIR / 'rf_pipeline.joblib'}")
print(f"  Plots saved       : {PLOTS_DIR / 'pr_curves.png'}, {PLOTS_DIR / 'confusion_matrices.png'}")
print("\n" + "=" * 78)
print("STAGE 2 COMPLETE")
print("=" * 78)
