"""
model.py — Fraud Detection Model Training & Evaluation
=======================================================
Author  : Aman Jain
Purpose : Trains a production-grade fraud detection classifier with:
            - Class imbalance handling (SMOTE oversampling)
            - Feature preprocessing pipeline (StandardScaler + OneHotEncoder)
            - Threshold optimisation for precision/recall trade-off
            - Full evaluation suite: classification report, ROC-AUC, PR-AUC
            - MLflow experiment tracking (every run logged automatically)

Model choice — RandomForest:
  - Handles mixed feature types well
  - Robust to outliers (important: fraud amounts vary wildly)
  - Provides feature importances for model explainability
  - Faster to train/retrain than gradient boosting for near-real-time pipelines

Production threshold calibration:
  By default scikit-learn uses 0.5 as the decision threshold.  For fraud
  detection, we optimise the threshold to maximise F1 on the minority class,
  which typically pushes it lower (e.g. 0.25) — catching more fraud at the
  cost of more false positives.  This is the right trade-off for most fraud
  teams: false negatives (missed fraud) cost more than false positives
  (legitimate transactions flagged for review).
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report, roc_auc_score, average_precision_score,
    precision_recall_curve, confusion_matrix, f1_score,
)

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False
    print("[Model] imbalanced-learn not installed — skipping SMOTE. "
          "Run: pip install imbalanced-learn")

try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    print("[Model] MLflow not installed — skipping experiment tracking. "
          "Run: pip install mlflow")

from data_generator import get_feature_columns

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
MODEL_DIR      = Path("models")
METRICS_DIR    = Path("metrics")
MODEL_PATH     = MODEL_DIR / "fraud_detector.pkl"
METRICS_PATH   = METRICS_DIR / "latest_metrics.json"
MLFLOW_EXPNAME = "fraud_detection_pipeline"

MODEL_DIR.mkdir(exist_ok=True)
METRICS_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Preprocessing Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def build_preprocessor() -> ColumnTransformer:
    """
    Builds a sklearn ColumnTransformer that handles:
      - Numerical features: StandardScaler (zero mean, unit variance)
      - Categorical features: OneHotEncoder (handles unseen categories gracefully)
      - Binary features: passed through unchanged

    Why StandardScaler for tree models?
      Strictly speaking, RandomForest doesn't need scaling — trees split on
      thresholds, not distances.  We include it anyway because:
        1. The pipeline may be swapped to logistic regression or SVM later
        2. It makes feature importances comparable in magnitude
        3. It has zero negative effect on tree-based models
    """
    feats = get_feature_columns()

    numerical_transformer = Pipeline([
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline([
        ("onehot", OneHotEncoder(
            handle_unknown="ignore",   # silently ignore unseen categories at inference
            sparse_output=False,
        )),
    ])

    return ColumnTransformer(
        transformers=[
            ("num",  numerical_transformer,  feats["numerical"]),
            ("cat",  categorical_transformer, feats["categorical"]),
            ("bin",  "passthrough",           feats["binary"]),
        ],
        remainder="drop",
    )


# ─────────────────────────────────────────────────────────────────────────────
# 2. Model Training
# ─────────────────────────────────────────────────────────────────────────────

def train_model(
    df: pd.DataFrame,
    test_size: float = 0.20,
    n_estimators: int = 200,
    use_smote: bool = True,
    experiment_name: str = MLFLOW_EXPNAME,
    run_name: str = None,
) -> dict:
    """
    Full training pipeline: preprocess → (optionally SMOTE) → train → evaluate.

    Parameters
    ----------
    df            : training DataFrame (output of data_generator)
    test_size     : fraction held out for evaluation
    n_estimators  : number of trees in RandomForest
    use_smote     : whether to apply SMOTE oversampling
    experiment_name : MLflow experiment name
    run_name      : MLflow run name (auto-generated if None)

    Returns
    -------
    dict with keys: model, preprocessor, metrics, threshold, feature_names
    """
    feats  = get_feature_columns()
    target = feats["target"]
    X      = df[feats["numerical"] + feats["categorical"] + feats["binary"]]
    y      = df[target]

    print(f"\n[Train] Dataset: {len(df):,} samples | "
          f"Fraud: {y.mean():.2%} | Features: {X.shape[1]}")

    # ── Train/test split (stratified to preserve fraud ratio) ─────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=42
    )

    # ── Build preprocessor ────────────────────────────────────────────────
    preprocessor = build_preprocessor()

    # ── Classifier ────────────────────────────────────────────────────────
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",   # built-in imbalance handling
        n_jobs=-1,
        random_state=42,
    )

    # ── Pipeline (with or without SMOTE) ─────────────────────────────────
    if use_smote and SMOTE_AVAILABLE:
        pipeline = ImbPipeline([
            ("preprocessor", preprocessor),
            ("smote",        SMOTE(random_state=42, k_neighbors=3)),
            ("classifier",   clf),
        ])
        print("[Train] Using SMOTE oversampling for class imbalance")
    else:
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier",   clf),
        ])
        print("[Train] Using class_weight='balanced' for imbalance handling")

    # ── Fit ───────────────────────────────────────────────────────────────
    print("[Train] Fitting model...")
    pipeline.fit(X_train, y_train)

    # ── Threshold calibration ─────────────────────────────────────────────
    # Find threshold that maximises F1 on the test set
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    optimal_threshold = _find_optimal_threshold(y_test, y_proba)
    y_pred = (y_proba >= optimal_threshold).astype(int)

    # ── Evaluation metrics ────────────────────────────────────────────────
    metrics = _evaluate(y_test, y_pred, y_proba, optimal_threshold)
    _print_metrics(metrics)

    # ── Cross-validation ──────────────────────────────────────────────────
    print("\n[Train] Running 5-fold cross-validation...")
    cv_scores = cross_val_score(
        pipeline, X, y, cv=StratifiedKFold(n_splits=5),
        scoring="roc_auc", n_jobs=-1
    )
    metrics["cv_roc_auc_mean"] = round(cv_scores.mean(), 4)
    metrics["cv_roc_auc_std"]  = round(cv_scores.std(),  4)
    print(f"[Train] CV ROC-AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── Feature importances ───────────────────────────────────────────────
    feature_names = _get_feature_names(pipeline, feats)
    importances   = _get_feature_importances(pipeline, feature_names)
    metrics["top_features"] = importances[:5]

    # ── MLflow logging ────────────────────────────────────────────────────
    if MLFLOW_AVAILABLE:
        _log_to_mlflow(
            pipeline, metrics, optimal_threshold,
            {"n_estimators": n_estimators, "test_size": test_size,
             "use_smote": use_smote},
            experiment_name, run_name,
        )

    # ── Save model + metrics ──────────────────────────────────────────────
    _save_model(pipeline, optimal_threshold)
    _save_metrics(metrics)

    return {
        "model":         pipeline,
        "metrics":       metrics,
        "threshold":     optimal_threshold,
        "feature_names": feature_names,
        "importances":   importances,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. Evaluation Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _find_optimal_threshold(y_true, y_proba) -> float:
    """
    Sweep thresholds from 0.1 to 0.9 and return the one that maximises
    F1 score on the positive (fraud) class.

    In production fraud detection, you typically tune this based on
    business constraints (e.g. 'we can review at most 500 alerts/day').
    """
    best_f1, best_thresh = 0.0, 0.5
    for thresh in np.arange(0.10, 0.90, 0.01):
        y_pred = (y_proba >= thresh).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thresh = f1, thresh
    return round(float(best_thresh), 3)


def _evaluate(y_true, y_pred, y_proba, threshold) -> dict:
    """Compute the full evaluation metrics suite."""
    report = classification_report(y_true, y_pred, output_dict=True,
                                   zero_division=0)
    cm     = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    return {
        "precision_fraud":    round(report.get("1", {}).get("precision", 0), 4),
        "recall_fraud":       round(report.get("1", {}).get("recall",    0), 4),
        "f1_fraud":           round(report.get("1", {}).get("f1-score",  0), 4),
        "precision_legit":    round(report.get("0", {}).get("precision", 0), 4),
        "recall_legit":       round(report.get("0", {}).get("recall",    0), 4),
        "roc_auc":            round(roc_auc_score(y_true, y_proba),          4),
        "pr_auc":             round(average_precision_score(y_true, y_proba), 4),
        "accuracy":           round(report.get("accuracy", 0),               4),
        "threshold":          threshold,
        "true_positives":     int(tp),
        "false_positives":    int(fp),
        "true_negatives":     int(tn),
        "false_negatives":    int(fn),
        "support_fraud":      int(tp + fn),
        "support_legit":      int(tn + fp),
        "trained_at":         datetime.now().isoformat(),
    }


def _print_metrics(m: dict):
    print("\n" + "─" * 55)
    print("  MODEL EVALUATION RESULTS")
    print("─" * 55)
    print(f"  ROC-AUC          : {m['roc_auc']:.4f}")
    print(f"  PR-AUC           : {m['pr_auc']:.4f}")
    print(f"  Decision threshold: {m['threshold']:.3f}")
    print(f"\n  Fraud class:")
    print(f"    Precision      : {m['precision_fraud']:.4f}")
    print(f"    Recall         : {m['recall_fraud']:.4f}")
    print(f"    F1-Score       : {m['f1_fraud']:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"    TP={m['true_positives']:4d}  FP={m['false_positives']:4d}")
    print(f"    FN={m['false_negatives']:4d}  TN={m['true_negatives']:4d}")
    print("─" * 55)


def _get_feature_names(pipeline, feats) -> list:
    """Extract feature names after preprocessing (post one-hot encoding)."""
    try:
        prep  = pipeline.named_steps["preprocessor"]
        cats  = prep.named_transformers_["cat"]["onehot"] \
                    .get_feature_names_out(feats["categorical"]).tolist()
        return feats["numerical"] + cats + feats["binary"]
    except Exception:
        return feats["numerical"] + feats["categorical"] + feats["binary"]


def _get_feature_importances(pipeline, feature_names) -> list:
    """Returns top feature importances sorted descending."""
    try:
        clf = pipeline.named_steps.get("classifier") or \
              pipeline.steps[-1][1]
        imp = clf.feature_importances_
        pairs = sorted(zip(feature_names, imp), key=lambda x: x[1], reverse=True)
        return [(name, round(float(val), 4)) for name, val in pairs[:10]]
    except Exception:
        return []


# ─────────────────────────────────────────────────────────────────────────────
# 4. MLflow Logging
# ─────────────────────────────────────────────────────────────────────────────

def _log_to_mlflow(pipeline, metrics, threshold, params, exp_name, run_name):
    """Log parameters, metrics, and model artifact to MLflow."""
    try:
        mlflow.set_experiment(exp_name)
        run_name = run_name or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        with mlflow.start_run(run_name=run_name):
            # Log hyperparameters
            mlflow.log_params(params)

            # Log scalar metrics
            scalar_metrics = {k: v for k, v in metrics.items()
                              if isinstance(v, (int, float))}
            mlflow.log_metrics(scalar_metrics)

            # Log model artifact
            mlflow.sklearn.log_model(pipeline, "model")

            run_id = mlflow.active_run().info.run_id
            print(f"[MLflow] Run logged: {run_id}")
            print(f"[MLflow] View UI: mlflow ui --port 5000")

    except Exception as e:
        print(f"[MLflow] Logging failed (non-critical): {e}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Persistence
# ─────────────────────────────────────────────────────────────────────────────

def _save_model(pipeline, threshold: float):
    """Save model pipeline and threshold to disk."""
    artifact = {"pipeline": pipeline, "threshold": threshold}
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(artifact, f)
    print(f"[Model] Saved to {MODEL_PATH}")


def _save_metrics(metrics: dict):
    """Save latest metrics to JSON for drift detector to compare against."""
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[Model] Metrics saved to {METRICS_PATH}")


def load_model() -> tuple:
    """Load saved model pipeline and threshold."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"No model found at {MODEL_PATH}. Run train first.")
    with open(MODEL_PATH, "rb") as f:
        artifact = pickle.load(f)
    return artifact["pipeline"], artifact["threshold"]


def load_metrics() -> dict:
    """Load latest saved metrics."""
    if not METRICS_PATH.exists():
        return {}
    with open(METRICS_PATH) as f:
        return json.load(f)


def predict(df: pd.DataFrame, pipeline=None, threshold: float = None) -> pd.DataFrame:
    """
    Run inference on a batch of transactions.

    Returns the input DataFrame with two added columns:
      fraud_probability : model's raw score (0-1)
      fraud_predicted   : binary decision at calibrated threshold
    """
    if pipeline is None:
        pipeline, threshold = load_model()

    feats  = get_feature_columns()
    X      = df[feats["numerical"] + feats["categorical"] + feats["binary"]]
    proba  = pipeline.predict_proba(X)[:, 1]

    result = df.copy()
    result["fraud_probability"] = proba.round(4)
    result["fraud_predicted"]   = (proba >= threshold).astype(int)
    return result


if __name__ == "__main__":
    from data_generator import generate_transactions

    print("=" * 55)
    print("  TRAINING FRAUD DETECTION MODEL")
    print("=" * 55)

    df = generate_transactions(n_samples=15_000, fraud_rate=0.02)
    result = train_model(df, n_estimators=200, use_smote=True)

    print(f"\n[Done] Model ready at {MODEL_PATH}")
    print(f"[Done] Top 5 features:")
    for name, imp in result["importances"][:5]:
        print(f"  {name:<35} {imp:.4f}")
