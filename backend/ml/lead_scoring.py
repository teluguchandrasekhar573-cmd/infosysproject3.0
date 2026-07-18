"""
SalesGenieAI - Lead Scoring ML Model
Predicts lead conversion probability using an ensemble of
Logistic Regression, Random Forest, XGBoost, and LightGBM.
Outputs a 0-100 score and category: Cold / Warm / Hot / Very Hot.
"""

import logging
import os
import pickle
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    accuracy_score,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

try:
    from lightgbm import LGBMClassifier
    _LGBM_AVAILABLE = True
except ImportError:
    _LGBM_AVAILABLE = False
    LGBMClassifier = None

from backend.ml.preprocessing import (
    prepare_lead_scoring_data,
    split_data,
    scale_features,
    engineer_customer_features,
    handle_missing_values,
)
from backend.config import settings

logger = logging.getLogger(__name__)

MODEL_PATH = os.path.join(settings.models_dir, "lead_scoring_model.pkl")
SCALER_PATH = os.path.join(settings.models_dir, "lead_scoring_scaler.pkl")
FEATURES_PATH = os.path.join(settings.models_dir, "lead_scoring_features.pkl")


def _score_to_category(score: float) -> str:
    """Convert numeric score 0-100 to category label."""
    if score >= 80:
        return "Very Hot"
    elif score >= 60:
        return "Hot"
    elif score >= 40:
        return "Warm"
    else:
        return "Cold"


def _score_to_color(category: str) -> str:
    colors = {"Very Hot": "#ef4444", "Hot": "#f97316", "Warm": "#eab308", "Cold": "#3b82f6"}
    return colors.get(category, "#6b7280")


def build_model() -> VotingClassifier:
    """Assemble the ensemble classifier."""
    lr = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    rf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
    xgb = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        use_label_encoder=False, eval_metric="logloss", random_state=42,
    )
    estimators = [("lr", lr), ("rf", rf), ("xgb", xgb)]
    if _LGBM_AVAILABLE:
        lgbm = LGBMClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.05,
            random_state=42, verbose=-1,
        )
        estimators.append(("lgbm", lgbm))
    return VotingClassifier(estimators=estimators, voting="soft")


def train(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Train the lead scoring model on provided lead records.

    Args:
        records: List of lead dicts from Firestore

    Returns:
        Training metrics and model evaluation results
    """
    logger.info("Lead Scoring: starting training on %d records", len(records))

    X, y = prepare_lead_scoring_data(records)
    if len(X) < 10:
        return {"error": "Insufficient data. Need at least 10 lead records."}

    feature_names = X.columns.tolist()
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Scale
    X_train_s, scaler = scale_features(X_train)
    X_test_s = scaler.transform(X_test)

    # Train ensemble
    model = build_model()
    model.fit(X_train_s, y_train)

    # Evaluate
    y_pred = model.predict(X_test_s)
    y_proba = model.predict_proba(X_test_s)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "f1_score": round(f1_score(y_test, y_pred, average="weighted"), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4) if y_test.nunique() > 1 else None,
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "trained_on": len(X_train),
        "evaluated_on": len(X_test),
        "features": feature_names,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    # Save model artifacts
    os.makedirs(settings.models_dir, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    with open(FEATURES_PATH, "wb") as f:
        pickle.dump(feature_names, f)

    logger.info(
        "Lead Scoring trained | AUC: %.3f | Acc: %.3f",
        metrics.get("roc_auc", 0),
        metrics["accuracy"],
    )
    return {"status": "success", "metrics": metrics}


def predict(lead_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Score a single lead.

    Args:
        lead_data: Lead feature dict

    Returns:
        Dict with score, category, confidence, explanation
    """
    if not os.path.exists(MODEL_PATH):
        return {"error": "Model not trained yet. Call /api/ml/train/lead-scoring first."}

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    with open(FEATURES_PATH, "rb") as f:
        feature_names = pickle.load(f)

    # Build feature vector
    X = pd.DataFrame([lead_data])
    X = handle_missing_values(X)
    for col in feature_names:
        if col not in X.columns:
            X[col] = 0
    X = X[feature_names].fillna(0)

    X_scaled = scaler.transform(X)
    prob = float(model.predict_proba(X_scaled)[0][1])
    score = round(prob * 100, 1)
    category = _score_to_category(score)

    # SHAP explanation (using first sub-estimator if available)
    explanation = []
    try:
        import shap
        # Use XGBoost sub-estimator for SHAP
        xgb_estimator = dict(model.named_estimators_).get("xgb")
        if xgb_estimator:
            explainer = shap.TreeExplainer(xgb_estimator)
            shap_values = explainer.shap_values(X_scaled)
            feature_impacts = sorted(
                zip(feature_names, shap_values[0]),
                key=lambda x: abs(x[1]),
                reverse=True,
            )[:5]
            explanation = [
                {
                    "feature": f,
                    "impact": round(float(v), 4),
                    "direction": "increases" if v > 0 else "decreases",
                    "description": f"'{f}' {('increases' if v > 0 else 'decreases')} conversion probability",
                }
                for f, v in feature_impacts
            ]
    except Exception as exc:
        logger.debug("SHAP explanation failed: %s", exc)

    return {
        "score": score,
        "probability": round(prob, 4),
        "category": category,
        "color": _score_to_color(category),
        "confidence": round(max(prob, 1 - prob) * 100, 1),
        "explanation": explanation,
        "recommendation": _get_recommendation(category),
        "scored_at": datetime.now(timezone.utc).isoformat(),
    }


def predict_batch(leads: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Score multiple leads at once."""
    return [predict(lead) for lead in leads]


def _get_recommendation(category: str) -> str:
    recs = {
        "Very Hot": "Assign to senior sales rep immediately. Schedule demo within 24 hours.",
        "Hot": "Priority follow-up within 48 hours. Send personalized proposal.",
        "Warm": "Nurture with targeted content. Schedule discovery call this week.",
        "Cold": "Add to email nurture sequence. Monitor engagement for 30 days.",
    }
    return recs.get(category, "Monitor and nurture.")


def get_feature_importance() -> Dict[str, Any]:
    """Return feature importance from the trained Random Forest."""
    if not os.path.exists(MODEL_PATH):
        return {"error": "Model not trained"}

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(FEATURES_PATH, "rb") as f:
        feature_names = pickle.load(f)

    rf = dict(model.named_estimators_).get("rf")
    if rf:
        importances = rf.feature_importances_
        fi = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
        return {"feature_importance": [{"feature": f, "importance": round(float(v), 4)} for f, v in fi]}

    return {"error": "Feature importance not available"}
