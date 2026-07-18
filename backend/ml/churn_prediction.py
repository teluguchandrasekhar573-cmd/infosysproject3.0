"""
SalesGenieAI - Customer Churn Prediction Model
Predicts which customers are at risk of leaving.
Uses Random Forest + XGBoost ensemble with SHAP explanations.
Outputs: churn probability, risk level, top reasons, retention strategy.
"""

import logging
import os
import pickle
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    accuracy_score,
    f1_score,
    confusion_matrix,
)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from backend.ml.preprocessing import (
    prepare_churn_data,
    split_data,
    scale_features,
    handle_missing_values,
)
from backend.config import settings

logger = logging.getLogger(__name__)

MODEL_PATH = os.path.join(settings.models_dir, "churn_model.pkl")
SCALER_PATH = os.path.join(settings.models_dir, "churn_scaler.pkl")
FEATURES_PATH = os.path.join(settings.models_dir, "churn_features.pkl")

RISK_THRESHOLDS = {
    "Critical": 0.80,
    "High": 0.60,
    "Medium": 0.40,
    "Low": 0.20,
}


def _prob_to_risk(prob: float) -> str:
    """Convert churn probability to risk level label."""
    if prob >= RISK_THRESHOLDS["Critical"]:
        return "Critical"
    elif prob >= RISK_THRESHOLDS["High"]:
        return "High"
    elif prob >= RISK_THRESHOLDS["Medium"]:
        return "Medium"
    elif prob >= RISK_THRESHOLDS["Low"]:
        return "Low"
    return "Minimal"


def _risk_to_color(risk: str) -> str:
    colors = {
        "Critical": "#ef4444",
        "High": "#f97316",
        "Medium": "#eab308",
        "Low": "#22c55e",
        "Minimal": "#3b82f6",
    }
    return colors.get(risk, "#6b7280")


def train(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Train the churn prediction model.

    Args:
        records: List of customer dicts from Firestore

    Returns:
        Training results with evaluation metrics
    """
    logger.info("Churn Prediction: training on %d records", len(records))

    X, y = prepare_churn_data(records)
    if len(X) < 10:
        return {"error": "Need at least 10 customer records."}

    feature_names = X.columns.tolist()
    churn_rate = float(y.mean())
    logger.info("Churn rate in training data: %.1f%%", churn_rate * 100)

    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_s, scaler = scale_features(X_train)
    X_test_s = scaler.transform(X_test)

    # Compute class weights for imbalanced data
    n_pos = max(y_train.sum(), 1)
    n_neg = max(len(y_train) - n_pos, 1)
    scale_pos_weight = float(n_neg / n_pos)

    # Train models
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=10,
        class_weight="balanced", random_state=42, n_jobs=-1,
    )
    xgb = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        use_label_encoder=False, eval_metric="auc", random_state=42,
    )

    # Fit both
    rf.fit(X_train_s, y_train)
    xgb.fit(X_train_s, y_train)

    # Soft ensemble: average probabilities
    rf_proba = rf.predict_proba(X_test_s)[:, 1]
    xgb_proba = xgb.predict_proba(X_test_s)[:, 1]
    ensemble_proba = (rf_proba + xgb_proba) / 2
    y_pred = (ensemble_proba >= 0.5).astype(int)

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "f1_score": round(f1_score(y_test, y_pred, average="weighted"), 4),
        "roc_auc": round(roc_auc_score(y_test, ensemble_proba), 4) if y_test.nunique() > 1 else None,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "churn_rate_in_data": round(churn_rate * 100, 2),
        "features": feature_names,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    # Save
    os.makedirs(settings.models_dir, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"rf": rf, "xgb": xgb}, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    with open(FEATURES_PATH, "wb") as f:
        pickle.dump(feature_names, f)

    logger.info("Churn model trained | AUC: %.3f", metrics.get("roc_auc", 0))
    return {"status": "success", "metrics": metrics}


def predict(customer_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Predict churn risk for a single customer.

    Returns:
        churn_probability, risk_level, reasons, retention_strategy, shap_explanation
    """
    if not os.path.exists(MODEL_PATH):
        return {"error": "Churn model not trained. Call /api/ml/train/churn first."}

    with open(MODEL_PATH, "rb") as f:
        models = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    with open(FEATURES_PATH, "rb") as f:
        feature_names = pickle.load(f)

    rf, xgb = models["rf"], models["xgb"]

    # Build feature vector
    X = pd.DataFrame([customer_data])
    X = handle_missing_values(X)
    for col in feature_names:
        if col not in X.columns:
            X[col] = 0
    X = X[feature_names].fillna(0)
    X_scaled = scaler.transform(X)

    rf_prob = float(rf.predict_proba(X_scaled)[0][1])
    xgb_prob = float(xgb.predict_proba(X_scaled)[0][1])
    churn_prob = (rf_prob + xgb_prob) / 2

    risk_level = _prob_to_risk(churn_prob)

    # SHAP explanation
    reasons = []
    shap_details = []
    try:
        import shap
        explainer = shap.TreeExplainer(xgb)
        shap_values = explainer.shap_values(X_scaled)
        feature_impacts = sorted(
            zip(feature_names, shap_values[0]),
            key=lambda x: abs(x[1]),
            reverse=True,
        )[:5]
        for feat, impact in feature_impacts:
            val = float(X[feat].iloc[0])
            direction = "high" if impact > 0 else "low"
            reasons.append(f"{feat.replace('_', ' ').title()} is {direction} ({val:.1f})")
            shap_details.append({
                "feature": feat,
                "value": round(val, 2),
                "impact": round(float(impact), 4),
                "direction": "increases churn" if impact > 0 else "decreases churn",
            })
    except Exception as exc:
        logger.debug("SHAP error: %s", exc)

    return {
        "churn_probability": round(churn_prob * 100, 1),
        "churn_probability_raw": round(churn_prob, 4),
        "risk_level": risk_level,
        "color": _risk_to_color(risk_level),
        "reasons": reasons[:3],
        "shap_explanation": shap_details,
        "retention_strategy": _get_retention_strategy(risk_level, customer_data),
        "days_to_act": _get_urgency_days(risk_level),
        "predicted_at": datetime.now(timezone.utc).isoformat(),
    }


def predict_batch(customers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Predict churn for all customers in a list."""
    return [predict(c) for c in customers]


def get_at_risk_customers(
    customers: List[Dict[str, Any]],
    threshold: float = 60.0,
) -> List[Dict[str, Any]]:
    """Return customers with churn probability above threshold."""
    results = []
    for customer in customers:
        prediction = predict(customer)
        if prediction.get("churn_probability", 0) >= threshold:
            results.append({
                "customer": customer,
                "churn_prediction": prediction,
            })
    return sorted(results, key=lambda x: x["churn_prediction"]["churn_probability"], reverse=True)


def _get_retention_strategy(risk_level: str, customer: Dict[str, Any]) -> str:
    """Generate a contextual retention strategy based on risk level."""
    strategies = {
        "Critical": (
            "IMMEDIATE ACTION: Assign dedicated account manager. "
            "Schedule personal call within 24 hours. Offer exclusive loyalty discount. "
            "Present tailored success plan addressing their specific concerns."
        ),
        "High": (
            "Schedule a check-in call within 3 days. "
            "Send personalized value-add content. Offer renewal incentive. "
            "Review their product usage and address any pain points."
        ),
        "Medium": (
            "Add to re-engagement email sequence. "
            "Share new features and case studies. Invite to exclusive webinar. "
            "Conduct satisfaction survey."
        ),
        "Low": (
            "Continue regular nurture communications. "
            "Monitor engagement metrics. Send quarterly business review invite."
        ),
        "Minimal": "Maintain standard communication cadence. Focus on expansion opportunities.",
    }
    return strategies.get(risk_level, "Monitor and maintain regular contact.")


def _get_urgency_days(risk_level: str) -> int:
    """Return number of days within which action should be taken."""
    return {"Critical": 1, "High": 3, "Medium": 7, "Low": 14, "Minimal": 30}.get(risk_level, 30)
