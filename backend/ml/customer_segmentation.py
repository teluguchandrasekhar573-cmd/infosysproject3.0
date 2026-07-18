"""
SalesGenieAI - Customer Segmentation
Automatically classifies customers using K-Means and DBSCAN clustering.
Segments: VIP, Premium, Regular, New, Inactive, High Value, At Risk.
"""

import logging
import os
import pickle
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

from backend.ml.preprocessing import (
    load_from_records,
    clean_dataframe,
    engineer_customer_features,
    handle_missing_values,
    scale_features,
)
from backend.config import settings

logger = logging.getLogger(__name__)

SEGMENTATION_MODEL_PATH = os.path.join(settings.models_dir, "segmentation_model.pkl")

# RFM segment rules (Recency, Frequency, Monetary)
SEGMENT_LABELS = {
    "VIP": "Top-tier customers: high frequency, high monetary, recent engagement",
    "Premium": "Strong customers with consistent purchase patterns",
    "Regular": "Average customers with moderate activity",
    "New": "Recently acquired customers (< 90 days)",
    "Inactive": "No purchase in 90+ days",
    "High Value": "High monetary value but lower frequency",
    "At Risk": "Previously active but declining engagement",
}

SEGMENT_COLORS = {
    "VIP": "#7c3aed",
    "Premium": "#2563eb",
    "Regular": "#16a34a",
    "New": "#0891b2",
    "Inactive": "#9ca3af",
    "High Value": "#d97706",
    "At Risk": "#dc2626",
}


# ── RFM Scoring ───────────────────────────────────────────────────────────────

def compute_rfm(customers: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Compute Recency, Frequency, Monetary (RFM) scores for each customer.

    Recency: days since last purchase (lower = better)
    Frequency: total orders
    Monetary: total revenue
    """
    df = load_from_records(customers)
    df = clean_dataframe(df)
    df = engineer_customer_features(df)

    rfm_cols = []
    # Recency
    if "days_since_last_purchase" in df.columns:
        rfm_cols.append("days_since_last_purchase")
    elif "last_purchase_date" in df.columns:
        from datetime import datetime, timezone
        now = pd.Timestamp.now(tz="UTC")
        df["days_since_last_purchase"] = (
            now - pd.to_datetime(df["last_purchase_date"], errors="coerce", utc=True)
        ).dt.days.fillna(999)
        rfm_cols.append("days_since_last_purchase")

    # Frequency
    if "total_orders" in df.columns:
        rfm_cols.append("total_orders")

    # Monetary
    if "total_revenue" in df.columns:
        rfm_cols.append("total_revenue")
    elif "amount" in df.columns:
        rfm_cols.append("amount")

    if not rfm_cols:
        logger.warning("No RFM columns found; using available numeric columns.")
        rfm_cols = df.select_dtypes(include=[np.number]).columns.tolist()[:4]

    rfm = df[rfm_cols + (["id"] if "id" in df.columns else [])].copy()
    rfm = rfm.fillna(0)

    # Score each dimension 1-5
    if "days_since_last_purchase" in rfm.columns:
        rfm["r_score"] = pd.qcut(
            rfm["days_since_last_purchase"].rank(method="first"),
            q=5, labels=[5, 4, 3, 2, 1]  # Reversed: lower recency = higher score
        ).astype(int)

    if "total_orders" in rfm.columns:
        rfm["f_score"] = pd.qcut(
            rfm["total_orders"].rank(method="first"),
            q=5, labels=[1, 2, 3, 4, 5]
        ).astype(int)

    if "total_revenue" in rfm.columns:
        rfm["m_score"] = pd.qcut(
            rfm["total_revenue"].rank(method="first"),
            q=5, labels=[1, 2, 3, 4, 5]
        ).astype(int)

    # Composite RFM score
    score_cols = [c for c in ["r_score", "f_score", "m_score"] if c in rfm.columns]
    if score_cols:
        rfm["rfm_score"] = rfm[score_cols].mean(axis=1)

    return rfm


def assign_rule_based_segment(row: pd.Series, days_since_signup: float = 999) -> str:
    """
    Apply business rules to assign a customer segment.
    This runs alongside ML clustering for interpretability.
    """
    recency = row.get("days_since_last_purchase", 999)
    orders = row.get("total_orders", 0)
    revenue = row.get("total_revenue", 0)
    rfm = row.get("rfm_score", 0)

    # New: very recent signup
    if days_since_signup < 90:
        return "New"

    # Inactive: no purchase in 90 days
    if recency > 90:
        return "Inactive"

    # VIP: top RFM score + high revenue
    if rfm >= 4.5 or revenue > 10000:
        return "VIP"

    # High Value: high revenue but lower frequency
    if revenue > 5000 and orders < 5:
        return "High Value"

    # Premium: strong scores
    if rfm >= 3.5:
        return "Premium"

    # At Risk: was active, declining
    if 30 < recency <= 90 and rfm < 3:
        return "At Risk"

    return "Regular"


# ── K-Means Segmentation ─────────────────────────────────────────────────────

def train_kmeans(
    customers: List[Dict[str, Any]],
    n_clusters: int = 6,
) -> Dict[str, Any]:
    """
    Train K-Means clustering on customer RFM features.

    Returns:
        Training results with cluster profiles and silhouette score
    """
    logger.info("Training K-Means segmentation on %d customers", len(customers))

    rfm = compute_rfm(customers)
    feature_cols = [c for c in ["r_score", "f_score", "m_score", "rfm_score",
                                  "total_revenue", "total_orders", "days_since_last_purchase",
                                  "avg_order_value", "purchase_frequency"] if c in rfm.columns]

    if not feature_cols:
        return {"error": "Insufficient features for clustering."}

    X = rfm[feature_cols].fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Find optimal k with silhouette
    best_k = n_clusters
    best_score = -1
    for k in range(2, min(8, len(X) // 2 + 1)):
        try:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(X_scaled)
            s = silhouette_score(X_scaled, labels)
            if s > best_score:
                best_score = s
                best_k = k
        except Exception:
            pass

    # Final model with best k
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    rfm["cluster"] = kmeans.fit_predict(X_scaled)

    # PCA for visualization
    pca = PCA(n_components=2)
    rfm[["pca_x", "pca_y"]] = pca.fit_transform(X_scaled)

    # Profile each cluster
    cluster_profiles = []
    for cluster_id in range(best_k):
        cluster_data = rfm[rfm["cluster"] == cluster_id]
        profile = {
            "cluster_id": int(cluster_id),
            "size": int(len(cluster_data)),
            "pct": round(len(cluster_data) / len(rfm) * 100, 1),
        }
        for col in feature_cols:
            profile[f"avg_{col}"] = round(float(cluster_data[col].mean()), 2)
        cluster_profiles.append(profile)

    os.makedirs(settings.models_dir, exist_ok=True)
    with open(SEGMENTATION_MODEL_PATH, "wb") as f:
        pickle.dump({
            "kmeans": kmeans,
            "scaler": scaler,
            "feature_cols": feature_cols,
            "pca": pca,
            "n_clusters": best_k,
        })

    return {
        "status": "success",
        "n_clusters": best_k,
        "silhouette_score": round(best_score, 4),
        "cluster_profiles": cluster_profiles,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }


# ── Segment Assignment ────────────────────────────────────────────────────────

def segment_customers(customers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Assign a business segment to each customer using RFM rules.

    Returns the original customer list enriched with 'segment', 'rfm_score',
    'segment_color', 'segment_description'.
    """
    logger.info("Segmenting %d customers", len(customers))

    rfm = compute_rfm(customers)
    df_original = load_from_records(customers)
    df_original = clean_dataframe(df_original)
    df_original = engineer_customer_features(df_original)
    df_original = handle_missing_values(df_original)

    # Merge RFM scores
    if "id" in rfm.columns and "id" in df_original.columns:
        score_cols = ["rfm_score"] + [c for c in rfm.columns if c.endswith("_score") and c != "rfm_score"]
        df_original = df_original.merge(
            rfm[["id"] + score_cols],
            on="id",
            how="left",
        )
    else:
        score_cols = [c for c in rfm.columns if "score" in c]
        for col in score_cols:
            df_original[col] = rfm[col].values[:len(df_original)]

    results = []
    for _, row in df_original.iterrows():
        days_signup = row.get("days_since_signup", 999)
        segment = assign_rule_based_segment(row, days_signup)

        customer_dict = row.to_dict()
        customer_dict.update({
            "segment": segment,
            "segment_color": SEGMENT_COLORS.get(segment, "#6b7280"),
            "segment_description": SEGMENT_LABELS.get(segment, ""),
            "rfm_score": round(float(row.get("rfm_score", 0)), 2),
        })
        results.append(customer_dict)

    logger.info("Segmentation complete. Distribution: %s",
                pd.DataFrame(results)["segment"].value_counts().to_dict())
    return results


def get_segment_summary(customers: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Return segment distribution and key metrics per segment."""
    segmented = segment_customers(customers)
    df = pd.DataFrame(segmented)

    summary: Dict[str, Any] = {}
    for segment in SEGMENT_LABELS:
        seg_df = df[df["segment"] == segment]
        if seg_df.empty:
            continue
        summary[segment] = {
            "count": len(seg_df),
            "pct": round(len(seg_df) / len(df) * 100, 1),
            "avg_revenue": round(float(seg_df["total_revenue"].mean()), 2) if "total_revenue" in seg_df else 0,
            "total_revenue": round(float(seg_df["total_revenue"].sum()), 2) if "total_revenue" in seg_df else 0,
            "color": SEGMENT_COLORS[segment],
            "description": SEGMENT_LABELS[segment],
        }

    return {
        "segments": summary,
        "total_customers": len(df),
        "largest_segment": max(summary.items(), key=lambda x: x[1]["count"])[0] if summary else None,
    }
