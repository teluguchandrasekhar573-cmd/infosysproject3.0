"""
SalesGenieAI - Sales Forecasting Engine
Multi-model forecasting: Prophet (primary), ARIMA (fallback),
XGBoost Regression, and optional LSTM.
Predicts: next month, next quarter, yearly revenue.
"""

import logging
import os
import pickle
import warnings
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from statsmodels.tsa.arima.model import ARIMA
    _STATSMODELS_AVAILABLE = True
except (ImportError, OSError):
    _STATSMODELS_AVAILABLE = False
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# Try importing Prophet (may not be installed in all environments)
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    logger.warning("Prophet not installed. Using ARIMA + XGBoost forecasting.")

from backend.ml.preprocessing import prepare_forecasting_data
from backend.config import settings

PROPHET_MODEL_PATH = os.path.join(settings.models_dir, "prophet_model.pkl")
XGB_FORECAST_PATH = os.path.join(settings.models_dir, "xgb_forecast_model.pkl")


# ── Prophet Forecasting ───────────────────────────────────────────────────────

def train_prophet(ts_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Train a Prophet model on daily sales time series.

    Args:
        ts_df: DataFrame with 'ds' (date) and 'y' (value) columns

    Returns:
        Training metrics
    """
    if not PROPHET_AVAILABLE:
        return {"error": "Prophet not installed"}
    if len(ts_df) < 30:
        return {"error": "Need at least 30 days of sales data for Prophet."}

    logger.info("Training Prophet on %d data points", len(ts_df))

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10,
        interval_width=0.80,
    )
    # Add monthly seasonality
    model.add_seasonality(name="monthly", period=30.5, fourier_order=5)
    model.fit(ts_df)

    # In-sample validation
    forecast = model.predict(ts_df)
    mae = mean_absolute_error(ts_df["y"], forecast["yhat"])
    rmse = np.sqrt(mean_squared_error(ts_df["y"], forecast["yhat"]))

    os.makedirs(settings.models_dir, exist_ok=True)
    with open(PROPHET_MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    return {
        "status": "success",
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "data_points": len(ts_df),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }


def forecast_prophet(periods: int = 90) -> Dict[str, Any]:
    """
    Generate future forecast using trained Prophet model.

    Args:
        periods: Number of future days to forecast

    Returns:
        Forecast with dates, predicted values, and confidence intervals
    """
    if not os.path.exists(PROPHET_MODEL_PATH):
        return {"error": "Prophet model not trained."}

    with open(PROPHET_MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    future = model.make_future_dataframe(periods=periods, freq="D")
    forecast = model.predict(future)

    # Extract future rows only
    future_fc = forecast.tail(periods)[["ds", "yhat", "yhat_lower", "yhat_upper"]]
    future_fc["yhat"] = future_fc["yhat"].clip(lower=0)
    future_fc["yhat_lower"] = future_fc["yhat_lower"].clip(lower=0)

    return {
        "model": "Prophet",
        "periods": periods,
        "forecast": future_fc.to_dict(orient="records"),
        "summary": _summarize_forecast(future_fc, periods),
    }


# ── ARIMA Forecasting ─────────────────────────────────────────────────────────

def forecast_arima(ts_df: pd.DataFrame, periods: int = 30) -> Dict[str, Any]:
    """
    ARIMA-based forecasting for when Prophet is unavailable
    or as an ensemble component.
    """
    if not _STATSMODELS_AVAILABLE:
        return {"error": "ARIMA not available due to statsmodels import failure."}
    if len(ts_df) < 14:
        return {"error": "Need at least 14 data points for ARIMA."}

    y = ts_df["y"].values

    try:
        model = ARIMA(y, order=(2, 1, 2))
        result = model.fit()
        forecast_values = result.forecast(steps=periods)
        forecast_values = np.maximum(forecast_values, 0)  # No negative revenue

        last_date = pd.to_datetime(ts_df["ds"].iloc[-1])
        future_dates = pd.date_range(last_date + timedelta(days=1), periods=periods, freq="D")

        forecast_df = pd.DataFrame({"ds": future_dates, "yhat": forecast_values})
        conf_int = result.get_forecast(steps=periods).conf_int()
        forecast_df["yhat_lower"] = np.maximum(conf_int.iloc[:, 0].values, 0)
        forecast_df["yhat_upper"] = conf_int.iloc[:, 1].values

        return {
            "model": "ARIMA",
            "periods": periods,
            "forecast": forecast_df.to_dict(orient="records"),
            "summary": _summarize_forecast(forecast_df, periods),
        }
    except Exception as exc:
        logger.error("ARIMA failed: %s", exc)
        return {"error": f"ARIMA failed: {exc}"}


# ── XGBoost Regression Forecasting ───────────────────────────────────────────

def _create_xgb_features(ts_df: pd.DataFrame) -> pd.DataFrame:
    """Create lag + time features for XGBoost regression."""
    df = ts_df.copy()
    df["ds"] = pd.to_datetime(df["ds"])
    df["dayofweek"] = df["ds"].dt.dayofweek
    df["month"] = df["ds"].dt.month
    df["quarter"] = df["ds"].dt.quarter
    df["day"] = df["ds"].dt.day
    df["is_month_end"] = df["ds"].dt.is_month_end.astype(int)

    # Lag features
    for lag in [1, 7, 14, 30]:
        df[f"lag_{lag}"] = df["y"].shift(lag)

    # Rolling stats
    df["rolling_mean_7"] = df["y"].shift(1).rolling(7).mean()
    df["rolling_mean_30"] = df["y"].shift(1).rolling(30).mean()
    df["rolling_std_7"] = df["y"].shift(1).rolling(7).std()

    return df.dropna()


def train_xgb_forecast(ts_df: pd.DataFrame) -> Dict[str, Any]:
    """Train XGBoost regression model for sales forecasting."""
    df = _create_xgb_features(ts_df)
    feature_cols = [c for c in df.columns if c not in ["ds", "y"]]

    if len(df) < 30:
        return {"error": "Insufficient data after feature engineering."}

    split_idx = int(len(df) * 0.8)
    X_train = df[feature_cols].iloc[:split_idx]
    y_train = df["y"].iloc[:split_idx]
    X_test = df[feature_cols].iloc[split_idx:]
    y_test = df["y"].iloc[split_idx:]

    model = XGBRegressor(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42,
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    os.makedirs(settings.models_dir, exist_ok=True)
    with open(XGB_FORECAST_PATH, "wb") as f:
        pickle.dump({"model": model, "feature_cols": feature_cols, "last_data": ts_df}, f)

    return {
        "status": "success",
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }


def forecast_xgb(periods: int = 30) -> Dict[str, Any]:
    """Generate future forecast using trained XGBoost model."""
    if not os.path.exists(XGB_FORECAST_PATH):
        return {"error": "XGBoost forecast model not trained."}

    with open(XGB_FORECAST_PATH, "rb") as f:
        saved = pickle.load(f)

    model = saved["model"]
    feature_cols = saved["feature_cols"]
    ts_df = saved["last_data"].copy()

    predictions = []
    last_date = pd.to_datetime(ts_df["ds"].iloc[-1])

    for i in range(periods):
        feat_df = _create_xgb_features(ts_df)
        if feat_df.empty:
            break
        last_features = feat_df[feature_cols].iloc[[-1]]
        pred = max(0, float(model.predict(last_features)[0]))

        next_date = last_date + timedelta(days=i + 1)
        predictions.append({"ds": next_date.isoformat(), "yhat": round(pred, 2)})

        # Append prediction to ts_df for rolling features
        new_row = pd.DataFrame({"ds": [next_date], "y": [pred]})
        ts_df = pd.concat([ts_df, new_row], ignore_index=True)

    forecast_df = pd.DataFrame(predictions)
    return {
        "model": "XGBoost",
        "periods": periods,
        "forecast": predictions,
        "summary": _summarize_forecast(forecast_df, periods),
    }


# ── Master Forecast API ───────────────────────────────────────────────────────

def generate_full_forecast(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Full forecasting pipeline:
    1. Prepare time series data
    2. Train Prophet + XGBoost
    3. Generate forecasts for 30, 90, 365 days
    4. Return ensemble results with business summaries
    """
    logger.info("Starting full forecasting pipeline")

    ts_df = prepare_forecasting_data(records)
    if ts_df.empty or len(ts_df) < 14:
        return {"error": "Insufficient sales data for forecasting. Need at least 14 days."}

    results = {"data_points": len(ts_df)}

    # Train models
    if PROPHET_AVAILABLE:
        prophet_train = train_prophet(ts_df)
        results["prophet_training"] = prophet_train

    xgb_train = train_xgb_forecast(ts_df)
    results["xgb_training"] = xgb_train

    # Generate forecasts
    forecasts = {}

    # 30-day (next month)
    if PROPHET_AVAILABLE and os.path.exists(PROPHET_MODEL_PATH):
        forecasts["next_30_days"] = forecast_prophet(30)
    elif _STATSMODELS_AVAILABLE:
        forecasts["next_30_days"] = forecast_arima(ts_df, 30)
    else:
        forecasts["next_30_days"] = forecast_xgb(30)

    # 90-day (next quarter)
    if PROPHET_AVAILABLE and os.path.exists(PROPHET_MODEL_PATH):
        forecasts["next_90_days"] = forecast_prophet(90)
    elif _STATSMODELS_AVAILABLE:
        forecasts["next_90_days"] = forecast_arima(ts_df, 90)
    else:
        forecasts["next_90_days"] = forecast_xgb(90)

    # 365-day (next year)
    if PROPHET_AVAILABLE and os.path.exists(PROPHET_MODEL_PATH):
        forecasts["next_365_days"] = forecast_prophet(365)
    elif _STATSMODELS_AVAILABLE:
        forecasts["next_365_days"] = forecast_arima(ts_df, 180)
    else:
        forecasts["next_365_days"] = forecast_xgb(180)

    results["forecasts"] = forecasts
    results["business_summary"] = _build_business_summary(forecasts)
    results["generated_at"] = datetime.now(timezone.utc).isoformat()

    return results


def _summarize_forecast(forecast_df: pd.DataFrame, periods: int) -> Dict[str, Any]:
    """Compute summary statistics from a forecast DataFrame."""
    if forecast_df.empty:
        return {}
    yhat = forecast_df["yhat"].clip(lower=0)
    return {
        "total_predicted_revenue": round(float(yhat.sum()), 2),
        "avg_daily_revenue": round(float(yhat.mean()), 2),
        "max_day": round(float(yhat.max()), 2),
        "min_day": round(float(yhat.min()), 2),
        "peak_date": str(forecast_df.loc[yhat.idxmax(), "ds"]) if not forecast_df.empty else None,
    }


def _build_business_summary(forecasts: Dict[str, Any]) -> Dict[str, Any]:
    """Extract key business forecast numbers for the dashboard."""
    summary = {}

    for key, label in [("next_30_days", "next_month"), ("next_90_days", "next_quarter"), ("next_365_days", "next_year")]:
        fc = forecasts.get(key, {})
        s = fc.get("summary", {})
        summary[label] = {
            "total_revenue": s.get("total_predicted_revenue", 0),
            "avg_daily": s.get("avg_daily_revenue", 0),
            "peak": s.get("peak_date"),
        }

    return summary
