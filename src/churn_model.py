"""
churn_model.py
--------------
Train, evaluate, and serve a customer churn prediction model.
Uses XGBoost with SHAP explainability so every prediction has a reason.

Features expected in the dataset:
  - tenure_months, monthly_charges, total_charges
  - num_products, support_tickets_last_90d
  - last_login_days_ago, email_open_rate, contract_type
  - payment_method, churned (target, 0/1)
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, roc_auc_score,
    precision_recall_curve, confusion_matrix
)
from xgboost import XGBClassifier
import shap

MODELS_DIR  = Path(__file__).parent.parent / "data" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [
    "tenure_months", "monthly_charges", "total_charges",
    "num_products", "support_tickets_last_90d",
    "last_login_days_ago", "email_open_rate",
    "contract_type_encoded", "payment_method_encoded",
]


# ── Sample data generator (for demo when no real data available) ───────────────

def generate_sample_data(n: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Generate realistic synthetic customer data for demo purposes."""
    rng = np.random.default_rng(seed)

    df = pd.DataFrame({
        "customer_id":              [f"CUST_{i:05d}" for i in range(n)],
        "tenure_months":            rng.integers(1, 72, n),
        "monthly_charges":          rng.uniform(20, 120, n).round(2),
        "total_charges":            rng.uniform(50, 8000, n).round(2),
        "num_products":             rng.integers(1, 5, n),
        "support_tickets_last_90d": rng.integers(0, 10, n),
        "last_login_days_ago":      rng.integers(0, 180, n),
        "email_open_rate":          rng.uniform(0, 1, n).round(3),
        "contract_type":            rng.choice(["Month-to-Month", "One Year", "Two Year"], n),
        "payment_method":           rng.choice(["Credit Card", "Bank Transfer", "Electronic Check"], n),
    })

    # Simulate churn probability based on realistic signals
    churn_score = (
        (df["last_login_days_ago"] / 180) * 0.30 +
        (df["support_tickets_last_90d"] / 10) * 0.25 +
        (1 - df["email_open_rate"]) * 0.15 +
        (df["contract_type"] == "Month-to-Month").astype(float) * 0.20 +
        rng.uniform(0, 0.1, n)
    )
    df["churned"] = (churn_score > 0.45).astype(int)
    return df


# ── Preprocessing ─────────────────────────────────────────────────────────────

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Encode categoricals and return model-ready DataFrame."""
    df = df.copy()
    le_contract = LabelEncoder()
    le_payment  = LabelEncoder()
    df["contract_type_encoded"]  = le_contract.fit_transform(df["contract_type"])
    df["payment_method_encoded"] = le_payment.fit_transform(df["payment_method"])

    # Save encoders for inference
    enc_path = MODELS_DIR / "encoders.pkl"
    with open(enc_path, "wb") as f:
        pickle.dump({"contract": le_contract, "payment": le_payment}, f)

    return df


# ── Training ──────────────────────────────────────────────────────────────────

def train_model(df: pd.DataFrame) -> dict:
    """
    Train XGBoost churn model.
    Returns dict with model, metrics, and feature importances.
    """
    df = preprocess(df)
    X = df[FEATURE_COLS]
    y = df["churned"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=(y == 0).sum() / (y == 1).sum(),
        random_state=42,
        eval_metric="logloss",
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "roc_auc":          round(roc_auc_score(y_test, y_proba), 4),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "trained_at":       datetime.now().isoformat(),
        "n_samples":        len(df),
        "churn_rate":       round(y.mean(), 4),
    }

    # SHAP explainability
    explainer       = shap.TreeExplainer(model)
    shap_values     = explainer.shap_values(X_test)
    feature_importance = dict(zip(
        FEATURE_COLS,
        [round(float(v), 4) for v in np.abs(shap_values).mean(axis=0)]
    ))

    # Save model
    model_path = MODELS_DIR / "churn_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    metrics_path = MODELS_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump({**metrics, "feature_importance": feature_importance}, f, indent=2)

    print(f"  Model saved → {model_path}")
    print(f"  ROC-AUC: {metrics['roc_auc']}")
    return {"model": model, "metrics": metrics, "feature_importance": feature_importance}


# ── Inference ─────────────────────────────────────────────────────────────────

def load_model():
    """Load saved model and encoders."""
    model_path = MODELS_DIR / "churn_model.pkl"
    enc_path   = MODELS_DIR / "encoders.pkl"

    if not model_path.exists():
        raise FileNotFoundError("No trained model found. Run train_model() first.")

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(enc_path, "rb") as f:
        encoders = pickle.load(f)
    return model, encoders


def predict_churn(customer_data: dict, model=None, encoders=None) -> dict:
    """
    Predict churn probability for a single customer.

    Args:
        customer_data: dict with customer features
        model, encoders: pre-loaded objects (loads from disk if None)

    Returns:
        dict with churn_probability, risk_tier, top_risk_factors
    """
    if model is None or encoders is None:
        model, encoders = load_model()

    row = pd.DataFrame([customer_data])
    row["contract_type_encoded"]  = encoders["contract"].transform(row["contract_type"])
    row["payment_method_encoded"] = encoders["payment"].transform(row["payment_method"])

    proba = model.predict_proba(row[FEATURE_COLS])[0][1]

    if proba >= 0.7:
        risk_tier = "High"
    elif proba >= 0.4:
        risk_tier = "Medium"
    else:
        risk_tier = "Low"

    # SHAP for this prediction
    explainer   = shap.TreeExplainer(model)
    shap_vals   = explainer.shap_values(row[FEATURE_COLS])[0]
    factors     = sorted(
        zip(FEATURE_COLS, shap_vals),
        key=lambda x: abs(x[1]), reverse=True
    )[:3]
    top_factors = [{"feature": f, "impact": round(float(v), 4)} for f, v in factors]

    return {
        "customer_id":       customer_data.get("customer_id", "unknown"),
        "churn_probability": round(float(proba), 4),
        "risk_tier":         risk_tier,
        "top_risk_factors":  top_factors,
    }


def score_all_customers(df: pd.DataFrame, model=None, encoders=None) -> pd.DataFrame:
    """Score an entire customer DataFrame and return with risk columns added."""
    if model is None or encoders is None:
        model, encoders = load_model()

    df_proc = df.copy()
    df_proc["contract_type_encoded"]  = encoders["contract"].transform(df_proc["contract_type"])
    df_proc["payment_method_encoded"] = encoders["payment"].transform(df_proc["payment_method"])

    probas = model.predict_proba(df_proc[FEATURE_COLS])[:, 1]
    df["churn_probability"] = probas.round(4)
    df["risk_tier"] = pd.cut(
        probas, bins=[0, 0.4, 0.7, 1.0],
        labels=["Low", "Medium", "High"]
    )
    return df.sort_values("churn_probability", ascending=False)
