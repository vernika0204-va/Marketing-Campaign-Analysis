"""Prediction utilities for the no-show classifier."""
from pathlib import Path
from typing import Dict, Any

import pandas as pd

from src.data_processing import fill_missing_values, create_age_bins, create_temporal_features, encode_categoricals
from src.models import load_model


def load_classifier_assets(model_dir: str = "models") -> Dict[str, Any]:
    model_dir = Path(model_dir)
    assets = {
        "model": None,
        "scaler": None,
        "info": None,
    }

    info_path = model_dir / "no_show_training_info.joblib"
    if info_path.exists():
        assets["info"] = load_model(str(info_path))

    scaler_path = model_dir / "scaler.joblib"
    if scaler_path.exists():
        assets["scaler"] = load_model(str(scaler_path))

    model_files = sorted(model_dir.glob("no_show_*.joblib"))
    model_files = [p for p in model_files if p.name != "no_show_training_info.joblib"]
    if model_files:
        assets["model"] = load_model(str(model_files[0]))

    return assets


def prepare_no_show_row(row: Dict[str, Any], info: Dict[str, Any]) -> pd.DataFrame:
    df = pd.DataFrame([row])
    df = fill_missing_values(df)
    if "appointment_date_continuous" in df.columns:
        df = create_temporal_features(df, date_col="appointment_date_continuous")
    df = create_age_bins(df)

    top_categories = info.get("top_categories", {})
    categorical_cols = list(top_categories.keys())
    if categorical_cols:
        df = encode_categoricals(df, categorical_cols=categorical_cols, top_categories=top_categories)

    feature_columns = info.get("feature_columns", [])
    df = df.reindex(columns=feature_columns, fill_value=0)

    return df


def predict_no_show(row: Dict[str, Any], assets: Dict[str, Any]) -> float:
    model = assets.get("model")
    scaler = assets.get("scaler")
    info = assets.get("info")
    if model is None or scaler is None or info is None:
        raise ValueError("Missing classifier assets. Ensure model, scaler, and training info are available.")

    df = prepare_no_show_row(row, info)
    numeric_cols = [c for c in df.columns if df[c].dtype.kind in "if"]
    X = df[numeric_cols]
    X_scaled = scaler.transform(X)
    proba = model.predict_proba(X_scaled)[0, 1]
    return float(proba)
