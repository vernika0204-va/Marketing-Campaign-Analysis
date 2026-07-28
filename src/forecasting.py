"""Forecasting utilities for the demand forecaster."""
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from src.data_processing import load_data, basic_preprocess, prepare_time_series_aggregate
from src.models import load_model


def load_best_forecast_model(model_dir: str = "models") -> Tuple[object, str]:
    """Load the best saved forecast model and return model object plus model type."""
    model_dir = Path(model_dir)
    model_files = sorted(model_dir.glob("forecast_best_*.joblib"))
    if not model_files:
        raise FileNotFoundError("No forecast model found in models/. Train with `python -m src.train_forecaster`.")
    best_path = model_files[0]
    model_type = best_path.stem.replace("forecast_best_", "")
    model = load_model(str(best_path))
    return model, model_type


def load_daily_appointment_series() -> pd.Series:
    df = load_data()
    df = basic_preprocess(df)
    series = prepare_time_series_aggregate(df)
    return series


def predict_demand(model: object, horizon: int, history: pd.Series, lags: int = 14) -> np.ndarray:
    """Predict the next `horizon` daily demand values from the trained model."""
    if hasattr(model, "forecast"):
        preds = model.forecast(steps=horizon)
        return np.array(preds, dtype=float)

    if hasattr(model, "predict"):
        values = history.astype(float).tolist()
        predictions = []
        for _ in range(horizon):
            if len(values) < lags:
                raise ValueError("Not enough history to generate lag features for prediction.")
            x = np.array(values[-lags:], dtype=float).reshape(1, -1)
            next_value = model.predict(x)[0]
            predictions.append(float(next_value))
            values.append(next_value)
        return np.array(predictions, dtype=float)

    raise TypeError("Forecast model does not support prediction or forecasting.")


if __name__ == "__main__":
    print("forecasting module: load and predict future daily demand")
