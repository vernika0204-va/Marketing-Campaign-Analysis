"""Demand forecasting trainer.

Supports daily aggregation and two model baselines:
- SARIMAX (statsmodels) as an interpretable baseline
- LightGBM regressor on lag features as a flexible ML baseline

Saves the best model to `models/forecast_best.joblib`.
"""
from pathlib import Path
import logging
from typing import Tuple, Optional

import numpy as np
import pandas as pd

from src.data_processing import load_data, basic_preprocess, prepare_time_series_aggregate
from src.models import save_model

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from lightgbm import LGBMRegressor


def create_lag_features(series: pd.Series, lags: int = 14) -> pd.DataFrame:
    df = pd.DataFrame({"y": series})
    for lag in range(1, lags + 1):
        df[f"lag_{lag}"] = df["y"].shift(lag)
    df = df.dropna()
    return df


def train_test_split_series(series: pd.Series, test_size_days: int = 30) -> Tuple[pd.Series, pd.Series]:
    series = series.sort_index()
    if len(series) <= test_size_days:
        raise ValueError("Series too short for requested test_size_days")
    train = series.iloc[:-test_size_days]
    test = series.iloc[-test_size_days:]
    return train, test


def evaluate_forecast(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    # Use sqrt of MSE for compatibility with scikit-learn versions that do not support squared=False.
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    r2 = r2_score(y_true, y_pred)
    return {"mae": mae, "rmse": rmse, "mape": mape, "r2": r2}


def fit_sarimax(train: pd.Series, test: pd.Series, order=(2,1,1)) -> Tuple[object, np.ndarray]:
    model = SARIMAX(train, order=order, enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False)
    preds = res.forecast(steps=len(test))
    return res, preds.values


def fit_lgbm(train: pd.Series, test: pd.Series, lags: int = 14) -> Tuple[object, np.ndarray]:
    df_train = create_lag_features(train, lags=lags)
    df_test = create_lag_features(pd.concat([train.tail(lags), test]), lags=lags)

    X_train = df_train.drop(columns=["y"]).values
    y_train = df_train["y"].values
    X_test = df_test.drop(columns=["y"]).values
    y_test = df_test["y"].values

    model = LGBMRegressor(n_estimators=500)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    # Align preds to match test index (last len(test) rows of df_test)
    preds = preds[-len(test):]
    return model, preds


def main(test_size_days: int = 30, groupby: Optional[list] = None):
    logging.basicConfig(level=logging.INFO)
    try:
        df = load_data()
    except FileNotFoundError as exc:
        logging.error(exc)
        return
    df = basic_preprocess(df)

    # Aggregate
    if groupby:
        pivot = prepare_time_series_aggregate(df, groupby=groupby)
        # For simplicity, train on overall total (sum across groups)
        series = pivot.sum(axis=1)
    else:
        series = prepare_time_series_aggregate(df)

    train, test = train_test_split_series(series, test_size_days=test_size_days)

    # Fit SARIMAX
    try:
        sar_res, sar_preds = fit_sarimax(train, test)
        sar_metrics = evaluate_forecast(test.values, sar_preds)
        logging.info(f"SARIMAX metrics: {sar_metrics}")
    except Exception as e:
        logging.warning(f"SARIMAX failed: {e}")
        sar_res, sar_preds, sar_metrics = None, None, {"mape": np.inf}

    # Fit LightGBM on lag features
    try:
        lgbm_res, lgbm_preds = fit_lgbm(train, test, lags=14)
        lgbm_metrics = evaluate_forecast(test.values, lgbm_preds)
        logging.info(f"LightGBM metrics: {lgbm_metrics}")
    except Exception as e:
        logging.warning(f"LightGBM failed: {e}")
        lgbm_res, lgbm_preds, lgbm_metrics = None, None, {"mape": np.inf}

    # Choose best by MAPE
    best_model = None
    if sar_metrics.get("mape", np.inf) <= lgbm_metrics.get("mape", np.inf):
        best_model = ("sarimax", sar_res, sar_metrics)
    else:
        best_model = ("lgbm", lgbm_res, lgbm_metrics)

    if best_model and best_model[1] is not None:
        out_dir = Path("models")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"forecast_best_{best_model[0]}.joblib"
        save_model(best_model[1], str(out_path))
        logging.info(f"Saved best forecaster to {out_path}")
    else:
        logging.warning("No forecaster could be trained successfully.")


if __name__ == "__main__":
    main()
