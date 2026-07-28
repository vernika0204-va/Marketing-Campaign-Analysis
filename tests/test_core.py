import os
import tempfile
import pandas as pd
import numpy as np

from src import data_processing as dp
from src import models as mutils


def make_sample_df():
    dates = pd.date_range("2021-01-01", periods=10, freq="D")
    df = pd.DataFrame({
        "appointment_date_continuous": dates,
        "age": [25, 34, np.nan, 12, 67, 45, 23, 54, 33, 29],
        "no_show": ["no", "yes", "no", "no", "yes", "no", "no", "yes", "no", "no"],
        "specialty": ["Physio"] * 10,
        "place": ["CityA"] * 10,
        "Hipertension": [0, 1, 0, 0, 1, 0, 0, 1, 0, 0]
    })
    return df


def test_prepare_classification_dataset():
    df = make_sample_df()
    X, y, top_categories = dp.prepare_classification_dataset(df)
    assert "age_under_12" in X.columns or "age_over_60" in X.columns
    assert len(X) == len(y)
    assert isinstance(top_categories, dict)


def test_prepare_time_series_aggregate():
    df = make_sample_df()
    series = dp.prepare_time_series_aggregate(df)
    assert isinstance(series, pd.Series)
    assert series.sum() == 10


class DummyModel:
    def predict_proba(self, X):
        return np.tile(np.array([0.15, 0.85]), (X.shape[0], 1))


def test_predict_no_show_with_dummy_assets():
    from sklearn.preprocessing import StandardScaler
    from src.predictor import predict_no_show

    dummy_scaler = StandardScaler()
    dummy_scaler.fit(np.array([[20, 0, 0, 0, 0, 0, 0, 0, 0], [40, 1, 1, 0, 0, 1, 1, 0, 0]]))

    assets = {
        "model": DummyModel(),
        "scaler": dummy_scaler,
        "info": {
            "feature_columns": ["age", "Hipertension", "Diabetes", "Alcoholism", "Handcap", "Scholarship", "SMSreceived", "age_under_12", "age_over_60"],
            "top_categories": {}
        }
    }
    row = {
        "age": 30,
        "specialty": "Physiotherapy",
        "place": "CityA",
        "Hipertension": 0,
        "Diabetes": 0,
        "Alcoholism": 0,
        "Handcap": 0,
        "Scholarship": 0,
        "SMSreceived": 1,
    }
    score = predict_no_show(row, assets)
    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0


def test_save_and_load_model(tmp_path):
    obj = {"a": 1}
    out = tmp_path / "models"
    out.mkdir()
    p = out / "test_model.joblib"
    mutils.save_model(obj, str(p))
    loaded = mutils.load_model(str(p))
    assert loaded == obj
