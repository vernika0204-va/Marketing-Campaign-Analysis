"""Data loading and preprocessing utilities.

Place dataset CSV at `data/appointments.csv` before running.
Provides feature engineering helpers for both classification and forecasting tasks.
"""
import os
from typing import Tuple, List, Optional
import pandas as pd
import numpy as np


def load_data(path: str = "data/appointments.csv") -> pd.DataFrame:
    """Load CSV into a DataFrame.

    Raises FileNotFoundError if file is missing so callers can handle it.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}. Download and place it there.")
    df = pd.read_csv(path)
    return df


def basic_preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Lightweight preprocessing: parse dates and normalize target/columns."""
    df = df.copy()
    # Parse date column
    if "appointment_date_continuous" in df.columns:
        df["appointment_date_continuous"] = pd.to_datetime(df["appointment_date_continuous"], errors="coerce")

    # Normalize target into `no_show_flag` (1 = no-show)
    if "no_show" in df.columns:
        if df["no_show"].dtype == object:
            df["no_show_flag"] = df["no_show"].str.lower().map({"yes": 1, "no": 0})
        else:
            df["no_show_flag"] = df["no_show"]

    return df


def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill common missing values with simple, reproducible strategies."""
    df = df.copy()
    # Age: fill with median and create missing flag
    if "age" in df.columns:
        df["age_missing"] = df["age"].isna().astype(int)
        median_age = int(df["age"].median(skipna=True)) if df["age"].notna().any() else 35
        df["age"] = df["age"].fillna(median_age)

    # Categorical: specialty, place, disability
    for c in ["specialty", "place", "disability"]:
        if c in df.columns:
            df[c] = df[c].fillna("Unknown")

    # Weather columns: fill numeric weather features with median
    weather_cols = [c for c in df.columns if any(k in c.lower() for k in ["temp", "rain", "heat", "intensity"]) ]
    for c in weather_cols:
        df[c] = df[c].fillna(df[c].median() if df[c].dtype.kind in "fi" else 0)

    # Binary health columns: ensure 0/1 and fillna with 0
    health_cols = ["Hipertension", "Diabetes", "Alcoholism", "Handcap", "Scholarship", "SMSreceived"]
    for c in health_cols:
        if c in df.columns:
            df[c] = df[c].fillna(0).astype(int)

    return df


def create_temporal_features(df: pd.DataFrame, date_col: str = "appointment_date_continuous") -> pd.DataFrame:
    df = df.copy()
    if date_col not in df.columns:
        return df
    dt = pd.to_datetime(df[date_col], errors="coerce")
    df["appt_dayofweek"] = dt.dt.dayofweek
    df["appt_month"] = dt.dt.month
    df["appt_day"] = dt.dt.day
    df["appt_weekofyear"] = dt.dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["appt_dayofweek"].isin([5,6])).astype(int)
    return df


def create_age_bins(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "age" in df.columns:
        df["age_under_12"] = (df["age"] < 12).astype(int)
        df["age_over_60"] = (df["age"] >= 60).astype(int)
    return df


def encode_categoricals(df: pd.DataFrame, categorical_cols: Optional[List[str]] = None, top_categories: Optional[dict] = None, top_n: int = 20) -> pd.DataFrame:
    """One-hot encode selected categorical columns using pandas.get_dummies.

    Keep reasonable cardinality; large-cardinality columns should be frequency-encoded by caller.
    `top_categories` may be provided as a mapping of allowed categories per column.
    """
    df = df.copy()
    if categorical_cols is None:
        categorical_cols = [c for c in df.columns if df[c].dtype == object]
    top_categories = top_categories or {}
    for c in categorical_cols:
        if c not in df.columns:
            continue
        if c in top_categories and top_categories[c] is not None:
            top = top_categories[c]
        else:
            top = df[c].value_counts().nlargest(top_n).index
        df[c] = df[c].where(df[c].isin(top), other="Other")
    df = pd.get_dummies(df, columns=categorical_cols, dummy_na=False, drop_first=False)
    return df


def prepare_classification_dataset(df: pd.DataFrame, target_col: str = "no_show_flag", drop_columns: Optional[List[str]] = None) -> Tuple[pd.DataFrame, pd.Series]:
    """Full prepare pipeline returning X, y for classifier training.

    - basic_preprocess
    - fill_missing_values
    - create temporal and age features
    - encode categoricals
    - drop obvious identifiers
    """
    df = basic_preprocess(df)
    df = fill_missing_values(df)
    df = create_temporal_features(df)
    df = create_age_bins(df)

    # Standardize binary health flags if present
    for c in ["Hipertension", "Diabetes", "Alcoholism", "Handcap", "Scholarship", "SMSreceived"]:
        if c in df.columns:
            df[c] = df[c].astype(int)

    # Drop identifier-like columns
    default_drop = ["patient_id", "id", "appointment_id"]
    if drop_columns:
        default_drop += drop_columns
    for c in default_drop:
        if c in df.columns:
            df = df.drop(columns=c)

    # Ensure target exists and normalize if needed
    if target_col not in df.columns:
        if target_col == "no_show_flag" and "no_show" in df.columns:
            if df["no_show"].dtype == object:
                df["no_show_flag"] = df["no_show"].str.lower().map({"yes": 1, "no": 0})
            else:
                df["no_show_flag"] = df["no_show"]
        else:
            raise KeyError(f"Target column {target_col} not in DataFrame")

    y = df[target_col].fillna(0).astype(int)

    # Drop original appointment date after feature engineering; scaler cannot handle datetime.
    if "appointment_date_continuous" in df.columns:
        df = df.drop(columns=["appointment_date_continuous"])

    # Remove any target columns from features
    X = df.drop(columns=[target_col], errors="ignore")
    if "no_show" in X.columns:
        X = X.drop(columns=["no_show"])

    # Choose categorical columns to encode (object dtype)
    cat_cols = [c for c in X.select_dtypes(include=[object]).columns]
    top_categories = {
        c: X[c].value_counts().nlargest(20).index.tolist()
        for c in cat_cols
    }
    if cat_cols:
        X = encode_categoricals(X, categorical_cols=cat_cols, top_categories=top_categories)

    # Cast bools to int and fill any remaining numeric NaNs
    bool_cols = X.select_dtypes(include=["bool"]).columns.tolist()
    if bool_cols:
        X[bool_cols] = X[bool_cols].astype(int)

    X = X.fillna(-1)

    return X, y, top_categories


def prepare_time_series_aggregate(df: pd.DataFrame, date_col: str = "appointment_date_continuous", groupby: Optional[List[str]] = None) -> pd.DataFrame:
    """Aggregate appointments to daily counts. If `groupby` is provided, returns a MultiIndex DataFrame with daily counts per group."""
    df = df.copy()
    if date_col not in df.columns:
        df[date_col] = pd.to_datetime(df.get(date_col, df.columns[0]), errors="coerce")
    df[date_col] = pd.to_datetime(df[date_col])
    df["date"] = df[date_col].dt.floor("D")
    if groupby:
        agg = df.groupby(["date"] + groupby).size().rename("count").reset_index()
        pivot = agg.pivot_table(index="date", columns=groupby, values="count", fill_value=0)
        # ensure daily frequency
        pivot = pivot.asfreq("D").fillna(0)
        return pivot
    else:
        daily = df.groupby("date").size().rename("count")
        daily = daily.asfreq("D").fillna(0)
        return daily


def train_test_split_time_series(df: pd.DataFrame, date_col: str = "appointment_date_continuous", test_size_days: int = 30) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = df.sort_values(date_col)
    max_date = df[date_col].max()
    cutoff = max_date - pd.Timedelta(days=test_size_days)
    train = df[df[date_col] <= cutoff].copy()
    test = df[df[date_col] > cutoff].copy()
    return train, test


if __name__ == "__main__":
    print("data_processing module: helper functions for loading, preprocessing, and feature engineering")