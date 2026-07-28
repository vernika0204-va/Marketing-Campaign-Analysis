"""Model training and serialization helpers."""
import os
from typing import Any
import joblib


def save_model(model: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str) -> Any:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)


if __name__ == "__main__":
    print("models module: save/load helpers")