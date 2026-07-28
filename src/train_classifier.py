"""Skeleton training script for no-show classifier.

Usage:
    python -m src.train_classifier
"""
from pathlib import Path
import logging

from src.data_processing import prepare_classification_dataset, load_data
from src.models import save_model

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


def evaluate_model(name, model, X_test, y_test):
    probs = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else model.predict(X_test)
    preds = (probs >= 0.5).astype(int)
    auc = roc_auc_score(y_test, probs)
    f1 = f1_score(y_test, preds)
    report = classification_report(y_test, preds)
    cm = confusion_matrix(y_test, preds)
    logging.info(f"{name} AUC={auc:.4f} F1={f1:.4f}")
    return {"auc": auc, "f1": f1, "report": report, "confusion_matrix": cm}


def main():
    logging.basicConfig(level=logging.INFO)
    try:
        df = load_data()
    except FileNotFoundError as exc:
        logging.error(exc)
        return
    X, y, top_categories = prepare_classification_dataset(df)
    training_info = {
        "feature_columns": X.columns.tolist(),
        "categorical_columns": list(top_categories.keys()),
        "top_categories": top_categories,
    }

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Simple scaling for logistic regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Handle class imbalance with SMOTE for tree models optionally
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train, y_train)

    models = {
        "logreg": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "rf": RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=42),
        "xgb": XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)
    }

    results = {}
    best_metric = -1
    best = None
    for name, m in models.items():
        if name == "logreg":
            m.fit(X_train_scaled, y_train)
            res = evaluate_model(name, m, X_test_scaled, y_test)
        else:
            # use resampled data for tree models
            m.fit(X_res, y_res)
            res = evaluate_model(name, m, X_test, y_test)
        results[name] = res
        score = res["f1"]
        if score > best_metric:
            best_metric = score
            best = (name, m)

    logging.info("Model results summary:")
    for n, r in results.items():
        logging.info(f"{n}: AUC={r['auc']:.4f} F1={r['f1']:.4f}")

    if best:
        name, model_obj = best
        out_dir = Path("models")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"no_show_{name}.joblib"
        save_model(model_obj, str(out_path))
        save_model(scaler, str(out_dir / "scaler.joblib"))
        save_model(training_info, str(out_dir / "no_show_training_info.joblib"))
        logging.info(f"Saved best model ({name}), scaler, and training metadata to {out_dir}")


if __name__ == "__main__":
    main()
