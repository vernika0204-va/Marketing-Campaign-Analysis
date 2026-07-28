import streamlit as st
from pathlib import Path
import pandas as pd

from src import models as model_utils
from src.predictor import load_classifier_assets, predict_no_show
from src.forecasting import load_best_forecast_model, load_daily_appointment_series, predict_demand

st.set_page_config(layout="wide", page_title="CER No-Show & Forecasting")

st.title("Medical Appointment No-Show Prediction & Demand Forecasting")

MODEL_DIR = Path("models")
FORECAST_MODELS = list(MODEL_DIR.glob("forecast_best_*.joblib"))


def load_model_if_exists(path: Path):
    if path.exists():
        try:
            return model_utils.load_model(str(path))
        except Exception as exc:
            st.error(f"Failed to load {path.name}: {exc}")
    return None


with st.spinner("Checking model availability..."):
    classifier_assets = load_classifier_assets(str(MODEL_DIR))
    no_show_model = classifier_assets.get("model")
    forecast_model = load_model_if_exists(FORECAST_MODELS[0]) if FORECAST_MODELS else None


tabs = st.tabs(["No-show Predictor", "Demand Forecaster", "Data & Notes"])

with tabs[0]:
    st.header("No-show Risk Predictor")
    st.write("Enter patient details and appointment context to estimate no-show risk.")

    if no_show_model is None:
        st.warning("No no-show model found in models/. Run `python -m src.train_classifier` first.")

    with st.form("predict_form"):
        age = st.number_input("Age", min_value=0, max_value=120, value=35)
        specialty = st.text_input("Specialty", value="Physiotherapy")
        place = st.text_input("City / Place", value="Unknown")
        hipertension = st.selectbox("Hypertension", [0, 1])
        diabetes = st.selectbox("Diabetes", [0, 1])
        alcoholism = st.selectbox("Alcoholism", [0, 1])
        handcap = st.selectbox("Disability", [0, 1])
        scholarship = st.selectbox("Scholarship", [0, 1])
        sms_received = st.selectbox("SMS received", [0, 1])
        submit = st.form_submit_button("Predict")

    if submit:
        if no_show_model is None:
            st.error("No model loaded. Train the classifier first.")
        else:
            with st.spinner("Predicting risk..."):
                row = {
                    "age": age,
                    "specialty": specialty,
                    "place": place,
                    "Hipertension": hipertension,
                    "Diabetes": diabetes,
                    "Alcoholism": alcoholism,
                    "Handcap": handcap,
                    "Scholarship": scholarship,
                    "SMSreceived": sms_received,
                }
                try:
                    score = predict_no_show(row, classifier_assets)
                    st.metric("No-show risk score", f"{score:.3f}")
                    st.info("Higher values indicate higher risk of no-show.")
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")

with tabs[1]:
    st.header("Demand Forecaster")
    st.write("Generate a short-term appointment demand forecast from saved model artifacts.")
    days = st.number_input("Forecast horizon (days)", min_value=7, max_value=365, value=30)

    if forecast_model is None:
        st.warning("No forecasting model found in models/. Run `python -m src.train_forecaster` first.")
    else:
        st.success(f"Forecast model loaded: {FORECAST_MODELS[0].name}")
        with st.spinner("Loading history and generating forecast..."):
            try:
                history = load_daily_appointment_series()
                forecast_model, model_type = load_best_forecast_model(str(MODEL_DIR))
                forecast_values = predict_demand(forecast_model, days, history)
                forecast_index = pd.date_range(start=history.index.max() + pd.Timedelta(days=1), periods=days, freq="D")
                forecast_df = pd.DataFrame({"date": forecast_index, "forecast_count": forecast_values})

                st.subheader("Historical daily appointments")
                st.line_chart(history.rename("count"))

                st.subheader(f"{days}-day forecast ({model_type.upper()})")
                st.line_chart(forecast_df.set_index("date"))

                st.dataframe(forecast_df)
            except Exception as exc:
                st.error(f"Forecast generation failed: {exc}")

    if st.button("Refresh model availability"):
        st.experimental_rerun()

with tabs[2]:
    st.header("Data & Notes")
    st.write("Place dataset in the `data/appointments.csv` path. See README for details.")
    data_path = Path("data/appointments.csv")
    if data_path.exists():
        df = pd.read_csv(data_path, nrows=100)
        st.dataframe(df)
    else:
        st.warning("Dataset not found at data/appointments.csv")
