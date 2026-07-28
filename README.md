# Medical Appointment No-Show Prediction & Demand Forecasting

Project scaffold for the CER no-show prediction and demand forecasting project.

Overview
- Two ML systems: no-show binary classification and daily demand forecasting.
- Streamlit app with two tabs for prediction and forecasting.

Setup
1. Create a Python environment (recommended: 3.9+)
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create the data folder and place the dataset in `data/appointments.csv`.

```bash
mkdir data
```

Run
- Exploratory notebooks are in `notebooks/`.
- To train the no-show model:

```bash
python -m src.train_classifier
```

- To train the demand forecasting model:

```bash
python -m src.train_forecaster
```

- To launch the Streamlit app:

```bash
streamlit run app.py
```

Notes
- The app will load saved models from `models/` if available.
- Training requires the dataset at `data/appointments.csv`.

Notes
- This repository contains skeleton scripts and a Streamlit app stub to be filled
  out with modeling code. Follow notebooks for detailed EDA and modeling steps.