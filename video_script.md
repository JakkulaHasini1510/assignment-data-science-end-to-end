# 3-Minute Video Script

## 1. Introduction

"This project is an end-to-end sales forecasting backend. It predicts the next 8 weeks of sales for every state using historical Excel data."

## 2. Show Project Structure

"The code is organized like a real backend service: data loading, feature engineering, model training, model selection, reports, and a FastAPI API."

Show:

```text
src/forecasting
src/api
train.py
reports/model_comparison.csv
models/registry.json
```

## 3. Training

Run:

```bash
python train.py --data data\raw\sales_data.xlsx
```

Say:

"The pipeline handles missing weekly dates, interpolates missing sales values, creates lag features t-1, t-7, t-30, rolling mean and standard deviation, date features, and a US holiday flag. It uses the final 8 weeks as validation, so there is no future leakage."

## 4. Model Comparison

Open:

```text
reports/model_comparison.csv
```

Say:

"For each state, SARIMA, Prophet, XGBoost, and LSTM are trained and evaluated using RMSE, MAE, and MAPE. The lowest RMSE model is selected automatically per state."

## 5. API Demo

Run:

```bash
uvicorn src.api.main:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

Demo:

```text
GET /health
GET /states
GET /metrics
GET /forecast?weeks=8
GET /forecast/{state}?weeks=8
```

## 6. Closing

"This completes the assignment requirements: multiple forecasting algorithms, feature engineering, time-series validation, automatic best-model selection, and prediction serving through a REST API."
