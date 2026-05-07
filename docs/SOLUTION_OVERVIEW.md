# Solution Overview

## Business Goal

Forecast the next 8 weeks of sales for every state using historical sales data, then expose those forecasts through a REST API.

## Data Handling

The supplied Google Sheet is downloaded as `data/raw/sales_data.xlsx`. The Excel loader standardizes the input into three columns:

- `date`
- `state`
- `sales`

For the supplied sheet, `Total` is mapped to `sales`; `Category` is retained in the raw file but not used because the assignment asks for state-level forecasts.

The pipeline groups duplicate state-date rows, converts the data into weekly state-level series, fills missing weekly dates, and imputes missing sales values with time interpolation followed by forward/backward fill.

## Feature Engineering

The XGBoost model receives explicit supervised-learning features:

- Lag features: `lag_1`, `lag_7`, `lag_30`
- Rolling mean and standard deviation: 4, 8, and 12 week windows
- Calendar features: day of week, month, ISO week, year
- Holiday flag using the `holidays` library

Lag and rolling features are shifted so the target week is never used to predict itself.

## Validation Design

The final 8 weeks are used as validation. This mirrors the production forecast horizon and avoids leakage from future observations.

## Models

The training loop evaluates four model families per state:

- SARIMA for classical trend and seasonality
- Prophet for trend and yearly seasonality
- XGBoost for lag-based machine learning forecasts
- LSTM for neural sequence modeling

Each model is scored with RMSE, MAE, and MAPE. The lowest RMSE model is selected separately for each state.

## Serving Layer

FastAPI exposes:

- `/health`
- `/states`
- `/metrics`
- `/forecast`
- `/forecast/{state}`

The API reads `models/registry.json`, which contains selected models and generated 8-week forecasts.

## Production Considerations

- Clear module boundaries for data, features, models, evaluation, pipeline, and API.
- Model artifacts and reports are written to dedicated folders.
- API schemas are typed with Pydantic.
- Dockerfile included for deployment packaging.
- Training and serving are separated.
