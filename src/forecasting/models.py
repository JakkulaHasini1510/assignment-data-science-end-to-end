from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.config import DATE_COL, DEFAULT_FREQ, RANDOM_SEED, SALES_COL
from src.forecasting.features import add_lag_features, get_feature_columns


@dataclass
class ForecastResult:
    name: str
    predictions: np.ndarray
    artifact: dict[str, Any]


def _future_dates(last_date: pd.Timestamp, periods: int, freq: str = DEFAULT_FREQ) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(last_date), periods=periods + 1, freq=freq)[1:]


def train_sarima(train: pd.DataFrame, horizon: int) -> ForecastResult:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    y = train[SALES_COL].astype(float)
    seasonal_period = 52 if len(y) >= 120 else 13
    model = SARIMAX(
        y,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, seasonal_period),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False, maxiter=50)
    pred = np.maximum(fitted.forecast(horizon).to_numpy(), 0)
    return ForecastResult("sarima", pred, {"kind": "sarima", "model": fitted})


def train_prophet(train: pd.DataFrame, horizon: int) -> ForecastResult:
    from prophet import Prophet

    prophet_df = train[[DATE_COL, SALES_COL]].rename(columns={DATE_COL: "ds", SALES_COL: "y"})
    model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    model.fit(prophet_df)
    future = model.make_future_dataframe(periods=horizon, freq=DEFAULT_FREQ)
    forecast = model.predict(future).tail(horizon)["yhat"].to_numpy()
    return ForecastResult("prophet", np.maximum(forecast, 0), {"kind": "prophet", "model": model})


def _recursive_xgb_forecast(model, history: pd.DataFrame, horizon: int) -> np.ndarray:
    preds: list[float] = []
    working = history.copy()
    for date in _future_dates(working[DATE_COL].iloc[-1], horizon):
        row = pd.DataFrame({DATE_COL: [date], SALES_COL: [np.nan]})
        staged = pd.concat([working[[DATE_COL, SALES_COL]], row], ignore_index=True)
        featured = add_lag_features(staged)
        x = featured[get_feature_columns()].tail(1)
        pred = float(max(model.predict(x)[0], 0.0))
        preds.append(pred)
        working = pd.concat([working, pd.DataFrame({DATE_COL: [date], SALES_COL: [pred]})], ignore_index=True)
    return np.asarray(preds)


def train_xgboost(train: pd.DataFrame, horizon: int) -> ForecastResult:
    from xgboost import XGBRegressor

    featured = add_lag_features(train)
    feature_cols = get_feature_columns()
    model = XGBRegressor(
        n_estimators=120,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=RANDOM_SEED,
    )
    model.fit(featured[feature_cols], featured[SALES_COL])
    pred = _recursive_xgb_forecast(model, train, horizon)
    return ForecastResult("xgboost", pred, {"kind": "xgboost", "model": model})


def _make_lstm_sequences(values: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    x, y = [], []
    for i in range(lookback, len(values)):
        x.append(values[i - lookback : i])
        y.append(values[i])
    return np.asarray(x), np.asarray(y)


def train_lstm(train: pd.DataFrame, horizon: int) -> ForecastResult:
    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Input, LSTM, Dense

    tf.random.set_seed(RANDOM_SEED)
    lookback = min(12, max(4, len(train) // 4))
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(train[[SALES_COL]].astype(float)).flatten()
    x, y = _make_lstm_sequences(scaled, lookback)
    if len(x) < 8:
        raise ValueError("Not enough observations for LSTM.")

    x = x.reshape((x.shape[0], x.shape[1], 1))
    model = Sequential(
        [
            Input(shape=(lookback, 1)),
            LSTM(8, return_sequences=False),
            Dense(8, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    model.fit(x, y, epochs=1, batch_size=32, verbose=0)

    window = scaled[-lookback:].tolist()
    preds_scaled = []
    for _ in range(horizon):
        x_next = np.asarray(window[-lookback:]).reshape((1, lookback, 1))
        pred_scaled = float(model.predict(x_next, verbose=0)[0][0])
        preds_scaled.append(pred_scaled)
        window.append(pred_scaled)
    pred = scaler.inverse_transform(np.asarray(preds_scaled).reshape(-1, 1)).flatten()
    return ForecastResult("lstm", np.maximum(pred, 0), {"kind": "lstm", "model": model, "scaler": scaler, "lookback": lookback})


def train_model_by_name(name: str, train: pd.DataFrame, horizon: int) -> ForecastResult:
    trainers = {
        "sarima": train_sarima,
        "prophet": train_prophet,
        "xgboost": train_xgboost,
        "lstm": train_lstm,
    }
    return trainers[name](train, horizon)


def forecast_with_artifact(artifact: dict[str, Any], history: pd.DataFrame, horizon: int) -> np.ndarray:
    kind = artifact["kind"]
    if kind == "sarima":
        return np.maximum(artifact["model"].forecast(horizon).to_numpy(), 0)
    if kind == "prophet":
        model = artifact["model"]
        future = model.make_future_dataframe(periods=horizon, freq=DEFAULT_FREQ)
        return np.maximum(model.predict(future).tail(horizon)["yhat"].to_numpy(), 0)
    if kind == "xgboost":
        return _recursive_xgb_forecast(artifact["model"], history, horizon)
    if kind == "lstm":
        model = artifact["model"]
        scaler = artifact["scaler"]
        lookback = artifact["lookback"]
        scaled = scaler.transform(history[[SALES_COL]].astype(float)).flatten()
        window = scaled[-lookback:].tolist()
        preds_scaled = []
        for _ in range(horizon):
            x_next = np.asarray(window[-lookback:]).reshape((1, lookback, 1))
            pred_scaled = float(model.predict(x_next, verbose=0)[0][0])
            preds_scaled.append(pred_scaled)
            window.append(pred_scaled)
        return np.maximum(scaler.inverse_transform(np.asarray(preds_scaled).reshape(-1, 1)).flatten(), 0)
    raise ValueError(f"Unsupported model kind: {kind}")
