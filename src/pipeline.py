from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from src.config import (
    DATE_COL,
    DEFAULT_FREQ,
    MIN_TRAINING_POINTS,
    MODEL_DIR,
    PROCESSED_DATA_DIR,
    REPORT_DIR,
    SALES_COL,
    STATE_COL,
    VALIDATION_WEEKS,
)
from src.forecasting.data import find_excel_file, load_sales_data, prepare_weekly_state_series
from src.forecasting.evaluation import regression_metrics
from src.forecasting.models import forecast_with_artifact, train_model_by_name


def _ensure_dirs() -> None:
    for path in [MODEL_DIR, REPORT_DIR, PROCESSED_DATA_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def _split_train_validation(df: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(df) <= horizon + 8:
        raise ValueError("Not enough history for time-series validation.")
    return df.iloc[:-horizon].copy(), df.iloc[-horizon:].copy()


def run_training_pipeline(data_path: str | None = None, horizon: int = VALIDATION_WEEKS) -> dict[str, object]:
    _ensure_dirs()
    excel_path = find_excel_file(data_path)
    raw = load_sales_data(excel_path)
    states = prepare_weekly_state_series(raw)

    metrics_rows: list[dict[str, object]] = []
    registry: dict[str, object] = {
        "data_path": str(excel_path),
        "horizon": horizon,
        "frequency": DEFAULT_FREQ,
        "states": {},
    }

    for state, state_df in states.items():
        print(f"Training state: {state}", flush=True)
        state_df = state_df.sort_values(DATE_COL).reset_index(drop=True)
        if len(state_df) < MIN_TRAINING_POINTS:
            metrics_rows.append({"state": state, "model": "skipped", "error": f"Need at least {MIN_TRAINING_POINTS} weekly points"})
            continue

        train, validation = _split_train_validation(state_df, horizon)
        candidates = []
        for model_name in ["sarima", "prophet", "xgboost", "lstm"]:
            try:
                print(f"  - {model_name}", flush=True)
                result = train_model_by_name(model_name, train, horizon)
                scores = regression_metrics(validation[SALES_COL], result.predictions)
                row = {"state": state, "model": model_name, **scores, "error": ""}
                metrics_rows.append(row)
                candidates.append((scores["rmse"], result))
            except Exception as exc:
                metrics_rows.append({"state": state, "model": model_name, "rmse": None, "mae": None, "mape": None, "error": str(exc)})

        if not candidates:
            continue

        _, best = sorted(candidates, key=lambda item: item[0])[0]
        full_result = train_model_by_name(best.name, state_df, horizon)
        future_dates = pd.date_range(state_df[DATE_COL].iloc[-1], periods=horizon + 1, freq=DEFAULT_FREQ)[1:]
        forecast = forecast_with_artifact(full_result.artifact, state_df, horizon)
        artifact_path = _save_state_artifact(state, best.name, full_result.artifact, state_df)

        registry["states"][state] = {
            "best_model": best.name,
            "artifact_path": str(artifact_path),
            "last_train_date": str(state_df[DATE_COL].iloc[-1].date()),
            "forecast": [
                {"date": str(date.date()), "sales_forecast": float(value)}
                for date, value in zip(future_dates, forecast)
            ],
        }

    metrics = pd.DataFrame(metrics_rows)
    metrics_path = REPORT_DIR / "model_comparison.csv"
    registry_path = MODEL_DIR / "registry.json"
    processed_path = PROCESSED_DATA_DIR / "weekly_sales.csv"

    metrics.to_csv(metrics_path, index=False)
    pd.concat(states.values(), ignore_index=True).to_csv(processed_path, index=False)
    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    return {
        "states": list(registry["states"].keys()),
        "metrics_path": str(metrics_path),
        "registry_path": str(registry_path),
        "processed_path": str(processed_path),
    }


def _safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in value.lower()).strip("_")


def _save_state_artifact(state: str, model_name: str, artifact: dict, history: pd.DataFrame) -> Path:
    base = MODEL_DIR / f"{_safe_name(state)}__{model_name}"
    if model_name == "lstm":
        keras_path = base.with_suffix(".keras")
        artifact["model"].save(keras_path)
        metadata_path = base.with_suffix(".joblib")
        metadata = {
            "state": state,
            "artifact": {
                "kind": "lstm",
                "model_path": str(keras_path),
                "scaler": artifact["scaler"],
                "lookback": artifact["lookback"],
            },
            "history": history,
        }
        joblib.dump(metadata, metadata_path)
        return keras_path

    artifact_path = base.with_suffix(".joblib")
    joblib.dump({"state": state, "artifact": artifact, "history": history}, artifact_path)
    return artifact_path
