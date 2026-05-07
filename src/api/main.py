from __future__ import annotations

import json
import csv
from functools import lru_cache

from fastapi import FastAPI, HTTPException, Query

from src.api.schemas import HealthResponse, StateForecast
from src.config import MODEL_DIR, REPORT_DIR

app = FastAPI(
    title="State Sales Forecasting API",
    description="Serves next 8-week state-level sales forecasts from the best selected model.",
    version="1.0.0",
)


@lru_cache(maxsize=1)
def load_registry() -> dict:
    registry_path = MODEL_DIR / "registry.json"
    if not registry_path.exists():
        return {"states": {}}
    return json.loads(registry_path.read_text(encoding="utf-8"))


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    registry = load_registry()
    return HealthResponse(status="ok", trained_states=len(registry.get("states", {})))


@app.get("/states")
def states() -> list[str]:
    registry = load_registry()
    return sorted(registry.get("states", {}).keys())


@app.get("/metrics")
def metrics() -> list[dict]:
    metrics_path = REPORT_DIR / "model_comparison.csv"
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="Metrics not found. Run training first.")
    with metrics_path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


@app.get("/forecast", response_model=list[StateForecast])
def forecast_all(weeks: int = Query(8, ge=1, le=8)) -> list[StateForecast]:
    registry = load_registry()
    output = []
    for state, payload in registry.get("states", {}).items():
        output.append(
            StateForecast(
                state=state,
                best_model=payload["best_model"],
                forecast=payload["forecast"][:weeks],
            )
        )
    return output


@app.get("/forecast/{state}", response_model=StateForecast)
def forecast_state(state: str, weeks: int = Query(8, ge=1, le=8)) -> StateForecast:
    registry = load_registry()
    states_payload = registry.get("states", {})
    matched = next((name for name in states_payload if name.lower() == state.lower()), None)
    if matched is None:
        raise HTTPException(status_code=404, detail=f"State not trained: {state}")
    payload = states_payload[matched]
    return StateForecast(
        state=matched,
        best_model=payload["best_model"],
        forecast=payload["forecast"][:weeks],
    )
