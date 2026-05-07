from __future__ import annotations

from pydantic import BaseModel


class ForecastPoint(BaseModel):
    date: str
    sales_forecast: float


class StateForecast(BaseModel):
    state: str
    best_model: str
    forecast: list[ForecastPoint]


class HealthResponse(BaseModel):
    status: str
    trained_states: int

