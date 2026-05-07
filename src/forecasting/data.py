from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DATE_ALIASES,
    DATE_COL,
    DEFAULT_FREQ,
    RAW_DATA_DIR,
    ROOT_DIR,
    SALES_ALIASES,
    SALES_COL,
    STATE_ALIASES,
    STATE_COL,
)


def find_excel_file(explicit_path: str | None = None) -> Path:
    if explicit_path:
        path = Path(explicit_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        return path

    candidates = list(ROOT_DIR.glob("*.xlsx")) + list(ROOT_DIR.glob("*.xls")) + list(RAW_DATA_DIR.glob("*.xlsx")) + list(RAW_DATA_DIR.glob("*.xls"))
    if not candidates:
        raise FileNotFoundError("No Excel file found. Put the dataset in the project root or data/raw/, or pass --data.")
    return candidates[0]


def _resolve_column(columns: list[str], aliases: list[str], label: str) -> str:
    normalized = {col.strip().lower(): col for col in columns}
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]
    raise ValueError(f"Could not detect {label} column. Available columns: {columns}")


def load_sales_data(path: str | Path) -> pd.DataFrame:
    raw = pd.read_excel(path)
    if raw.empty:
        raise ValueError("Excel file is empty.")

    date_col = _resolve_column(list(raw.columns), DATE_ALIASES, "date")
    state_col = _resolve_column(list(raw.columns), STATE_ALIASES, "state")
    sales_col = _resolve_column(list(raw.columns), SALES_ALIASES, "sales")

    df = raw[[date_col, state_col, sales_col]].rename(
        columns={date_col: DATE_COL, state_col: STATE_COL, sales_col: SALES_COL}
    )
    df[DATE_COL] = _parse_mixed_excel_dates(df[DATE_COL])
    df[STATE_COL] = df[STATE_COL].astype(str).str.strip()
    df[SALES_COL] = pd.to_numeric(df[SALES_COL], errors="coerce")
    df = df.dropna(subset=[DATE_COL, STATE_COL])
    df[SALES_COL] = df[SALES_COL].replace([np.inf, -np.inf], np.nan)
    df = df.groupby([STATE_COL, DATE_COL], as_index=False)[SALES_COL].sum()
    return df.sort_values([STATE_COL, DATE_COL]).reset_index(drop=True)


def _parse_mixed_excel_dates(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values, errors="coerce", dayfirst=True)
    numeric = pd.to_numeric(values, errors="coerce")
    numeric_mask = numeric.notna()
    if numeric_mask.any():
        parsed.loc[numeric_mask] = pd.to_datetime(
            numeric.loc[numeric_mask],
            errors="coerce",
            unit="D",
            origin="1899-12-30",
        )
    return parsed


def prepare_weekly_state_series(df: pd.DataFrame, freq: str = DEFAULT_FREQ) -> dict[str, pd.DataFrame]:
    prepared: dict[str, pd.DataFrame] = {}
    for state, group in df.groupby(STATE_COL):
        series = group.set_index(DATE_COL)[SALES_COL].sort_index()
        weekly = series.resample(freq).sum(min_count=1).to_frame(SALES_COL)
        full_index = pd.date_range(weekly.index.min(), weekly.index.max(), freq=freq)
        weekly = weekly.reindex(full_index)
        weekly.index.name = DATE_COL
        weekly[SALES_COL] = weekly[SALES_COL].interpolate("time").ffill().bfill().fillna(0.0)
        weekly[STATE_COL] = state
        prepared[str(state)] = weekly.reset_index()
    return prepared
