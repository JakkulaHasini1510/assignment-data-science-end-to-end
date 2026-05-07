from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

from src.config import DATE_COL, SALES_COL


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out[DATE_COL] = pd.to_datetime(out[DATE_COL])
    out["day_of_week"] = out[DATE_COL].dt.dayofweek
    out["month"] = out[DATE_COL].dt.month
    out["week_of_year"] = out[DATE_COL].dt.isocalendar().week.astype(int)
    out["year"] = out[DATE_COL].dt.year

    years = sorted(out[DATE_COL].dt.year.dropna().unique().tolist())
    us_holidays = holidays.country_holidays("US", years=years)
    out["holiday_flag"] = out[DATE_COL].dt.date.map(lambda d: int(d in us_holidays))
    return out


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    out = add_time_features(df)
    for lag in [1, 7, 30]:
        out[f"lag_{lag}"] = out[SALES_COL].shift(lag)

    for window in [4, 8, 12]:
        shifted = out[SALES_COL].shift(1)
        out[f"rolling_mean_{window}"] = shifted.rolling(window=window, min_periods=1).mean()
        out[f"rolling_std_{window}"] = shifted.rolling(window=window, min_periods=1).std().fillna(0.0)

    feature_cols = get_feature_columns()
    out[feature_cols] = out[feature_cols].replace([np.inf, -np.inf], np.nan)
    out[feature_cols] = out[feature_cols].ffill().bfill().fillna(0.0)
    return out


def get_feature_columns() -> list[str]:
    return [
        "day_of_week",
        "month",
        "week_of_year",
        "year",
        "holiday_flag",
        "lag_1",
        "lag_7",
        "lag_30",
        "rolling_mean_4",
        "rolling_std_4",
        "rolling_mean_8",
        "rolling_std_8",
        "rolling_mean_12",
        "rolling_std_12",
    ]

