from __future__ import annotations

import numpy as np


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    actual = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(np.mean((actual - pred) ** 2)))
    mae = float(np.mean(np.abs(actual - pred)))
    denom = np.where(actual == 0, 1.0, np.abs(actual))
    mape = float(np.mean(np.abs((actual - pred) / denom)) * 100)
    return {"rmse": rmse, "mae": mae, "mape": mape}

