from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

DATE_ALIASES = ["date", "order_date", "week", "week_start", "ds"]
STATE_ALIASES = ["state", "province", "region"]
SALES_ALIASES = ["sales", "revenue", "amount", "total", "y"]

DATE_COL = "date"
STATE_COL = "state"
SALES_COL = "sales"

DEFAULT_FREQ = "W-MON"
VALIDATION_WEEKS = 8
MIN_TRAINING_POINTS = 40
RANDOM_SEED = 42
