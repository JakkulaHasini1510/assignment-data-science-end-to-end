from __future__ import annotations

import argparse

from src.pipeline import run_training_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Train state-level sales forecasting models.")
    parser.add_argument("--data", default=None, help="Path to Excel dataset. If omitted, auto-detects .xlsx files.")
    parser.add_argument("--horizon", type=int, default=8, help="Forecast horizon in weeks.")
    args = parser.parse_args()

    result = run_training_pipeline(data_path=args.data, horizon=args.horizon)
    print("Training complete.")
    print(f"States trained: {len(result['states'])}")
    print(f"Metrics report: {result['metrics_path']}")
    print(f"Registry: {result['registry_path']}")


if __name__ == "__main__":
    main()

