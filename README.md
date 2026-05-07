# End-to-End State Sales Forecasting System

Production-style time series forecasting service for predicting the next 8 weeks of sales for each state.

## What This Project Does

- Loads historical sales data from Excel.
- Cleans missing dates and missing values per state.
- Engineers lag, rolling, calendar, and holiday features.
- Trains and compares:
  - SARIMA
  - Facebook Prophet
  - XGBoost with lag features
  - LSTM
- Selects the best model per state using validation RMSE.
- Saves the trained artifacts and model comparison report.
- Serves forecasts through a FastAPI REST API.

## Expected Dataset

The shared Google Sheet has already been downloaded to:

```text
data/raw/sales_data.xlsx
```

You can also place another Excel file in the project root or `data/raw/`.

The loader auto-detects common column names:

- Date: `date`, `order_date`, `week`, `week_start`, `ds`
- State: `state`, `province`, `region`
- Sales: `sales`, `revenue`, `amount`, `total`, `y`

If your file uses different names, edit `src/config.py`.

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train.py --data data\raw\sales_data.xlsx
uvicorn src.api.main:app --reload
```

Open:

- API docs: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health
- Forecast all states: http://127.0.0.1:8000/forecast?weeks=8
- Forecast one state: http://127.0.0.1:8000/forecast/California?weeks=8

## Project Structure

```text
.
+-- data/
|   +-- raw/
|   +-- processed/
+-- models/
+-- reports/
+-- src/
|   +-- api/
|   +-- forecasting/
|   +-- config.py
|   +-- pipeline.py
+-- train.py
+-- requirements.txt
+-- video_script.md
```

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/health` | Service and artifact status |
| GET | `/states` | Available trained states |
| GET | `/metrics` | Validation comparison metrics |
| GET | `/forecast` | Next N-week forecast for all states |
| GET | `/forecast/{state}` | Next N-week forecast for a single state |

## Model Selection

For each state, the pipeline uses the last 8 weeks as validation data. Each model is trained only on earlier history, then scored on the validation horizon using RMSE, MAE, and MAPE. The model with the lowest RMSE is selected and persisted for API serving.

## Notes for Submission

1. Run training with the provided Excel file.
2. Start the API.
3. Record a short video showing:
   - dataset file
   - training command
   - model comparison report
   - API docs
   - sample forecast request
4. Share the project folder plus the video.
