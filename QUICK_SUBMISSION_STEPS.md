# Quick Submission Steps

Use these commands for the fastest demo flow.

## 1. Install

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Train

The Google Sheet dataset is already saved here:

```text
data/raw/sales_data.xlsx
```

Run:

```powershell
python train.py --data data\raw\sales_data.xlsx
```

Generated files:

```text
reports/model_comparison.csv
models/registry.json
data/processed/weekly_sales.csv
```

## 3. Start API

```powershell
uvicorn src.api.main:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

## 4. Video Checklist

Show these in order:

1. `data/raw/sales_data.xlsx`
2. `python train.py --data data\raw\sales_data.xlsx`
3. `reports/model_comparison.csv`
4. `models/registry.json`
5. `uvicorn src.api.main:app --reload`
6. Swagger docs at `http://127.0.0.1:8000/docs`
7. `/forecast?weeks=8`

