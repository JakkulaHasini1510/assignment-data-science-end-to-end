# Deployment Guide

The training pipeline creates large model files, so the online API deployment should include only:

- API code
- `models/registry.json`
- `reports/model_comparison.csv`

The API serves the saved forecast output from `models/registry.json`, so the large `.joblib` model files are not needed for the demo deployment.

## Fastest Option: Render

1. Create a GitHub repository.
2. Upload/push this project folder.
3. Make sure these files are included:
   - `src/api/main.py`
   - `src/api/schemas.py`
   - `models/registry.json`
   - `reports/model_comparison.csv`
   - `requirements-api.txt`
   - `render.yaml`
4. Go to Render:
   - https://render.com
5. Click **New +**.
6. Select **Web Service**.
7. Connect your GitHub repository.
8. Use these settings:
   - Runtime: Python
   - Build command: `pip install -r requirements-api.txt`
   - Start command: `uvicorn src.api.main:app --host 0.0.0.0 --port $PORT`
9. Click **Deploy Web Service**.

After deployment, your public API link will look like:

```text
https://state-sales-forecasting-api.onrender.com/docs
```

Use your actual Render URL in the assignment.

## What To Say In Submission

```text
The API is deployed using FastAPI. For the local demo, it runs at http://127.0.0.1:8000/docs. The project also includes Render deployment configuration using render.yaml and requirements-api.txt for cloud deployment.
```

