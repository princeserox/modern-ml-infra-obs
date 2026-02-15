# MLOps Platform - Local Runtime Variant

This folder contains the local-first implementation for Docker Compose development and testing.

## Start Local Stack
```bash
cp .env.example .env
./scripts/local_e2e.sh
```

## Manual Local Flow
```bash
docker compose up -d --build app-db mlflow-db minio minio-init mlflow fastapi mlflow-exporter blackbox-exporter prometheus grafana
docker compose --profile prefect up -d prefect-server prefect-auth-init prefect-proxy prefect-init prefect-worker
docker compose run --rm trainer python scripts/data/bootstrap_training_data.py
docker compose --profile prefect run --rm prefect-worker prefect deploy --prefect-file /app/prefect.yaml --all
```

## Copy Local Data to MinIO (Reusable)
Use this for any future model dataset. It uploads a local file to MinIO and registers dataset lineage in the registry table.
```bash
docker compose run --rm trainer python scripts/data/register_dataset.py \
  --dataset-name my-model-training \
  --version v1 \
  --target-column target \
  --file-format csv \
  --local-file /external/capstone/data/raw/creditcard.csv \
  --bucket training-data
```

## Postgres Connectivity Check (pgAdmin Helper)
Run this script to verify DB container health, host port reachability, and exact credentials:
```bash
./scripts/ops/check_postgres_access.sh
```

## Observability Checks
```bash
curl -f http://localhost:8000/metrics
curl -f http://localhost:9105/metrics
curl -f http://localhost:9090/-/healthy
curl -f http://localhost:3000/api/health
curl -f http://localhost:9115/metrics
```

## Run Tests
```bash
PYTHONPATH=src python -m pytest -q
```

## Quick Repro Check (Iris)
Use Iris for a fast end-to-end run that still logs dataset lineage, model registration, and reproducibility manifest:
```bash
docker compose run --rm trainer python models/iris/train.py
```

## Notes
- Model projects are auto-discovered from `models/<model_id>`.
- Serving APIs are available on `http://localhost:8000`.
- Observability stack is available on Grafana `:3000` and Prometheus `:9090`.
- Current local model projects: `iris`, `churn`, `capstone`.
- FastAPI auto-refreshes model contracts (`MODEL_REGISTRY_REFRESH_SECONDS`, default `5s`) and no restart is required for new model folders when running with local bind mounts.
- Capstone bootstrap now auto-detects real credit-card data from `/external/capstone/data/raw/creditcard.csv` (or `CAPSTONE_CREDITCARD_CSV`) and copies it to MinIO before training.
- Capstone model-selection runtime can be capped with `CAPSTONE_MODEL_SELECTION_MAX_ROWS`. Set `0` to use all rows (current default).
- MLflow logs notebook-style artifacts under each run in `Artifacts -> reports/figures` (`validation_pr_curve.png`, `validation_roc_curve.png`, threshold sweep, confusion matrix, and ensemble equivalents).
- Reproducibility manifest artifacts are logged for model runs:
  - Iris/Churn path: `Artifacts -> reports/iris_run_manifest.json` (from shared trainer flow).
  - Capstone path: `Artifacts -> reports/capstone_run_manifest.json`.

## Capstone Serving Example
```bash
curl -X POST http://localhost:8000/predict/capstone \
  -H "Content-Type: application/json" \
  -d '{"time":86000,"v1":-1.2,"v2":0.8,"v3":-0.5,"v4":1.1,"v5":0.0,"v6":0.0,"v7":0.0,"v8":0.0,"v9":0.0,"v10":0.0,"v11":0.0,"v12":0.0,"v13":0.0,"v14":0.0,"v15":0.0,"v16":0.0,"v17":0.0,"v18":0.0,"v19":0.0,"v20":0.0,"v21":0.0,"v22":0.0,"v23":0.0,"v24":0.0,"v25":0.0,"v26":0.0,"v27":0.0,"v28":0.0,"amount":120.0}'
```
