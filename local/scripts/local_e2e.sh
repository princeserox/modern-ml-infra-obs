#!/usr/bin/env bash
set -euo pipefail

# Core platform

docker compose up -d --build app-db mlflow-db minio minio-init mlflow fastapi mlflow-exporter blackbox-exporter prometheus grafana
docker compose build trainer tester

# Prefect orchestration gateway (auth proxy + worker)

docker compose --profile prefect up -d --force-recreate prefect-server prefect-auth-init prefect-proxy prefect-init prefect-worker
docker compose --profile prefect run --rm prefect-worker \
  prefect work-pool create default-agent-pool --type process || true

# Seed versioned training datasets (registry in app-db + files in MinIO).
docker compose run --rm trainer python scripts/data/bootstrap_training_data.py

# Register and run Prefect deployment for the model-project flow.

docker compose --profile prefect run --rm prefect-worker \
  prefect deploy --prefect-file /app/prefect.yaml --all

docker compose --profile prefect run --rm prefect-worker \
  prefect deployment run 'model-projects-flow/model-projects' \
  --params '{"selected_models":["iris","churn","capstone"],"promote_on_pass":true}' \
  --watch \
  --watch-timeout 3600

# Evaluate Production model

docker compose run --rm tester python -m ml_pipeline.testing.run --model-stage Production

# Observability smoke checks
curl -f -sS http://localhost:8000/metrics >/dev/null
curl -f -sS http://localhost:9105/metrics >/dev/null
curl -f -sS http://localhost:9090/-/healthy >/dev/null
curl -f -sS http://localhost:3000/api/health >/dev/null

# Smoke test prediction endpoints
if ! curl -f -sS -X POST http://localhost:8000/predict/iris \
  -H "Content-Type: application/json" \
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}' >/dev/null; then
  docker compose run --rm tester python -c "import requests; r=requests.post('http://fastapi:8000/predict/iris', json={'sepal_length':5.1,'sepal_width':3.5,'petal_length':1.4,'petal_width':0.2}, timeout=30); print(r.status_code, r.text); r.raise_for_status()"
fi

CAPSTONE_PAYLOAD='{"time":86000,"v1":-1.2,"v2":0.8,"v3":-0.5,"v4":1.1,"v5":0.0,"v6":0.0,"v7":0.0,"v8":0.0,"v9":0.0,"v10":0.0,"v11":0.0,"v12":0.0,"v13":0.0,"v14":0.0,"v15":0.0,"v16":0.0,"v17":0.0,"v18":0.0,"v19":0.0,"v20":0.0,"v21":0.0,"v22":0.0,"v23":0.0,"v24":0.0,"v25":0.0,"v26":0.0,"v27":0.0,"v28":0.0,"amount":120.0}'
if ! curl -f -sS -X POST http://localhost:8000/predict/capstone \
  -H "Content-Type: application/json" \
  -d "$CAPSTONE_PAYLOAD" >/dev/null; then
  docker compose run --rm -e CAPSTONE_PAYLOAD="$CAPSTONE_PAYLOAD" tester python -c "import json, os, requests; payload=json.loads(os.environ['CAPSTONE_PAYLOAD']); r=requests.post('http://fastapi:8000/predict/capstone', json=payload, timeout=30); print(r.status_code, r.text); r.raise_for_status()"
fi
