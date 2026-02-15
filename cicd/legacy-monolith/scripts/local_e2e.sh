#!/usr/bin/env bash
set -euo pipefail

# Bring up core platform components only (no local DB/object store provisioning).
docker compose up -d --build mlflow fastapi mlflow-exporter

# Optional orchestration worker.
docker compose --profile prefect up -d prefect-worker || true

# Basic health checks.
curl -fsS http://localhost:5001 >/dev/null
curl -fsS http://localhost:8000/health >/dev/null
curl -fsS http://localhost:9105/metrics >/dev/null

echo "enterprise_smoke_ok"
