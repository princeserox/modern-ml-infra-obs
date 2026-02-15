# mlflow-exporter service

## Purpose
Exports MLflow registry metrics to Prometheus.

## Build
```bash
docker build -f services/observability/Dockerfile -t mlflow-exporter:local .
```

## Runtime
- Exposes metrics on port `9105`.
- Polls MLflow at configured interval.
