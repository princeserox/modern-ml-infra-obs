# Kubernetes Manifests

## Layout
- `base/`: namespace + shared platform config.
- `components/`: one manifest per deployed component.
- `monitoring/`: optional `ServiceMonitor` manifests for shared Prometheus.

## Secret Contract
Create secret `ml-platform-secrets` in the target namespace with keys:
- `MLFLOW_BACKEND_STORE_URI`
- `MLFLOW_ARTIFACT_ROOT`
- `MLFLOW_S3_ENDPOINT_URL`
- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `DATA_REGISTRY_DB_DSN`
- `PREFECT_API_URL`
- `PREFECT_API_KEY`
- `PREFECT_AUTH_USER`
- `PREFECT_AUTH_PASSWORD`

## Important Assumptions
- PostgreSQL is externally managed (DBA-owned).
- Prometheus/Grafana are externally managed shared services.
- This repo deploys only application components and monitoring scrape hooks.
