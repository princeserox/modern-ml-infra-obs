# Bitbucket Variables (Enterprise)

Set these in **Repository settings -> Pipelines -> Repository variables**.
Mark all sensitive values as **Secured**.

## Required Variables

### Container Registry
- `REGISTRY_HOST`
- `REGISTRY_NAMESPACE`
- `REGISTRY_USER` (secured)
- `REGISTRY_PASSWORD` (secured)

### Kubernetes Access
- `KUBE_CONFIG_B64` (secured)
- `K8S_NAMESPACE` (non-secured)
- `ENABLE_SERVICEMONITOR` (optional, default `false`)

### Platform Runtime Secrets (`ml-platform-secrets`)
- `MLFLOW_BACKEND_STORE_URI` (secured)
- `MLFLOW_ARTIFACT_ROOT` (secured)
- `MLFLOW_S3_ENDPOINT_URL` (secured)
- `AWS_ACCESS_KEY_ID` (secured)
- `AWS_SECRET_ACCESS_KEY` (secured)
- `DATA_REGISTRY_DB_DSN` (secured, external DBA-managed PostgreSQL)
- `PREFECT_API_URL` (secured)
- `PREFECT_API_KEY` (secured)
- `PREFECT_AUTH_USER` (secured)
- `PREFECT_AUTH_PASSWORD` (secured)

## Notes
- Do not provision application DB instances from this repo.
- Do not deploy Prometheus/Grafana from this repo; integrate by scraping `/metrics` and optional `ServiceMonitor` resources.
- Use deployment variables (`dev`, `prod`) for environment-specific values.
