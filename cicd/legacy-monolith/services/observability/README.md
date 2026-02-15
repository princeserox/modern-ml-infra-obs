# MLflow Exporter Component

## Purpose
Exports MLflow metrics for Prometheus scraping.

## Deployment Model
- Dedicated Kubernetes deployment/pod (`mlflow-exporter`).
- Integrates with shared platform Prometheus/Grafana.
- Optional `ServiceMonitor` available in `infra/k8s/monitoring/`.

## Build
From repository root:

```bash
./scripts/cicd/build_component.sh mlflow-exporter
```

## Deploy
From repository root:

```bash
export IMAGE_TAG=<commit-sha>
./scripts/cicd/deploy_component.sh mlflow-exporter
```

## Runtime Contract
Required variables:
- `MLFLOW_TRACKING_URI`

Optional:
- `MLFLOW_EXPORTER_PORT`
- `MLFLOW_EXPORTER_SCRAPE_INTERVAL_SECONDS`

## CI Template
`bitbucket-pipelines.yml` in this folder is the component pipeline template for this service.
