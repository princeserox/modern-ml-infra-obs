# MLflow Exporter Microservice

Exports MLflow model registry metrics for Prometheus scraping.

## Bitbucket Repository Settings
1. Enable Pipelines.
2. Configure branch restrictions:
- `develop`: block direct push, require successful build.
- `main`: block direct push, require successful build and manual prod deployment.
3. Configure deployment environments:
- `dev`
- `prod`

## Bitbucket Repository Variables
Required:
- `REGISTRY_HOST`
- `REGISTRY_NAMESPACE`
- `REGISTRY_USER` (secured)
- `REGISTRY_PASSWORD` (secured)
- `KUBE_CONFIG_B64` (secured)
- `K8S_NAMESPACE` (non-secured)

Optional:
- `ENABLE_SERVICEMONITOR` (`true` or `false`)

## Kubernetes Runtime Secret Contract
Create secret `platform-secrets` with keys:
- `MLFLOW_TRACKING_URI`
- `MLFLOW_EXPORTER_PORT` (optional)
- `MLFLOW_EXPORTER_SCRAPE_INTERVAL_SECONDS` (optional)

## Build
```bash
docker build -t <registry>/mlflow-exporter:<tag> .
```

## Kubernetes
- `k8s/deployment.yaml`
- `k8s/service.yaml`
- `k8s/servicemonitor.yaml` (optional, Prometheus Operator)

## CI/CD
`bitbucket-pipelines.yml` builds, pushes, and deploys this service independently.
