# FastAPI Component

## Purpose
Provides prediction APIs, model metadata endpoints, and Prometheus metrics.

## Deployment Model
- Runs as its own Kubernetes deployment/pod.
- Depends on MLflow tracking/model registry.
- Does not require bundled model folders; it can call MLflow models by `model_id` directly.

## Build
From repository root:

```bash
./scripts/cicd/build_component.sh fastapi
```

## Deploy
From repository root:

```bash
export IMAGE_TAG=<commit-sha>
./scripts/cicd/deploy_component.sh fastapi
```

## Runtime Contract
Required variables:
- `MLFLOW_TRACKING_URI`
- `MLFLOW_MODEL_STAGE`

Optional:
- `MLFLOW_MODEL_VERSION`
- `DATA_REGISTRY_DB_DSN`
- `MODEL_CACHE_STAGE_REFRESH_SECONDS`

## API Endpoints
- `GET /health`
- `GET /metrics`
- `GET /models`
- `POST /predict/{model_id}`
- `POST /feedback/{model_id}`
- `GET /datasets`

## CI Template
`bitbucket-pipelines.yml` in this folder is the component pipeline template for running this service independently.
