# Model Serving Microservice

FastAPI-based inference service for models registered in MLflow.

## Deploy Target
Kubernetes, independently deployed.

## Bitbucket Repository Settings
1. Enable Pipelines.
2. Configure branch restrictions:
- `develop`: block direct push, require successful pipeline.
- `main`: block direct push, require successful pipeline and manual production approval.
3. Configure deployment environments:
- `dev`
- `prod`
4. Require PR merge checks and approvals per governance.

## Pipeline Gates
For pull requests:
- `Unit Tests (model-serving)`

For branches:
- unit tests run before image build and deployment.

## Bitbucket Repository Variables
Required (secured unless noted):
- `REGISTRY_HOST`
- `REGISTRY_NAMESPACE`
- `REGISTRY_USER` (secured)
- `REGISTRY_PASSWORD` (secured)
- `KUBE_CONFIG_B64` (secured)
- `K8S_NAMESPACE` (non-secured)

Optional:
- `ENABLE_SERVICEMONITOR` (`true`/`false`, default `false`)

## Kubernetes Runtime Secret Contract
Create secret `platform-secrets` in target namespace with keys:
- `MLFLOW_TRACKING_URI`
- `MLFLOW_MODEL_STAGE`
- `MLFLOW_MODEL_VERSION` (optional)
- `DATA_REGISTRY_DB_DSN` (if dataset endpoints are used)

Optional runtime tuning envs:
- `MODEL_REGISTRY_REFRESH_SECONDS` (default `5`): interval for auto contract refresh checks.
- `MODEL_CACHE_STAGE_REFRESH_SECONDS` (default `30`): interval for stage model cache refresh.

## Build
```bash
docker build -t <registry>/model-serving:<tag> .
```

## Kubernetes Manifests
- `k8s/deployment.yaml`
- `k8s/service.yaml`
- `k8s/servicemonitor.yaml` (optional, Prometheus Operator)

## CI/CD
`bitbucket-pipelines.yml` runs unit tests, then builds/pushes/deploys this service only.

## Inference Endpoints
- `POST /predict/{model_id}`: single-record prediction.
- `POST /predict-bulk/{model_id}`: bulk prediction from uploaded `.csv` or `.parquet`.
- bulk query params: `stage`, `version`, `output_format` (`csv`, `parquet`, `json`).

## Model Contract Auto-Refresh
Serving now auto-refreshes model contracts without restart:
- refresh checks run on startup and request middleware.
- registry refresh is signature-driven (model folder + metadata/config mtimes).
- workflow modules are reloaded when model code changes.

Manual control:
- `POST /models/reload` reloads all contracts and clears model cache.

## Observability
- `/metrics` exposes Prometheus metrics.
- request, prediction, validation, and feedback metrics are emitted.

## Tests
- `tests/test_contract_refresh.py`

Run locally:

```bash
pip install --no-cache-dir -r requirements-ci.txt
PYTHONPATH=src pytest -q tests
```
