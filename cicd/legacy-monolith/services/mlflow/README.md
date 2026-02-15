# MLflow Component

## Purpose
Runs MLflow tracking server and model registry as an independent service.

## Deployment Model
- Dedicated Kubernetes deployment/pod.
- Uses externally managed PostgreSQL backend store.
- Uses external object storage for artifacts.

## Build
From repository root:

```bash
./scripts/cicd/build_component.sh mlflow
```

## Deploy
From repository root:

```bash
export IMAGE_TAG=<commit-sha>
./scripts/cicd/deploy_component.sh mlflow
```

## Runtime Contract
Required variables:
- `MLFLOW_BACKEND_STORE_URI`
- `MLFLOW_ARTIFACT_ROOT`
- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`

Optional:
- `MLFLOW_S3_ENDPOINT_URL`

## CI Template
`bitbucket-pipelines.yml` in this folder is the component pipeline template for this service.
