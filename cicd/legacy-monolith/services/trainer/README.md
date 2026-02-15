# Trainer Component

## Purpose
Build image for model training execution jobs.

## Recommended Usage
Use this image in model-repo CI/CD jobs (ephemeral run), not as a long-running platform pod.

## Build
From repository root:

```bash
docker build -f services/trainer/Dockerfile -t trainer:local .
```

## Runtime Contract
Typical variables:
- `MLFLOW_TRACKING_URI`
- `MLFLOW_EXPERIMENT_NAME`
- `MLFLOW_MODEL_NAME`
- `DATA_REGISTRY_DB_DSN`

## CI Template
`bitbucket-pipelines.yml` in this folder is a template for independent image publish.
