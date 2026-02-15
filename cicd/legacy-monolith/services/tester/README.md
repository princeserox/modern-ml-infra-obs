# Tester Component

## Purpose
Build image for model evaluation and quality-gate execution jobs.

## Recommended Usage
Use this image in model-repo CI/CD jobs (ephemeral run), not as a long-running platform pod.

## Build
From repository root:

```bash
docker build -f services/tester/Dockerfile -t tester:local .
```

## Runtime Contract
Typical variables:
- `MLFLOW_TRACKING_URI`
- `MLFLOW_MODEL_NAME`
- `MLFLOW_MODEL_STAGE`
- `MIN_ACCURACY_THRESHOLD`
- `MIN_F1_THRESHOLD`

## CI Template
`bitbucket-pipelines.yml` in this folder is a template for independent image publish.
