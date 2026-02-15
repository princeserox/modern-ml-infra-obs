# Prefect Worker Component

## Purpose
Runs orchestration workers that trigger model workflows and promotion paths.

## Deployment Model
- Dedicated Kubernetes deployment/pod (`prefect-worker`).
- Connects to existing Prefect API.
- Does not require model code baked into the image.

## Build
From repository root:

```bash
./scripts/cicd/build_component.sh prefect-worker
```

## Deploy
From repository root:

```bash
export IMAGE_TAG=<commit-sha>
./scripts/cicd/deploy_component.sh prefect-worker
```

## Runtime Contract
Required variables:
- `PREFECT_API_URL`
- `PREFECT_AUTH_USER`
- `PREFECT_AUTH_PASSWORD`

Optional:
- `PREFECT_API_KEY`
- `ORCHESTRATION_METRICS_ENABLED`
- `ORCHESTRATION_METRICS_PORT`
- `MODEL_RUN_TIMEOUT_SECONDS`

## CI Template
`bitbucket-pipelines.yml` in this folder is the component pipeline template for this service.
