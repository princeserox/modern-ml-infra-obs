# Prefect Worker Microservice

Independent Prefect worker deployment for orchestration tasks.

## Why It Exists
- `model-onboarding` triggers Prefect deployments on merge to `main`.
- Prefect orchestrates model workflow (validate -> install deps -> train -> register -> evaluate).
- With Kubernetes work pools, Prefect launches isolated execution pods.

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

## Kubernetes Runtime Secret Contract
Create secret `platform-secrets` with keys:
- `PREFECT_API_URL`
- `PREFECT_API_KEY` (if required)
- `PREFECT_WORK_POOL`
- `MLFLOW_TRACKING_URI`

## Build
```bash
docker build -t <registry>/prefect-worker:<tag> .
```

## Kubernetes
- `k8s/deployment.yaml`
- `k8s/service.yaml`

## CI/CD
`bitbucket-pipelines.yml` builds, pushes, and deploys this worker independently.
