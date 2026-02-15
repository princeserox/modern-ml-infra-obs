# MLflow Microservice

MLflow tracking and model registry service for Kubernetes.

## Enterprise Assumption
Backend PostgreSQL and artifact storage are externally pre-provisioned.

## Bitbucket Repository Settings
1. Enable Pipelines.
2. Configure branch restrictions:
- `develop`: block direct push, require successful pipeline build.
- `main`: block direct push, require successful pipeline build and manual prod deployment.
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
- `MLFLOW_BACKEND_STORE_URI`
- `MLFLOW_ARTIFACT_ROOT`
- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `MLFLOW_S3_ENDPOINT_URL` (optional for non-AWS/S3-compatible)

## Build
```bash
docker build -t <registry>/mlflow:<tag> .
```

## Kubernetes
- `k8s/deployment.yaml`
- `k8s/service.yaml`

## CI/CD
`bitbucket-pipelines.yml` builds, pushes, and deploys this service independently.
