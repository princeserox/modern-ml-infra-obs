# Kubernetes Deployment Guide (Component-Based)

## Deployment Model
Each component is deployed independently:
- `fastapi`
- `mlflow`
- `prefect-worker`
- `mlflow-exporter`

Base manifests are applied on each deploy:
- `infra/k8s/base/namespace.yaml`
- `infra/k8s/base/platform-config.yaml`

Component manifests live under:
- `infra/k8s/components/<component>.yaml`

## Manual Deployment

```bash
export REGISTRY_HOST=ghcr.io
export REGISTRY_NAMESPACE=your-org/your-repo
export IMAGE_TAG=<commit-sha>
export K8S_NAMESPACE=ml-platform-dev
./scripts/cicd/deploy_component.sh fastapi
./scripts/cicd/deploy_component.sh mlflow
./scripts/cicd/deploy_component.sh prefect-worker
./scripts/cicd/deploy_component.sh mlflow-exporter
```

## Monitoring Integration
If your cluster has Prometheus Operator and shared monitoring stack:

```bash
export ENABLE_SERVICEMONITOR=true
./scripts/cicd/deploy_component.sh fastapi
./scripts/cicd/deploy_component.sh mlflow-exporter
```

## Rollback
Rollback a single component by redeploying with a previous image tag:

```bash
export IMAGE_TAG=<previous-commit-sha>
./scripts/cicd/deploy_component.sh fastapi
```
