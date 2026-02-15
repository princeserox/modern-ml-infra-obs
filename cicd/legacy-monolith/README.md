# MLOps Platform - Enterprise CI/CD Layout

This `cicd/` variant is structured for enterprise deployment where infrastructure is shared and components are deployed independently.

## What Changed
- No monolithic “build everything and deploy everything” flow.
- Platform deploy is split by component (`fastapi`, `mlflow`, `prefect-worker`, `mlflow-exporter`).
- Runtime database is assumed to be an externally managed PostgreSQL cluster (DBA-owned).
- Prometheus/Grafana are assumed to be shared platform services; this repo exposes metrics and optional `ServiceMonitor` manifests only.
- Models are not required to be bundled in platform images.

## Component Structure
- `services/fastapi/`: serving API component.
- `services/mlflow/`: MLflow tracking/registry component.
- `services/prefect/`: orchestration worker component.
- `services/observability/`: MLflow exporter component.
- `services/trainer/` and `services/tester/`: execution images for model-repo CI workloads.

Each component directory now includes:
- `Dockerfile`
- `README.md`
- `bitbucket-pipelines.yml` (component-level pipeline template)
- `.env.example` (component-level environment contract)

## CI/CD
- Main repo pipeline: `.bitbucket/pipelines.yml`
- Build helper: `scripts/cicd/build_component.sh`
- Deploy helper: `scripts/cicd/deploy_component.sh`

### Kubernetes Layout
- Base manifests: `infra/k8s/base/`
- Component manifests: `infra/k8s/components/`
- Optional monitoring integration: `infra/k8s/monitoring/`

## Model Onboarding Flow
Platform deployment and model onboarding are separated:
- Platform repo (`cicd/`) deploys runtime components.
- Model repo runs PR checks and, on merge, trains/registers/promotes models through MLflow.

Use `model-repo-template/` as the starter repository for teams adding new models.

## Quick Start
1. Configure Bitbucket variables from `docs/bitbucket-secrets.md`.
2. Push to `develop` to build/deploy components to dev namespace.
3. Push to `main` and run manual prod deploy steps per component.
4. Onboard model teams with `model-repo-template/README.md`.
