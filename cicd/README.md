# Enterprise MLOps Architecture (Kubernetes)

This `cicd/` folder is the enterprise, microservice-oriented replacement for the previous monolithic setup.

## Why This Exists
- The old all-in-one structure was hard to run in enterprise environments.
- This layout splits platform responsibilities into independently deployable services.
- Data stores and observability are externalized (DBA-managed DB, shared Prometheus/Grafana, shared object storage).

## Top-Level Architecture
- `model-serving/`: FastAPI inference service (single + bulk predictions) with contract auto-refresh.
- `mlflow/`: MLflow tracking and registry service.
- `prefect/`: Prefect worker deployment artifacts.
- `mlflow-exporter/`: Prometheus metrics exporter for MLflow registry state.
- `model-onboarding/`: model repo template + contract checks + Prefect onboarding flow.
- `legacy-monolith/`: archived previous structure for reference only.

## End-to-End Runtime Flow
1. Developer creates/updates a model in `model-onboarding/models/<model-id>/`.
2. PR pipeline runs onboarding unit tests and strict model contract validation.
3. Merge to `main` runs preflight checks (vars, Prefect API/work pool, dataset URI env contract).
4. Pipeline registers/triggers Prefect deployment for changed model IDs.
5. Prefect executes per-model isolated runtime:
- validate contract
- create model-specific virtualenv
- install pinned requirements
- run train
- run evaluate
  - only for explicitly changed model IDs passed from CI (no implicit full retrain)
6. Successful training/evaluation registers model version in MLflow.
7. Promotion to `Production` is manual in MLflow UI after review.
8. `model-serving` resolves model by stage/version from MLflow and serves predictions.
9. Metrics are exposed to shared observability stack.

## Component Deployment Model
Each component folder is independently deployable and includes:
- `Dockerfile`
- `bitbucket-pipelines.yml`
- `.env.example`
- `k8s/` manifests
- service-specific `README.md`

This allows per-service release cadence without rebuilding all components.

## Bitbucket Setup (Global Checklist)
1. Enable Pipelines in each service repo.
2. Apply branch restrictions:
- block direct push to protected branches.
- require successful pipeline checks.
- require approvals per governance policy.
3. Configure deployment environments (`dev`, `prod`) where applicable.
4. Configure repository/deployment variables and secure secrets.
5. Ensure merge checks block merges on any failed step.

## Security Considerations
- Prefer centralized auth at ingress/proxy layer (OIDC) over app-specific custom auth.
- Azure AD (Microsoft Entra ID) can be integrated with this architecture.

Recommended enforcement pattern:
- `model-serving`: validate Entra JWT or protect route behind OIDC proxy.
- `mlflow`: protect UI/API behind ingress + `oauth2-proxy` with Entra OIDC.
- `prefect`: protect UI/API behind ingress + OIDC proxy; worker auth stays non-interactive.
- `model-onboarding`: use service principal/workload identity for pipeline credentials.
- `mlflow-exporter`: internal-only service + network policy + least-privilege RBAC.

Baseline hardening checklist:
- enforce TLS at ingress.
- namespace-scoped secrets + least-privilege service accounts.
- prefer workload identity over long-lived static keys.
- enforce Kubernetes `NetworkPolicy`.
- enable audit logging at ingress/proxy/registry APIs.

## Model Onboarding Contract
Each model folder must include:
- `README.md`
- `metadata.yaml`
- `config.yaml`
- `requirements.txt` (pinned versions)
- `train.py`
- `evaluate.py`
- `src/<package>/__init__.py`
- `notebooks/`

Mandatory config contract:
- `model_name`
- `features.request_fields`
- `training_data.dataset_name`
- `training_data.version`
- `training_data.target_column`
- `training_data.file_format`
- optional `training_data.uri_env`

Local contributor support in `model-onboarding/`:
- `.pre-commit-config.yaml` for pre-commit model contract checks.
- `models/TEMPLATE/` blueprint folder for copy-based onboarding.

## Inference Capabilities (`model-serving`)
- `POST /predict/{model_id}`
- `POST /predict-bulk/{model_id}` (CSV/Parquet input, CSV/Parquet/JSON output)
- `POST /models/reload`
- `GET /metrics`

Runtime behavior:
- signature-based contract refresh without restart.
- workflow module reload for model code changes.

## Testing and Quality Gates
- `model-serving` has dedicated tests in `model-serving/tests/`.
- `model-onboarding` has dedicated tests in `model-onboarding/tests/`.
- both services run unit tests in Bitbucket pipelines before deploy-triggering steps.

## Operational Docs
Detailed docs are maintained per component:
- `model-serving/README.md`
- `mlflow/README.md`
- `prefect/README.md`
- `mlflow-exporter/README.md`
- `model-onboarding/README.md`

Additional script-level docs:
- `model-onboarding/scripts/README.md`
