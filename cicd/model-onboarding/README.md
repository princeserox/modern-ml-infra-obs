# Model Onboarding Repository

This repository is the enterprise contract for adding new models.

## Architecture Contract
- PR merge is blocked when model contract checks or onboarding unit tests fail.
- Merge to `main` triggers Prefect orchestration for changed model folders only.
- Prefect orchestrates: validate contract -> build isolated runtime -> train -> evaluate -> register in MLflow.
- Promotion to `Production` is manual in MLflow UI after review.

## Bitbucket Repository Settings (Mandatory)
1. Enable Pipelines.
2. Configure branch restrictions for `main`:
- block direct push.
- require pull requests.
- require successful pipeline checks.
- require minimum approvals based on your governance policy.
3. Configure merge checks:
- reject merge when any pipeline step fails.
- reject merge with unresolved tasks/checks.
4. Protect secured variables for `main` execution.

## Pipeline Gates
For pull requests:
- `Unit Tests (model-onboarding)`
- `Validate Model Contract (PR)`

For `main`:
- `Unit Tests (model-onboarding)`
- `Validate Model Contract (main)`
- `Trigger Prefect Onboarding Flow`

## Repository Variables
Set in `Repository settings -> Pipelines -> Repository variables`.

Required:
- `MLFLOW_TRACKING_URI`
- `PREFECT_API_URL`
- `PREFECT_WORK_POOL`

Dataset URI variables:
- For each changed model, preflight requires one dataset URI env var.
- Preferred source is `training_data.uri_env` in model `config.yaml`.
- Fallbacks are automatically recognized:
- `<MODEL_ID_UPPER>_DATASET_URI` (e.g. `CREDIT_CARD_FRAUD_DATASET_URI`)
- `MODEL_DATASET_URI`
- Legacy alias still accepted for capstone parity: `CREDIT_FRAUD_DATASET_URI`

Optional:
- `PREFECT_API_KEY`
- `MLFLOW_EXPERIMENT_NAME`
- `PREFECT_DEPLOYMENT_NAME` (default `model-onboarding`)
- `PREFECT_DEPLOYMENT_FULL_NAME` (default `model-onboarding-flow/model-onboarding`)
- `WAIT_FOR_PREFECT_RUN` (default `true`)
- `PREFECT_MODEL_VENV_ROOT` (default `/tmp/prefect-model-venvs`)
- `PLATFORM_RELOAD_URL`
- `PLATFORM_RELOAD_TOKEN`
- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `AWS_SESSION_TOKEN`
- `AWS_DEFAULT_REGION`
- `MODEL_S3_ENDPOINT_URL`

## Preflight Behavior on `main`
The `Trigger Prefect Onboarding Flow` step runs `scripts/preflight_prefect_pipeline.sh` and fails early when:
- required pipeline vars are missing.
- Prefect CLI is unavailable.
- `PREFECT_WORK_POOL` cannot be inspected.
- changed model folders do not satisfy dataset URI env contract.

## Required Model Folder Contract
Each model folder must include:
- `README.md`
- `metadata.yaml`
- `config.yaml`
- `requirements.txt`
- `train.py`
- `evaluate.py`
- `src/<python_package>/__init__.py`
- `notebooks/`

`config.yaml` contract:
- `model_name` is required.
- `features.request_fields` list is required.
- `training_data` is required with:
- `dataset_name`
- `version`
- `target_column`
- `file_format`
- optional `uri_env` (must be env-var format, e.g. `MY_MODEL_DATASET_URI`).

`requirements.txt` reproducibility rule:
- every dependency must be pinned (`==`).
- unpinned specs (`>=`, `<=`, `~=`, etc.) fail validation.
- nested includes (`-r`, `-c`) are blocked.

## Model Runtime Isolation (Prefect)
`scripts/prefect_model_onboarding_flow.py` now creates per-model virtual environments keyed by model+requirements hash.

Behavior:
- avoids dependency collisions between model projects.
- installs each model's pinned `requirements.txt` into its own runtime.
- runs `train.py` and `evaluate.py` with that model-specific Python interpreter.
- runs only `selected_models` passed by CI change detection.
- does not auto-discover and train all model folders when `selected_models` is empty.

## New Model Scaffolding
Use the scaffolder to create a contract-compliant model quickly:

```bash
python scripts/new_model.py my-model-id
```

Optional flags:
- `--model-name <mlflow-name>`
- `--owner <team-or-user>`
- `--force`

The scaffold includes:
- required files/folders.
- pinned default requirements.
- `training_data.uri_env` wiring.
- starter `train.py` / `evaluate.py` / `workflow.py`.

## Blueprint Folder (`models/TEMPLATE`)
`models/TEMPLATE/` is now included as a copy-ready blueprint.

Usage pattern:
1. Copy `models/TEMPLATE` to `models/<new-model-id>`.
2. Rename package `src/template_model` to your package name.
3. Update config/metadata/requirements/train/evaluate.
4. Set dataset URI variable from `training_data.uri_env`.

Important behavior:
- `models/TEMPLATE` is excluded from changed-model detection.
- Prefect onboarding discovery also excludes `TEMPLATE`.
- This prevents accidental onboarding runs for blueprint files.

Recommendation:
- Prefer `scripts/new_model.py` for fastest setup.
- Use `models/TEMPLATE` when teams want explicit copy/paste onboarding.

## Local Pre-Commit Checks
To catch contract issues before PR:

```bash
pip install pre-commit
pre-commit install
pre-commit run --all-files
```

Pre-commit config lives in:
- `.pre-commit-config.yaml`

Hook behavior:
- inspects changed files under `models/`.
- resolves changed model folders (excluding `models/TEMPLATE`).
- runs `scripts/validate_model_project.py` for each changed model.
- enforces pinned requirements rule locally before commit.

## CI/CD Scripts
- `scripts/new_model.py`
- `scripts/detect_changed_models.py`
- `scripts/precommit_validate_models.py`
- `scripts/validate_model_project.py`
- `scripts/validate_changed_models.sh`
- `scripts/validate_dataset_env_contract.py`
- `scripts/preflight_prefect_pipeline.sh`
- `scripts/prefect_model_onboarding_flow.py`
- `scripts/register_prefect_deployment.sh`
- `scripts/trigger_prefect_changed_models.py`

See `scripts/README.md` for execution details.

## Tests
- `tests/test_contract_validations.py`

Run locally:

```bash
pip install --no-cache-dir -r requirements-ci.txt
pytest -q tests
```

## First Production Model
`models/credit-card-fraud/` is pre-wired from capstone flow behavior.

Preferred dataset URI variable:
- `CREDIT_CARD_FRAUD_DATASET_URI=s3://<bucket>/<path>/creditcard.csv`

Also accepted for compatibility:
- `CREDIT_FRAUD_DATASET_URI`
- `MODEL_DATASET_URI`

## Onboarding Workflow
1. Scaffold a model (`scripts/new_model.py`) or copy an existing model folder.
2. Update metadata/config/features/requirements/train/evaluate.
3. Open PR.
4. Ensure PR passes pipeline gates.
5. Merge to `main`.
6. Prefect run executes onboarding for changed model folders.
7. Review in MLflow UI and promote manually when approved.
