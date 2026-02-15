# Model-Onboarding Scripts

This folder contains CI/CD and orchestration scripts used by Bitbucket Pipelines.

## Script Index
- `new_model.py`: scaffold a new contract-compliant model folder.
- `detect_changed_models.py`: detect changed `models/<model-id>` directories from git diff.
- `precommit_validate_models.py`: local pre-commit validator for changed model folders.
- `validate_model_project.py`: strict model contract validator.
- `validate_changed_models.sh`: run contract validation for changed model folders.
- `validate_dataset_env_contract.py`: enforce dataset URI env wiring for changed model folders.
- `preflight_prefect_pipeline.sh`: main-branch prechecks before triggering Prefect.
- `prefect_model_onboarding_flow.py`: Prefect flow that validates, builds isolated runtime, trains and evaluates.
- `register_prefect_deployment.sh`: register deployment from flow entrypoint.
- `trigger_prefect_changed_models.py`: trigger Prefect deployment for changed model IDs.
- `run_changed_models.sh`: local/CI helper for direct script execution outside Prefect.

## Local Pre-Commit Hook
Install from repository root:

```bash
pip install pre-commit
pre-commit install
```

Then run manually when needed:

```bash
pre-commit run --all-files
```

Configured hook:
- `model-onboarding contract + pinned requirements`
- entrypoint: `python scripts/precommit_validate_models.py`
- validates changed model directories under `models/`
- enforces pinned requirements via `validate_model_project.py`

## Typical Main-Branch Execution Order
1. `validate_changed_models.sh`
2. `preflight_prefect_pipeline.sh`
3. `register_prefect_deployment.sh`
4. `trigger_prefect_changed_models.py`

## Dataset URI Env Resolution
For each changed model, `validate_dataset_env_contract.py` resolves candidate env vars in this order:
1. `training_data.uri_env` from model `config.yaml` (if set)
2. `<MODEL_ID_UPPER>_DATASET_URI`
3. legacy aliases for known migrations (currently `CREDIT_FRAUD_DATASET_URI`)
4. `MODEL_DATASET_URI`

If none are set, preflight fails.

## Runtime Isolation
`prefect_model_onboarding_flow.py` creates model-specific virtual environments under:
- `PREFECT_MODEL_VENV_ROOT` (default `/tmp/prefect-model-venvs`)

Each environment key is derived from model path + `requirements.txt` hash.

Execution guardrail:
- Prefect flow executes only models provided in `selected_models`.
- If `selected_models` is empty or omitted, the flow skips and trains nothing.

## Template Exclusions
The following folder is intentionally ignored by changed-model detection and Prefect model discovery:
- `models/TEMPLATE`

This allows you to keep a reusable blueprint in-repo without accidental train/deploy execution.
