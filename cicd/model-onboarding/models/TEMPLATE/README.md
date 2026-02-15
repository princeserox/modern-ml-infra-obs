# TEMPLATE Model Blueprint

This folder is a reusable blueprint for onboarding new models.

## How To Use
1. Copy `models/TEMPLATE` to `models/<your-model-id>`.
2. Rename Python package path `src/template_model` to `src/<your_package_name>`.
3. Update:
- `metadata.yaml`
- `config.yaml`
- `requirements.txt` (keep pinned with `==`)
- `train.py`
- `evaluate.py`
- `src/<package>/workflow.py`
4. Set dataset URI variable in Bitbucket:
- preferred: from `training_data.uri_env` in `config.yaml`
- fallback: `MODEL_DATASET_URI`
5. Open PR and ensure all checks pass.

## Important
- `models/TEMPLATE` is ignored by changed-model detection and Prefect discovery.
- Do not run training from this folder directly in shared environments.

## Alternative (Recommended)
Use scaffolder instead of manual copy:

```bash
python scripts/new_model.py <your-model-id>
```
