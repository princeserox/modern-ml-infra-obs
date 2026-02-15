# Model-Onboarding Tests

Current scope:
- contract validation behavior (`validate_model_project.py`)
- dataset URI env contract behavior (`validate_dataset_env_contract.py`)
- changed-model detection and `models/TEMPLATE` exclusions

Run:

```bash
pip install --no-cache-dir -r requirements-ci.txt
pytest -q tests
```
