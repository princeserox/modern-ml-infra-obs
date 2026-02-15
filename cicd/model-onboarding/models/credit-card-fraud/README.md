# Credit Card Fraud Model

This model is derived from the capstone notebook (`capstone/notebooks/capstone_week9.ipynb`) and serves as the first enterprise onboarding model.

## What It Implements
- loads `creditcard.csv` from S3-compatible storage (or local path for tests).
- evaluates candidate models with 5-fold CV under `undersample` and `smote`.
- selects best strategy by AUPRC.
- calibrates probabilities and applies F1-optimized threshold.
- logs model, metrics, and notebook-style validation artifacts to MLflow.

## Dataset Contract
Expected CSV columns:
- features: `Time`, `V1..V28`, `Amount`
- target: `Class`

## Config Contract
`config.yaml` includes:
- `training_data.dataset_name=creditcard-fraud`
- `training_data.version=latest`
- `training_data.target_column=Class`
- `training_data.file_format=csv`
- `training_data.uri_env=CREDIT_CARD_FRAUD_DATASET_URI`

## Required Environment Variables
Required:
- `MLFLOW_TRACKING_URI`
- one dataset URI variable:
- `CREDIT_CARD_FRAUD_DATASET_URI` (preferred)
- `CREDIT_FRAUD_DATASET_URI` (legacy compatibility)
- `MODEL_DATASET_URI` (global fallback)

S3 auth (if needed):
- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `AWS_SESSION_TOKEN` (optional)
- `AWS_DEFAULT_REGION` (optional)
- `MODEL_S3_ENDPOINT_URL` (optional for S3-compatible stores)

## MLflow Artifacts Logged
Under `reports/` and `reports/figures/`:
- validation PR curve
- validation ROC curve
- validation threshold sweep
- validation confusion matrix
- serialized curve payload (`validation_curves.json`)

## CI Behavior
- PR: tests + contract validation only.
- `main`: Prefect flow runs validate/install/train/evaluate/register for changed model folders.
- Promotion to `Production` is manual through MLflow UI.

## Quality Gates (defaults)
- `MIN_AUPRC_THRESHOLD=0.80`
- `MIN_ROCAUC_THRESHOLD=0.95`

Override thresholds via repository/deployment variables when needed.
