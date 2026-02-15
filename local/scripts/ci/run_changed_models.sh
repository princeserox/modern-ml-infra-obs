#!/usr/bin/env bash
set -euo pipefail

changed_models=$(python scripts/ci/detect_changed_models.py || true)

if [[ -z "${changed_models}" ]]; then
  echo "No model folder changes detected; skipping per-model training checks."
  exit 0
fi

echo "Changed model projects:"
echo "${changed_models}"

export PYTHONPATH="src"
export MLFLOW_TRACKING_URI="file:/tmp/mlruns-ci"
export MLFLOW_REGISTER_MODEL="false"
export MLFLOW_PROMOTE_TO_PRODUCTION="false"

while IFS= read -r model_dir; do
  [[ -z "${model_dir}" ]] && continue

  python scripts/ci/validate_model_project.py "${model_dir}"

  echo "Running ${model_dir}/train.py"
  python "${model_dir}/train.py"

  echo "Running ${model_dir}/evaluate.py"
  python "${model_dir}/evaluate.py"
done <<< "${changed_models}"
