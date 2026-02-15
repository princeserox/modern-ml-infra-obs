#!/usr/bin/env bash
set -euo pipefail

changed_models="$(python scripts/detect_changed_models.py || true)"

if [[ -z "${changed_models}" ]]; then
  echo "No model folder changes detected; skipping model validation."
  exit 0
fi

echo "Changed model projects:"
echo "${changed_models}"

while IFS= read -r model_dir; do
  [[ -z "${model_dir}" ]] && continue
  python scripts/validate_model_project.py "${model_dir}"
done <<< "${changed_models}"

