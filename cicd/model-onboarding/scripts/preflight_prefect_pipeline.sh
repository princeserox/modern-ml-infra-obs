#!/usr/bin/env bash
set -euo pipefail

fail() {
  echo "PRECHECK_ERROR: $*" >&2
  exit 1
}

require_var() {
  local name="$1"
  if [[ -z "${!name:-}" ]]; then
    fail "Missing required environment variable: ${name}"
  fi
}

echo "[precheck] resolving changed models"
changed_models="$(python scripts/detect_changed_models.py || true)"
if [[ -z "${changed_models}" ]]; then
  echo "[precheck] no changed model directories detected; skipping Prefect checks"
  exit 0
fi

echo "[precheck] changed models:"
echo "${changed_models}"

echo "[precheck] validating required pipeline variables"
require_var "MLFLOW_TRACKING_URI"
require_var "PREFECT_API_URL"
require_var "PREFECT_WORK_POOL"

echo "[precheck] validating dataset URI env contract for changed models"
mapfile -t changed_model_dirs < <(printf '%s\n' "${changed_models}" | sed '/^$/d')
if [[ "${#changed_model_dirs[@]}" -gt 0 ]]; then
  python scripts/validate_dataset_env_contract.py "${changed_model_dirs[@]}"
fi

echo "[precheck] checking Prefect CLI availability"
prefect version >/dev/null

echo "[precheck] checking Prefect API/work pool connectivity"
prefect work-pool inspect "${PREFECT_WORK_POOL}" >/dev/null

echo "[precheck] validation passed"
