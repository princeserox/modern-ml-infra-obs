#!/usr/bin/env bash
set -euo pipefail

# Backward-compatible wrapper to deploy all platform components.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEPLOY_COMPONENT="${ROOT_DIR}/scripts/cicd/deploy_component.sh"

for component in fastapi mlflow prefect-worker mlflow-exporter; do
  "${DEPLOY_COMPONENT}" "${component}"
done

echo "Platform component deployment complete"
