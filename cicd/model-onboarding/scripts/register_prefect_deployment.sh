#!/usr/bin/env bash
set -euo pipefail

flow_entrypoint="${PREFECT_FLOW_ENTRYPOINT:-scripts/prefect_model_onboarding_flow.py:model_onboarding_flow}"
deployment_name="${PREFECT_DEPLOYMENT_NAME:-model-onboarding}"
work_pool="${PREFECT_WORK_POOL:-kubernetes-pool}"

prefect deployment build "${flow_entrypoint}" \
  -n "${deployment_name}" \
  --pool "${work_pool}" \
  --apply

echo "Registered Prefect deployment ${deployment_name} on pool ${work_pool}"
