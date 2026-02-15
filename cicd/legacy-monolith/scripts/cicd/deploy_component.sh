#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <component>"
  exit 1
fi

component="$1"

: "${REGISTRY_HOST:?REGISTRY_HOST is required}"
: "${REGISTRY_NAMESPACE:?REGISTRY_NAMESPACE is required}"
: "${IMAGE_TAG:?IMAGE_TAG is required}"

k8s_namespace="${K8S_NAMESPACE:-ml-platform}"
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
base_dir="${root_dir}/infra/k8s/base"
component_manifest="${root_dir}/infra/k8s/components/${component}.yaml"

if [[ ! -f "${component_manifest}" ]]; then
  echo "Missing component manifest: ${component_manifest}"
  exit 2
fi

image="${REGISTRY_HOST}/${REGISTRY_NAMESPACE}/${component}:${IMAGE_TAG}"
render_dir="$(mktemp -d)"

cleanup() {
  rm -rf "${render_dir}"
}
trap cleanup EXIT

render() {
  local src="$1"
  local out="$2"
  sed \
    -e "s|__NAMESPACE__|${k8s_namespace}|g" \
    -e "s|__IMAGE__|${image}|g" \
    "$src" > "$out"
}

render "${base_dir}/namespace.yaml" "${render_dir}/namespace.yaml"
render "${base_dir}/platform-config.yaml" "${render_dir}/platform-config.yaml"
render "${component_manifest}" "${render_dir}/${component}.yaml"

kubectl apply -f "${render_dir}/namespace.yaml"
kubectl apply -f "${render_dir}/platform-config.yaml"
kubectl apply -f "${render_dir}/${component}.yaml"

if [[ "${ENABLE_SERVICEMONITOR:-false}" == "true" ]]; then
  sm_manifest="${root_dir}/infra/k8s/monitoring/${component}-servicemonitor.yaml"
  if [[ -f "${sm_manifest}" ]]; then
    render "${sm_manifest}" "${render_dir}/${component}-servicemonitor.yaml"
    kubectl apply -f "${render_dir}/${component}-servicemonitor.yaml"
  fi
fi

echo "Deployed component=${component} namespace=${k8s_namespace} image=${image}"
