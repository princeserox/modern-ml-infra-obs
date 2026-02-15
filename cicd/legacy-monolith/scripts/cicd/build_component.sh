#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <component>"
  exit 1
fi

component="$1"

: "${REGISTRY_HOST:?REGISTRY_HOST is required}"
: "${REGISTRY_NAMESPACE:?REGISTRY_NAMESPACE is required}"
: "${REGISTRY_USER:?REGISTRY_USER is required}"
: "${REGISTRY_PASSWORD:?REGISTRY_PASSWORD is required}"

image_tag="${IMAGE_TAG:-${BITBUCKET_COMMIT:-$(git rev-parse --short HEAD)}}"
image_prefix="${REGISTRY_HOST}/${REGISTRY_NAMESPACE}"

case "${component}" in
  fastapi)
    dockerfile="services/fastapi/Dockerfile"
    image_name="fastapi"
    ;;
  mlflow)
    dockerfile="services/mlflow/Dockerfile"
    image_name="mlflow"
    ;;
  prefect-worker)
    dockerfile="services/prefect/Dockerfile"
    image_name="prefect-worker"
    ;;
  mlflow-exporter)
    dockerfile="services/observability/Dockerfile"
    image_name="mlflow-exporter"
    ;;
  *)
    echo "Unknown component: ${component}"
    exit 2
    ;;
esac

image="${image_prefix}/${image_name}:${image_tag}"

echo "Logging in to ${REGISTRY_HOST}"
echo "${REGISTRY_PASSWORD}" | docker login "${REGISTRY_HOST}" -u "${REGISTRY_USER}" --password-stdin

echo "Building ${component} => ${image}"
docker build -f "${dockerfile}" -t "${image}" .

echo "Pushing ${image}"
docker push "${image}"

echo "Build/push complete for component=${component} tag=${image_tag}"
