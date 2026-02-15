# Observability Assets

These files are optional local/reference assets only.

Enterprise runtime expectation for this repo:
- Prometheus and Grafana are already provided by the shared platform.
- Platform services expose `/metrics`.
- Optional `ServiceMonitor` manifests for integration are in `infra/k8s/monitoring/`.

You do not need to deploy the local `observability/grafana` and `observability/prometheus` stacks in enterprise environments.
