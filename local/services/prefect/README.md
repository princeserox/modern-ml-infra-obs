# prefect-worker service

## Purpose
Runs Prefect worker that orchestrates model train/evaluate/promote flows.

## Build
```bash
docker build -f services/prefect/Dockerfile -t prefect-worker:local .
```

## Runtime
- Starts process worker for `default-agent-pool`.
- Requires Prefect API URL and auth credentials.
