# mlflow service

## Purpose
Hosts MLflow tracking server and model registry.

## Build
```bash
docker build -f services/mlflow/Dockerfile -t mlflow:local .
```

## Runtime
- Port: `5000`
- Requires backend store URI and artifact store credentials.
