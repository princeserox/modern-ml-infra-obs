# fastapi service

## Purpose
Serves model predictions and model metadata APIs.

## Build
```bash
docker build -f services/fastapi/Dockerfile -t fastapi:local .
```

## Runtime
- Port: `8000`
- Depends on MLflow tracking URI and model registry access.
- Exposes `/health`, `/metrics`, `/predict/{model_id}`.
