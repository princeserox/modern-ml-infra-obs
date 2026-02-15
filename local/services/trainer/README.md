# trainer service

## Purpose
Executes model training entrypoints for model projects.

## Build
```bash
docker build -f services/trainer/Dockerfile -t trainer:local .
```

## Runtime
- Uses `ml_pipeline.training.run` by default.
- Loads dataset contract and logs metrics/artifacts into MLflow.
