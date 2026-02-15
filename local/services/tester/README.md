# tester service

## Purpose
Executes model evaluation and quality gate checks.

## Build
```bash
docker build -f services/tester/Dockerfile -t tester:local .
```

## Runtime
- Default command runs `ml_pipeline.testing.run`.
- Used by CI for pytest execution.
