#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

echo "== Ensuring Postgres services are running =="
docker compose up -d mlflow-db >/dev/null
docker compose --profile appdb up -d app-db >/dev/null

echo
echo "== Published host ports =="
docker ps --format '{{.Names}}\t{{.Ports}}' | grep -E 'local-mlflow-db-1|local-app-db-1'

echo
echo "== Verifying credentials inside DB containers =="
docker compose exec -T mlflow-db sh -lc "PGPASSWORD='${MLFLOW_DB_PASSWORD:-mlflow}' psql -U '${MLFLOW_DB_USER:-mlflow}' -d '${MLFLOW_DB_NAME:-mlflow}' -c 'select current_user, current_database();'"
docker compose exec -T app-db sh -lc "PGPASSWORD='${APP_DB_PASSWORD:-app}' psql -U '${APP_DB_USER:-app}' -d '${APP_DB_NAME:-app}' -c 'select current_user, current_database();'"

echo
echo "== Host TCP port reachability =="
python3 - <<'PY'
import socket

targets = [("localhost", 5433, "mlflow-db"), ("localhost", 5432, "app-db")]
for host, port, name in targets:
    s = socket.socket()
    s.settimeout(2)
    rc = s.connect_ex((host, port))
    s.close()
    status = "open" if rc == 0 else f"closed(rc={rc})"
    print(f"{name}: {host}:{port} -> {status}")
PY

echo
echo "== pgAdmin Connection Values =="
echo "[MLflow DB]"
echo "Host: localhost"
echo "Port: 5433"
echo "Maintenance DB: ${MLFLOW_DB_NAME:-mlflow}"
echo "Username: ${MLFLOW_DB_USER:-mlflow}"
echo "Password: ${MLFLOW_DB_PASSWORD:-mlflow}"
echo
echo "[App/Training Config DB]"
echo "Host: localhost"
echo "Port: 5432"
echo "Maintenance DB: ${APP_DB_NAME:-app}"
echo "Username: ${APP_DB_USER:-app}"
echo "Password: ${APP_DB_PASSWORD:-app}"
