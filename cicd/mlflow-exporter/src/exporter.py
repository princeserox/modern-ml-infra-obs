from __future__ import annotations

import logging
import os
import time

from mlflow.tracking import MlflowClient
from prometheus_client import Gauge, start_http_server

LOGGER = logging.getLogger(__name__)

MODEL_VERSION_INFO = Gauge(
    "mlflow_model_version_info",
    "Registered model version info (always 1 when present).",
    ["model_name", "version", "current_stage", "status", "run_id", "pushed_by"],
)
MODEL_VERSIONS_BY_STAGE = Gauge(
    "mlflow_model_versions_by_stage",
    "Number of model versions per model and stage.",
    ["model_name", "current_stage"],
)
MODEL_PRODUCTION_VERSION = Gauge(
    "mlflow_model_production_version",
    "Current production model version marker (1 means selected for production).",
    ["model_name", "version", "pushed_by"],
)
EXPORTER_SCRAPE_SUCCESS = Gauge(
    "mlflow_exporter_scrape_success",
    "Whether the last MLflow scrape succeeded (1) or failed (0).",
)


def _stage(stage: str | None) -> str:
    return stage or "None"


def _user_id(client: MlflowClient, run_id: str | None) -> str:
    if not run_id:
        return "unknown"
    try:
        return client.get_run(run_id).info.user_id or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def scrape_registry(client: MlflowClient) -> None:
    MODEL_VERSION_INFO.clear()
    MODEL_VERSIONS_BY_STAGE.clear()
    MODEL_PRODUCTION_VERSION.clear()

    stage_counts: dict[tuple[str, str], int] = {}

    for rm in client.search_registered_models():
        name = rm.name
        versions = client.search_model_versions(f"name='{name}'")
        for mv in versions:
            current_stage = _stage(mv.current_stage)
            run_id = mv.run_id or ""
            pushed_by = _user_id(client, run_id)

            MODEL_VERSION_INFO.labels(
                model_name=name,
                version=str(mv.version),
                current_stage=current_stage,
                status=mv.status or "UNKNOWN",
                run_id=run_id,
                pushed_by=pushed_by,
            ).set(1)

            stage_counts[(name, current_stage)] = stage_counts.get((name, current_stage), 0) + 1

            if current_stage.lower() == "production":
                MODEL_PRODUCTION_VERSION.labels(
                    model_name=name,
                    version=str(mv.version),
                    pushed_by=pushed_by,
                ).set(1)

    for (name, stage), count in stage_counts.items():
        MODEL_VERSIONS_BY_STAGE.labels(model_name=name, current_stage=stage).set(count)


def main() -> None:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    port = int(os.getenv("MLFLOW_EXPORTER_PORT", "9105"))
    interval_seconds = int(os.getenv("MLFLOW_EXPORTER_SCRAPE_INTERVAL_SECONDS", "30"))

    client = MlflowClient(tracking_uri=tracking_uri)

    start_http_server(port)
    LOGGER.info("Started exporter on :%s tracking_uri=%s", port, tracking_uri)

    while True:
        try:
            scrape_registry(client)
            EXPORTER_SCRAPE_SUCCESS.set(1)
        except Exception as exc:  # noqa: BLE001
            EXPORTER_SCRAPE_SUCCESS.set(0)
            LOGGER.exception("Failed scraping MLflow registry: %s", exc)
        time.sleep(interval_seconds)


if __name__ == "__main__":
    main()
