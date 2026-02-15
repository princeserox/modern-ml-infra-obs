import logging
import os
import time

from mlflow.tracking import MlflowClient
from prometheus_client import Gauge, start_http_server

from ml_pipeline.common.config import get_settings


LOGGER = logging.getLogger(__name__)

MODEL_VERSION_INFO = Gauge(
    "mlflow_model_version_info",
    "Registered model version info (always 1 when present).",
    ["model_name", "version", "current_stage", "status", "run_id", "pushed_by"],
)

MODEL_VERSION_CREATED_TS = Gauge(
    "mlflow_model_version_created_timestamp_seconds",
    "Unix timestamp when this model version was created.",
    ["model_name", "version"],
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

EXPORTER_LAST_SCRAPE_TS = Gauge(
    "mlflow_exporter_last_scrape_timestamp_seconds",
    "Unix timestamp of the last MLflow scrape attempt.",
)


def _to_stage_name(stage: str | None) -> str:
    return stage or "None"


def _resolve_user_id(client: MlflowClient, run_id: str | None) -> str:
    if not run_id:
        return "unknown"
    try:
        run = client.get_run(run_id)
        return run.info.user_id or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def scrape_registry(client: MlflowClient):
    MODEL_VERSION_INFO.clear()
    MODEL_VERSION_CREATED_TS.clear()
    MODEL_VERSIONS_BY_STAGE.clear()
    MODEL_PRODUCTION_VERSION.clear()

    stage_counts: dict[tuple[str, str], int] = {}
    registered_models = client.search_registered_models()

    for registered_model in registered_models:
        model_name = registered_model.name
        versions = client.search_model_versions(f"name='{model_name}'")

        for mv in versions:
            stage = _to_stage_name(mv.current_stage)
            status = mv.status or "UNKNOWN"
            run_id = mv.run_id or ""
            pushed_by = _resolve_user_id(client, run_id)

            MODEL_VERSION_INFO.labels(
                model_name=model_name,
                version=str(mv.version),
                current_stage=stage,
                status=status,
                run_id=run_id,
                pushed_by=pushed_by,
            ).set(1)

            created_ms = getattr(mv, "creation_timestamp", None)
            if created_ms is not None:
                MODEL_VERSION_CREATED_TS.labels(
                    model_name=model_name,
                    version=str(mv.version),
                ).set(float(created_ms) / 1000.0)

            stage_counts[(model_name, stage)] = stage_counts.get((model_name, stage), 0) + 1

            if stage.lower() == "production":
                MODEL_PRODUCTION_VERSION.labels(
                    model_name=model_name,
                    version=str(mv.version),
                    pushed_by=pushed_by,
                ).set(1)

    for (model_name, stage), count in stage_counts.items():
        MODEL_VERSIONS_BY_STAGE.labels(model_name=model_name, current_stage=stage).set(count)


def main():
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    settings = get_settings()
    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)

    exporter_port = int(os.getenv("MLFLOW_EXPORTER_PORT", "9105"))
    scrape_interval = int(os.getenv("MLFLOW_EXPORTER_SCRAPE_INTERVAL_SECONDS", "30"))

    start_http_server(exporter_port)
    LOGGER.info("Started MLflow exporter on :%s", exporter_port)

    while True:
        now = time.time()
        EXPORTER_LAST_SCRAPE_TS.set(now)
        try:
            scrape_registry(client)
            EXPORTER_SCRAPE_SUCCESS.set(1)
        except Exception as exc:  # noqa: BLE001
            EXPORTER_SCRAPE_SUCCESS.set(0)
            LOGGER.exception("Failed scraping MLflow registry: %s", exc)
        time.sleep(scrape_interval)


if __name__ == "__main__":
    main()
