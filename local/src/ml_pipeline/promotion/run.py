import argparse
from datetime import datetime, UTC
from pathlib import Path
import json
import os

from mlflow.tracking import MlflowClient

from ml_pipeline.common.config import get_settings


ROOT = Path(__file__).resolve().parents[3]


def _audit_log_path() -> Path:
    raw = os.getenv("PROMOTION_AUDIT_LOG_PATH")
    if raw:
        return Path(raw)
    return ROOT / "logs" / "promotion_events.jsonl"


def _append_audit_event(event: dict):
    path = _audit_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, sort_keys=True) + "\n")


def promote_version(model_version: str, model_name: str | None = None, stage: str = "Production"):
    settings = get_settings()
    resolved_model_name = model_name or settings.mlflow_model_name

    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    mv = client.get_model_version(name=resolved_model_name, version=model_version)
    run = client.get_run(mv.run_id) if mv.run_id else None
    run_tags = run.data.tags if run else {}

    promoted_by = (
        os.getenv("MLFLOW_PROMOTED_BY")
        or (run.info.user_id if run else None)
        or "unknown"
    )
    source_commit = (
        os.getenv("GIT_COMMIT")
        or run_tags.get("mlflow.source.git.commit")
        or run_tags.get("git_commit")
        or "unknown"
    )

    client.transition_model_version_stage(
        name=resolved_model_name,
        version=model_version,
        stage=stage,
        archive_existing_versions=True,
    )

    event = {
        "event_type": "model_promotion",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "model_name": resolved_model_name,
        "model_version": str(model_version),
        "target_stage": stage,
        "source_run_id": mv.run_id or "",
        "promoted_by": promoted_by,
        "source_commit": source_commit,
    }
    _append_audit_event(event)

    return {
        "model_name": resolved_model_name,
        "model_version": model_version,
        "stage": stage,
        "promoted_by": promoted_by,
        "source_run_id": mv.run_id,
        "source_commit": source_commit,
        "audit_event_path": str(_audit_log_path()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--stage", default="Production")
    args = parser.parse_args()

    print(promote_version(model_version=args.model_version, stage=args.stage))


if __name__ == "__main__":
    main()
