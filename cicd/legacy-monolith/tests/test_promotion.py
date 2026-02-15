import json

from ml_pipeline.promotion import run as promotion_run


class DummyRunInfo:
    user_id = "tester-user"


class DummyRunData:
    tags = {"mlflow.source.git.commit": "abc123"}


class DummyRun:
    info = DummyRunInfo()
    data = DummyRunData()


class DummyModelVersion:
    run_id = "run-1"


class DummyClient:
    def __init__(self, tracking_uri: str):
        self.tracking_uri = tracking_uri
        self.transition_calls = []

    def get_model_version(self, name: str, version: str):
        return DummyModelVersion()

    def get_run(self, run_id: str):
        assert run_id == "run-1"
        return DummyRun()

    def transition_model_version_stage(self, name: str, version: str, stage: str, archive_existing_versions: bool):
        self.transition_calls.append((name, version, stage, archive_existing_versions))


def test_promote_version_writes_audit_log(monkeypatch, tmp_path):
    audit_path = tmp_path / "promotion_events.jsonl"
    monkeypatch.setenv("PROMOTION_AUDIT_LOG_PATH", str(audit_path))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    monkeypatch.setattr(promotion_run, "MlflowClient", DummyClient)

    result = promotion_run.promote_version(model_version="12", model_name="iris-model", stage="Production")

    assert result["model_name"] == "iris-model"
    assert result["model_version"] == "12"
    assert result["promoted_by"] == "tester-user"
    assert result["source_commit"] == "abc123"
    assert audit_path.is_file()

    lines = [line for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["event_type"] == "model_promotion"
    assert payload["model_name"] == "iris-model"
    assert payload["model_version"] == "12"
