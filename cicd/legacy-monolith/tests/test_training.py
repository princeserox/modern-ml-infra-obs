from ml_pipeline.training.run import train


def test_train_returns_metrics(monkeypatch, tmp_path):
    tracking_uri = f"file:{tmp_path}/mlruns"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "test-exp")
    monkeypatch.setenv("MLFLOW_REGISTER_MODEL", "false")

    result = train()
    assert "accuracy" in result
    assert "f1_macro" in result
