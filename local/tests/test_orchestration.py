from ml_pipeline.orchestration.local_pipeline import run_pipeline


def test_run_pipeline_promotes_on_pass(monkeypatch):
    monkeypatch.setattr(
        "ml_pipeline.orchestration.local_pipeline.train",
        lambda: {"model_version": "11", "accuracy": 0.95, "f1_macro": 0.95},
    )
    monkeypatch.setattr(
        "ml_pipeline.orchestration.local_pipeline.evaluate",
        lambda model_version: {"passed": True, "model_uri": f"models:/iris-model/{model_version}"},
    )
    monkeypatch.setattr(
        "ml_pipeline.orchestration.local_pipeline.promote_version",
        lambda model_version, stage: {"model_version": model_version, "stage": stage},
    )

    result = run_pipeline(promote_on_pass=True)

    assert result["promotion"] == {"model_version": "11", "stage": "Production"}
