from ml_pipeline.testing import run as testing_run


class DummyModel:
    def predict(self, data):
        return [0] * len(data)


class DummyMlflow:
    def __init__(self, loader):
        self.pyfunc = type("PyFunc", (), {"load_model": staticmethod(loader)})()

    @staticmethod
    def set_tracking_uri(_):
        return None


def test_evaluate_uses_model_version(monkeypatch):
    captured = {}

    def fake_load_model(uri):
        captured["uri"] = uri
        return DummyModel()

    monkeypatch.setattr(testing_run, "mlflow", DummyMlflow(fake_load_model))

    result = testing_run.evaluate(model_version="7", min_accuracy=0.0, min_f1_macro=0.0)

    assert result["model_uri"].endswith("/7")
    assert captured["uri"] == result["model_uri"]
    assert bool(result["passed"]) is True


def test_evaluate_fails_quality_gate(monkeypatch):
    monkeypatch.setattr(testing_run, "mlflow", DummyMlflow(lambda _: DummyModel()))

    result = testing_run.evaluate(model_version="9", min_accuracy=0.99, min_f1_macro=0.99)

    assert bool(result["passed"]) is False
