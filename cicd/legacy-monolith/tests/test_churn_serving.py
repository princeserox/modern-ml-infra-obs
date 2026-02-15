from fastapi.testclient import TestClient

from ml_pipeline.serving import app as serving_app


class DummyModel:
    def predict(self, data):
        return [1]


class DummyManager:
    def get_model(self, model_uri: str):
        return DummyModel()

    def loaded_uris(self):
        return []


def test_churn_parameter_discovery(monkeypatch):
    serving_app.model_manager = DummyManager()

    client = TestClient(serving_app.app)
    response = client.get("/models/churn/parameters")

    assert response.status_code == 200
    body = response.json()
    assert body["model_id"] == "churn"
    assert len(body["request_fields"]) == 5
    assert "age" in body["sample_payload"]


def test_churn_predict_success(monkeypatch):
    serving_app.model_manager = DummyManager()

    client = TestClient(serving_app.app)
    response = client.post(
        "/predict/churn",
        json={
            "age": 42,
            "monthly_charges": 95,
            "tenure_months": 18,
            "support_tickets": 2,
            "contract_months": 12,
        },
    )

    assert response.status_code == 200
    assert response.json()["model_id"] == "churn"


def test_churn_predict_validation_error(monkeypatch):
    serving_app.model_manager = DummyManager()

    client = TestClient(serving_app.app)
    response = client.post(
        "/predict/churn",
        json={
            "monthly_charges": 95,
            "tenure_months": 18,
        },
    )

    assert response.status_code == 422
    assert "detail" in response.json()
