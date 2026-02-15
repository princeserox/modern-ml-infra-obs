from fastapi.testclient import TestClient

from ml_pipeline.serving import app as serving_app


class DummyModel:
    def predict(self, data):
        return [1]


class DummyManager:
    def __init__(self):
        self._uris = []

    def get_model(self, model_uri: str):
        if model_uri not in self._uris:
            self._uris.append(model_uri)
        return DummyModel()

    def loaded_uris(self):
        return list(self._uris)


class DummyDatasetRecord:
    def __init__(self, dataset_name: str, version: str):
        import datetime as _dt

        self.dataset_name = dataset_name
        self.version = version
        self.uri = f"s3://training-data/{dataset_name}/{version}/dataset.csv"
        self.file_format = "csv"
        self.target_column = "target"
        self.created_at = _dt.datetime.now(_dt.timezone.utc)
        self.metadata = {"source": "test"}


def test_predict_endpoint_for_model_id(monkeypatch):
    serving_app.model_manager = DummyManager()

    client = TestClient(serving_app.app)
    response = client.post(
        "/predict/iris",
        json={
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == 1
    assert body["model_id"] == "iris"
    assert body["prediction_id"]


def test_legacy_predict_route_removed(monkeypatch):
    serving_app.model_manager = DummyManager()

    client = TestClient(serving_app.app)
    response = client.post(
        "/predict",
        json={
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2,
        },
    )

    assert response.status_code == 404


def test_models_health_and_parameter_discovery(monkeypatch):
    serving_app.model_manager = DummyManager()

    client = TestClient(serving_app.app)

    models_resp = client.get("/models")
    assert models_resp.status_code == 200
    assert "iris" in models_resp.json()["available_models"]
    assert "churn" in models_resp.json()["available_models"]

    params_resp = client.get("/models/iris/parameters")
    assert params_resp.status_code == 200
    params_body = params_resp.json()
    assert params_body["model_id"] == "iris"
    assert len(params_body["request_fields"]) == 4
    assert "sepal_length" in params_body["sample_payload"]

    churn_params = client.get("/models/churn/parameters")
    assert churn_params.status_code == 200
    assert churn_params.json()["model_id"] == "churn"
    assert len(churn_params.json()["request_fields"]) == 5

    health_before = client.get("/health")
    assert health_before.status_code == 200
    assert health_before.json()["loaded_models"] == []

    client.post(
        "/predict/iris",
        json={
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2,
        },
    )

    health_after = client.get("/health")
    assert health_after.status_code == 200
    assert len(health_after.json()["loaded_models"]) == 1


def test_unknown_model_id(monkeypatch):
    serving_app.model_manager = DummyManager()

    client = TestClient(serving_app.app)
    response = client.post("/predict/not-found", json={"x": 1})

    assert response.status_code == 404


def test_metrics_endpoint_exposed(monkeypatch):
    serving_app.model_manager = DummyManager()

    client = TestClient(serving_app.app)
    response = client.get("/metrics")

    assert response.status_code == 200
    assert "fastapi_http_requests_total" in response.text


def test_feedback_endpoint(monkeypatch):
    serving_app.model_manager = DummyManager()

    client = TestClient(serving_app.app)
    pred_resp = client.post(
        "/predict/iris",
        json={
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2,
        },
    )
    assert pred_resp.status_code == 200
    prediction_id = pred_resp.json()["prediction_id"]

    feedback_resp = client.post(
        "/feedback/iris",
        json={"prediction_id": prediction_id, "actual_label": 1},
    )
    assert feedback_resp.status_code == 200
    assert feedback_resp.json()["is_correct"] is True


def test_datasets_endpoint(monkeypatch):
    serving_app.model_manager = DummyManager()
    monkeypatch.setattr(
        serving_app,
        "list_latest_datasets",
        lambda: [DummyDatasetRecord("iris-training", "v1")],
    )

    client = TestClient(serving_app.app)
    response = client.get("/datasets")
    assert response.status_code == 200
    body = response.json()
    assert body["query"]["limit"] == 100
    assert body["datasets"][0]["dataset_name"] == "iris-training"
    assert body["datasets"][0]["version"] == "v1"


def test_datasets_endpoint_filters_and_limit(monkeypatch):
    serving_app.model_manager = DummyManager()
    monkeypatch.setattr(
        serving_app,
        "list_dataset_versions",
        lambda dataset_name: [
            DummyDatasetRecord(dataset_name, "v2"),
            DummyDatasetRecord(dataset_name, "v1"),
        ],
    )

    client = TestClient(serving_app.app)
    response = client.get("/datasets?dataset_name=iris-training&limit=1")
    assert response.status_code == 200
    body = response.json()
    assert body["query"]["dataset_name"] == "iris-training"
    assert body["query"]["limit"] == 1
    assert len(body["datasets"]) == 1
    assert body["datasets"][0]["version"] == "v2"


def test_datasets_endpoint_dataset_version_lookup(monkeypatch):
    serving_app.model_manager = DummyManager()
    monkeypatch.setattr(
        serving_app,
        "get_dataset",
        lambda dataset_name, version: DummyDatasetRecord(dataset_name, version),
    )

    client = TestClient(serving_app.app)
    response = client.get("/datasets?dataset_name=iris-training&version=v1")
    assert response.status_code == 200
    body = response.json()
    assert len(body["datasets"]) == 1
    assert body["datasets"][0]["dataset_name"] == "iris-training"
    assert body["datasets"][0]["version"] == "v1"


def test_dataset_versions_not_found(monkeypatch):
    serving_app.model_manager = DummyManager()
    monkeypatch.setattr(serving_app, "list_dataset_versions", lambda dataset_name: [])

    client = TestClient(serving_app.app)
    response = client.get("/datasets/not-real")
    assert response.status_code == 404
