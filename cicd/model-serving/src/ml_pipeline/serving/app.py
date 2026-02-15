from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from threading import Lock
from types import ModuleType
from typing import Any
import importlib
import logging
import os
import sys
import time
import uuid

import mlflow
import pandas as pd
import yaml
from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import StreamingResponse
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ValidationError, create_model
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from ml_pipeline.common.config import get_settings
from ml_pipeline.data_contract.registry import (
    get_dataset,
    list_dataset_versions,
    list_latest_datasets,
)
from ml_pipeline.observability.metrics import (
    FEEDBACK_LAG_SECONDS,
    FEEDBACK_TOTAL,
    FEATURE_DRIFT_ZSCORE,
    HTTP_REQUEST_DURATION_SECONDS,
    HTTP_REQUESTS_TOTAL,
    INPUT_FEATURE_VALUE,
    INPUT_MISSING_TOTAL,
    MODEL_LOADED_URI,
    MODEL_LOAD_TOTAL,
    PREDICTION_OUTPUT_TOTAL,
    PREDICT_DURATION_SECONDS,
    PREDICT_REQUESTS_TOTAL,
    VALIDATION_ERRORS_TOTAL,
)


LOGGER = logging.getLogger(__name__)
app = FastAPI(title="ML Pipeline Serving")

ROOT = Path(__file__).resolve().parents[3]
MODELS_ROOT = ROOT / "models"


for model_src in MODELS_ROOT.glob("*/src"):
    path = str(model_src)
    if path not in sys.path:
        sys.path.insert(0, path)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML object in {path}")
    return data


def _discover_package_name(model_src_dir: Path) -> str:
    for child in sorted(model_src_dir.iterdir()):
        if child.is_dir() and (child / "__init__.py").is_file():
            return child.name
    raise ValueError(f"No Python package found under {model_src_dir}")


def _default_sample_payload(fields: list[str]) -> dict[str, float]:
    return {field: 0.0 for field in fields}


@dataclass
class ModelContract:
    model_id: str
    owner: str
    model_name: str
    default_stage: str
    request_fields: list[str]
    request_to_training_columns: dict[str, str]
    request_model: type[BaseModel]
    sample_payload: dict[str, float]
    drift_baseline: dict[str, tuple[float, float]]


MODEL_REGISTRY_LOCK = Lock()
MODEL_REGISTRY: dict[str, ModelContract] = {}
MODEL_REGISTRY_REFRESH_LOCK = Lock()
MODEL_REGISTRY_REFRESH_SECONDS = max(
    1,
    int(os.getenv("MODEL_REGISTRY_REFRESH_SECONDS", "5")),
)
_MODEL_REGISTRY_LAST_REFRESH_TS = 0.0
_MODEL_REGISTRY_LAST_SIGNATURE = ""


def _build_contract(model_dir: Path) -> ModelContract:
    model_id = model_dir.name
    metadata = _load_yaml(model_dir / "metadata.yaml")
    config = _load_yaml(model_dir / "config.yaml")

    request_fields = list(config.get("features", {}).get("request_fields", []))
    if not request_fields:
        raise ValueError(f"Model `{model_id}` has no request fields in config.yaml")

    model_name = str(config.get("model_name", f"{model_id}-model"))
    default_stage = str(config.get("default_stage", "Production"))
    owner = str(metadata.get("owner", "unknown"))

    model_src_dir = model_dir / "src"
    model_src_path = str(model_src_dir)
    if model_src_path not in sys.path:
        sys.path.insert(0, model_src_path)
    package_name = _discover_package_name(model_src_dir)
    importlib.invalidate_caches()
    workflow_module_name = f"{package_name}.workflow"
    if workflow_module_name in sys.modules:
        workflow = importlib.reload(sys.modules[workflow_module_name])
    else:
        workflow = importlib.import_module(workflow_module_name)
    workflow: ModuleType = workflow

    mapping = getattr(workflow, "REQUEST_TO_TRAINING_COLUMNS", None)
    if not isinstance(mapping, dict):
        raise ValueError(
            f"Model `{model_id}` workflow must define REQUEST_TO_TRAINING_COLUMNS dict"
        )

    missing = [field for field in request_fields if field not in mapping]
    if missing:
        raise ValueError(
            f"Model `{model_id}` request fields missing in mapping: {', '.join(missing)}"
        )

    request_model = create_model(
        f"{model_id.title().replace('_', '').replace('-', '')}Request",
        **{field: (float, ...) for field in request_fields},
    )

    sample_payload = _default_sample_payload(request_fields)
    metadata_sample = metadata.get("sample_payload")
    if isinstance(metadata_sample, dict):
        for field in request_fields:
            if field in metadata_sample:
                try:
                    sample_payload[field] = float(metadata_sample[field])
                except (TypeError, ValueError):
                    continue

    drift_baseline: dict[str, tuple[float, float]] = {}
    load_dataset = getattr(workflow, "load_dataset", None)
    if callable(load_dataset):
        try:
            X_train, _, _, _ = load_dataset()
            for field in request_fields:
                column = mapping[field]
                if column not in X_train:
                    continue
                series = pd.to_numeric(X_train[column], errors="coerce").dropna()
                if series.empty:
                    continue
                mean = float(series.mean())
                std = float(series.std(ddof=0))
                drift_baseline[field] = (mean, std if std > 1e-9 else 1.0)
        except Exception:  # noqa: BLE001
            LOGGER.warning("Failed building drift baseline for model `%s`", model_id)

    return ModelContract(
        model_id=model_id,
        owner=owner,
        model_name=model_name,
        default_stage=default_stage,
        request_fields=request_fields,
        request_to_training_columns={k: str(v) for k, v in mapping.items()},
        request_model=request_model,
        sample_payload=sample_payload,
        drift_baseline=drift_baseline,
    )


def refresh_model_registry() -> dict[str, ModelContract]:
    registry: dict[str, ModelContract] = {}
    if MODELS_ROOT.exists():
        for model_dir in sorted(MODELS_ROOT.iterdir()):
            if not model_dir.is_dir():
                continue
            if not (model_dir / "metadata.yaml").is_file() or not (model_dir / "config.yaml").is_file():
                continue
            try:
                contract = _build_contract(model_dir)
                registry[contract.model_id] = contract
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("Skipping invalid model contract in %s: %s", model_dir, exc)

    with MODEL_REGISTRY_LOCK:
        MODEL_REGISTRY.clear()
        MODEL_REGISTRY.update(registry)
    return registry


def _registry_signature() -> str:
    if not MODELS_ROOT.exists():
        return "models_root_missing"
    parts: list[str] = []
    for model_dir in sorted(MODELS_ROOT.iterdir()):
        if not model_dir.is_dir():
            continue
        metadata_path = model_dir / "metadata.yaml"
        config_path = model_dir / "config.yaml"
        if not metadata_path.is_file() or not config_path.is_file():
            continue
        parts.append(
            ":".join(
                [
                    model_dir.name,
                    str(metadata_path.stat().st_mtime_ns),
                    str(config_path.stat().st_mtime_ns),
                ]
            )
        )
    return "|".join(parts)


def _maybe_refresh_model_registry(force: bool = False) -> None:
    global _MODEL_REGISTRY_LAST_REFRESH_TS
    global _MODEL_REGISTRY_LAST_SIGNATURE

    now = time.time()
    if not force and (now - _MODEL_REGISTRY_LAST_REFRESH_TS) < MODEL_REGISTRY_REFRESH_SECONDS:
        return

    with MODEL_REGISTRY_REFRESH_LOCK:
        now = time.time()
        if not force and (now - _MODEL_REGISTRY_LAST_REFRESH_TS) < MODEL_REGISTRY_REFRESH_SECONDS:
            return
        signature = _registry_signature()
        if force or signature != _MODEL_REGISTRY_LAST_SIGNATURE:
            refresh_model_registry()
            drift_tracker.refresh_baseline()
            _MODEL_REGISTRY_LAST_SIGNATURE = signature
        _MODEL_REGISTRY_LAST_REFRESH_TS = now


def _current_registry() -> dict[str, ModelContract]:
    with MODEL_REGISTRY_LOCK:
        return dict(MODEL_REGISTRY)


def _get_model_config(model_id: str) -> ModelContract:
    _maybe_refresh_model_registry()
    cfg = _current_registry().get(model_id)
    if cfg is None:
        refresh_model_registry()
        cfg = _current_registry().get(model_id)
    if cfg is None:
        raise HTTPException(status_code=404, detail=f"Unknown model_id: {model_id}")
    return cfg


@dataclass
class CacheEntry:
    model: Any
    resolved_version: str | None
    loaded_at: float
    last_checked_at: float


class ModelManager:
    def __init__(self):
        settings = get_settings()
        self._lock = Lock()
        self._models: dict[str, CacheEntry] = {}
        self._client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        self._stage_refresh_seconds = int(os.getenv("MODEL_CACHE_STAGE_REFRESH_SECONDS", "30"))

    @staticmethod
    def _parse_model_uri(model_uri: str) -> tuple[str, str]:
        if not model_uri.startswith("models:/"):
            raise ValueError(f"Unsupported model URI format: {model_uri}")
        tail = model_uri[len("models:/"):]
        model_name, ref = tail.rsplit("/", 1)
        return model_name, ref

    @staticmethod
    def _is_version_ref(ref: str) -> bool:
        return ref.isdigit()

    def _resolve_stage_version(self, model_name: str, stage: str) -> str | None:
        try:
            latest = self._client.get_latest_versions(model_name, stages=[stage])
            if not latest:
                return None
            return str(latest[0].version)
        except Exception:  # noqa: BLE001
            return None

    def get_model(self, model_uri: str):
        model_name, ref = self._parse_model_uri(model_uri)
        now = time.time()

        with self._lock:
            entry = self._models.get(model_uri)
            stage_ref = not self._is_version_ref(ref)
            resolved_version = entry.resolved_version if entry else None

            should_check_stage = stage_ref and (
                entry is None or now - entry.last_checked_at >= self._stage_refresh_seconds
            )
            if should_check_stage:
                resolved_version = self._resolve_stage_version(model_name=model_name, stage=ref)

            needs_reload = entry is None
            if entry and stage_ref and resolved_version and entry.resolved_version != resolved_version:
                needs_reload = True

            if needs_reload:
                try:
                    loaded = mlflow.pyfunc.load_model(model_uri)
                    MODEL_LOAD_TOTAL.labels(model_uri=model_uri, outcome="success").inc()
                    MODEL_LOADED_URI.labels(model_uri=model_uri).set(1)
                except Exception:
                    MODEL_LOAD_TOTAL.labels(model_uri=model_uri, outcome="error").inc()
                    raise

                self._models[model_uri] = CacheEntry(
                    model=loaded,
                    resolved_version=resolved_version,
                    loaded_at=now,
                    last_checked_at=now,
                )
            elif entry:
                entry.last_checked_at = now
                self._models[model_uri] = entry

            return self._models[model_uri].model

    def loaded_uris(self) -> list[str]:
        with self._lock:
            return list(self._models.keys())

    def clear(self, model_uri: str | None = None):
        with self._lock:
            if model_uri is None:
                for uri in self._models:
                    MODEL_LOADED_URI.labels(model_uri=uri).set(0)
                self._models.clear()
                return
            if model_uri in self._models:
                MODEL_LOADED_URI.labels(model_uri=model_uri).set(0)
                del self._models[model_uri]


class DriftTracker:
    def __init__(self):
        self._lock = Lock()
        self._rolling_mean: dict[str, dict[str, float]] = {}
        self._rolling_n: dict[str, dict[str, int]] = {}
        self._baseline: dict[str, dict[str, tuple[float, float]]] = {}

    def refresh_baseline(self):
        registry = _current_registry()
        with self._lock:
            self._baseline = {
                model_id: dict(contract.drift_baseline)
                for model_id, contract in registry.items()
            }

    def record_payload(self, model_id: str, contract: ModelContract, payload: dict[str, Any]):
        with self._lock:
            model_mean = self._rolling_mean.setdefault(model_id, {})
            model_n = self._rolling_n.setdefault(model_id, {})
            model_baseline = self._baseline.get(model_id, {})

            for field in contract.request_fields:
                if field not in payload:
                    INPUT_MISSING_TOTAL.labels(model_id=model_id, feature=field).inc()
                    continue

                value = float(payload[field])
                INPUT_FEATURE_VALUE.labels(model_id=model_id, feature=field).observe(value)

                n = model_n.get(field, 0) + 1
                prev = model_mean.get(field, value)
                mean = prev + ((value - prev) / n)
                model_n[field] = n
                model_mean[field] = mean

                baseline = model_baseline.get(field)
                if baseline is None:
                    continue
                baseline_mean, baseline_std = baseline
                z_score = abs((mean - baseline_mean) / (baseline_std if baseline_std > 1e-9 else 1.0))
                FEATURE_DRIFT_ZSCORE.labels(model_id=model_id, feature=field).set(z_score)


@dataclass
class PredictionEvent:
    model_id: str
    model_uri: str
    prediction: int
    created_at: float


class PredictionStore:
    def __init__(self):
        self._lock = Lock()
        self._events: dict[str, PredictionEvent] = {}

    def add(self, model_id: str, model_uri: str, prediction: int) -> str:
        prediction_id = uuid.uuid4().hex
        with self._lock:
            self._events[prediction_id] = PredictionEvent(
                model_id=model_id,
                model_uri=model_uri,
                prediction=prediction,
                created_at=time.time(),
            )
        return prediction_id

    def pop(self, prediction_id: str) -> PredictionEvent | None:
        with self._lock:
            return self._events.pop(prediction_id, None)


class PredictResponse(BaseModel):
    model_id: str
    model_uri: str
    prediction: int
    prediction_id: str


class FeedbackRequest(BaseModel):
    prediction_id: str
    actual_label: int


class FeedbackResponse(BaseModel):
    model_id: str
    prediction_id: str
    lag_seconds: float
    is_correct: bool


class DatasetRecordResponse(BaseModel):
    dataset_name: str
    version: str
    uri: str
    file_format: str
    target_column: str
    created_at_utc: str
    metadata: dict[str, Any]


model_manager = ModelManager()
drift_tracker = DriftTracker()
prediction_store = PredictionStore()


@app.on_event("startup")
def _startup_refresh_contracts():
    _maybe_refresh_model_registry(force=True)


@app.middleware("http")
async def request_metrics_middleware(request: Request, call_next):
    _maybe_refresh_model_registry()
    path = request.url.path
    method = request.method
    start = time.perf_counter()
    status_code = "500"

    try:
        response = await call_next(request)
        status_code = str(response.status_code)
        return response
    finally:
        duration = time.perf_counter() - start
        HTTP_REQUEST_DURATION_SECONDS.labels(method=method, path=path).observe(duration)
        HTTP_REQUESTS_TOTAL.labels(method=method, path=path, status_code=status_code).inc()


def _resolve_model_uri(
    model_id: str,
    stage: str | None = None,
    version: str | None = None,
    cfg: ModelContract | None = None,
) -> str:
    # If contract is missing, use model_id as MLflow registered model name.
    model_name = cfg.model_name if cfg is not None else model_id
    default_stage = cfg.default_stage if cfg is not None else get_settings().mlflow_model_stage

    if version:
        return f"models:/{model_name}/{version}"

    resolved_stage = stage or default_stage
    return f"models:/{model_name}/{resolved_stage}"


def _to_model_frame(model_id: str, payload: dict[str, Any], cfg: ModelContract) -> pd.DataFrame:
    try:
        request_obj = cfg.request_model.model_validate(payload)
    except ValidationError as exc:
        VALIDATION_ERRORS_TOTAL.labels(model_id=model_id).inc()
        raise HTTPException(status_code=422, detail=exc.errors()) from exc

    raw_row = request_obj.model_dump()
    return pd.DataFrame(
        [{cfg.request_to_training_columns[k]: float(v) for k, v in raw_row.items()}]
    )


def _to_generic_model_frame(model_id: str, payload: dict[str, Any]) -> pd.DataFrame:
    if not payload:
        VALIDATION_ERRORS_TOTAL.labels(model_id=model_id).inc()
        raise HTTPException(status_code=422, detail="payload must contain at least one feature")

    row: dict[str, float] = {}
    for key, value in payload.items():
        try:
            row[str(key)] = float(value)
        except (TypeError, ValueError) as exc:
            VALIDATION_ERRORS_TOTAL.labels(model_id=model_id).inc()
            raise HTTPException(
                status_code=422,
                detail=f"feature `{key}` must be numeric for generic model invocation",
            ) from exc
    return pd.DataFrame([row])


def _to_contract_bulk_frame(model_id: str, payload_df: pd.DataFrame, cfg: ModelContract) -> pd.DataFrame:
    request_fields = list(cfg.request_fields)
    training_columns = [cfg.request_to_training_columns[field] for field in request_fields]

    if all(field in payload_df.columns for field in request_fields):
        req_df = payload_df[request_fields].copy()
        for field in request_fields:
            req_df[field] = pd.to_numeric(req_df[field], errors="coerce")
        if req_df[request_fields].isnull().any().any():
            VALIDATION_ERRORS_TOTAL.labels(model_id=model_id).inc()
            raise HTTPException(
                status_code=422,
                detail="bulk payload contains non-numeric values in request_fields",
            )
        return req_df.rename(columns=cfg.request_to_training_columns)

    if all(column in payload_df.columns for column in training_columns):
        train_df = payload_df[training_columns].copy()
        for column in training_columns:
            train_df[column] = pd.to_numeric(train_df[column], errors="coerce")
        if train_df[training_columns].isnull().any().any():
            VALIDATION_ERRORS_TOTAL.labels(model_id=model_id).inc()
            raise HTTPException(
                status_code=422,
                detail="bulk payload contains non-numeric values in training columns",
            )
        return train_df

    missing_request = [field for field in request_fields if field not in payload_df.columns]
    missing_training = [column for column in training_columns if column not in payload_df.columns]
    VALIDATION_ERRORS_TOTAL.labels(model_id=model_id).inc()
    raise HTTPException(
        status_code=422,
        detail=(
            "bulk payload must include either request_fields or training columns. "
            f"missing_request_fields={missing_request}, missing_training_columns={missing_training}"
        ),
    )


def _to_generic_bulk_frame(model_id: str, payload_df: pd.DataFrame) -> pd.DataFrame:
    if payload_df.empty:
        VALIDATION_ERRORS_TOTAL.labels(model_id=model_id).inc()
        raise HTTPException(status_code=422, detail="bulk payload file is empty")

    numeric_df = payload_df.copy()
    for column in numeric_df.columns:
        numeric_df[column] = pd.to_numeric(numeric_df[column], errors="coerce")

    if numeric_df.isnull().any().any():
        VALIDATION_ERRORS_TOTAL.labels(model_id=model_id).inc()
        raise HTTPException(
            status_code=422,
            detail="bulk payload contains non-numeric values for generic model invocation",
        )
    return numeric_df


@app.get("/health")
def health():
    return {
        "status": "ok",
        "available_models": list(_current_registry().keys()),
        "loaded_models": model_manager.loaded_uris(),
    }


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/datasets")
def datasets(
    dataset_name: str | None = Query(default=None),
    version: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
):
    try:
        if dataset_name and version:
            rec = get_dataset(dataset_name=dataset_name, version=version)
            records = [rec] if rec is not None else []
        elif dataset_name:
            records = list_dataset_versions(dataset_name=dataset_name)
        else:
            records = list_latest_datasets()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"dataset registry unavailable: {exc}") from exc

    records = records[:limit]
    return {
        "query": {
            "dataset_name": dataset_name,
            "version": version,
            "limit": limit,
        },
        "datasets": [
            DatasetRecordResponse(
                dataset_name=rec.dataset_name,
                version=rec.version,
                uri=rec.uri,
                file_format=rec.file_format,
                target_column=rec.target_column,
                created_at_utc=rec.created_at.astimezone().isoformat(),
                metadata=rec.metadata,
            ).model_dump()
            for rec in records
        ],
    }


@app.get("/datasets/{dataset_name}")
def dataset_versions(dataset_name: str):
    try:
        records = list_dataset_versions(dataset_name=dataset_name)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"dataset registry unavailable: {exc}") from exc
    if not records:
        raise HTTPException(status_code=404, detail=f"Unknown dataset_name: {dataset_name}")

    return {
        "dataset_name": dataset_name,
        "versions": [
            DatasetRecordResponse(
                dataset_name=rec.dataset_name,
                version=rec.version,
                uri=rec.uri,
                file_format=rec.file_format,
                target_column=rec.target_column,
                created_at_utc=rec.created_at.astimezone().isoformat(),
                metadata=rec.metadata,
            ).model_dump()
            for rec in records
        ],
    }


@app.post("/models/reload")
def reload_models(model_id: str | None = None):
    if model_id is None:
        _maybe_refresh_model_registry(force=True)
        model_manager.clear()
        return {"status": "reloaded_all", "available_models": list(_current_registry().keys())}

    cfg = _get_model_config(model_id)
    model_manager.clear(f"models:/{cfg.model_name}/{cfg.default_stage}")
    return {"status": "reloaded_model", "model_id": model_id}


@app.get("/models")
def list_models():
    registry = _current_registry()
    return {
        "available_models": list(registry.keys()),
        "loaded_model_uris": model_manager.loaded_uris(),
        "owners": {model_id: cfg.owner for model_id, cfg in registry.items()},
    }


@app.get("/models/{model_id}/parameters")
def model_parameters(model_id: str):
    cfg = _get_model_config(model_id)
    return {
        "model_id": model_id,
        "model_name": cfg.model_name,
        "default_stage": cfg.default_stage,
        "query_parameters": [
            {"name": "stage", "type": "string", "required": False},
            {"name": "version", "type": "string", "required": False},
        ],
        "request_fields": [
            {
                "name": field,
                "type": "float",
                "required": True,
                "description": f"{field} feature input",
            }
            for field in cfg.request_fields
        ],
        "sample_payload": cfg.sample_payload,
    }


@app.post("/predict/{model_id}", response_model=PredictResponse)
def predict_model(
    model_id: str,
    payload: dict[str, Any],
    stage: str | None = Query(default=None),
    version: str | None = Query(default=None),
):
    cfg = _current_registry().get(model_id)
    if cfg is None:
        refresh_model_registry()
        cfg = _current_registry().get(model_id)

    model_uri = _resolve_model_uri(model_id=model_id, stage=stage, version=version, cfg=cfg)
    start = time.perf_counter()

    try:
        if cfg is not None:
            drift_tracker.record_payload(model_id=model_id, contract=cfg, payload=payload)
        model = model_manager.get_model(model_uri)
        if cfg is not None:
            data = _to_model_frame(model_id=model_id, payload=payload, cfg=cfg)
        else:
            data = _to_generic_model_frame(model_id=model_id, payload=payload)
        pred = int(model.predict(data)[0])
        prediction_id = prediction_store.add(model_id=model_id, model_uri=model_uri, prediction=pred)

        PREDICTION_OUTPUT_TOTAL.labels(model_id=model_id, prediction=str(pred)).inc()
        PREDICT_REQUESTS_TOTAL.labels(
            model_id=model_id, model_uri=model_uri, outcome="success"
        ).inc()
        return PredictResponse(
            model_id=model_id,
            model_uri=model_uri,
            prediction=pred,
            prediction_id=prediction_id,
        )
    except Exception:
        PREDICT_REQUESTS_TOTAL.labels(
            model_id=model_id, model_uri=model_uri, outcome="error"
        ).inc()
        raise
    finally:
        PREDICT_DURATION_SECONDS.labels(model_id=model_id, model_uri=model_uri).observe(
            time.perf_counter() - start
        )


@app.post("/predict-bulk/{model_id}")
async def predict_bulk_model(
    model_id: str,
    file: UploadFile = File(...),
    stage: str | None = Query(default=None),
    version: str | None = Query(default=None),
    output_format: str = Query(default="csv"),
):
    cfg = _current_registry().get(model_id)
    if cfg is None:
        refresh_model_registry()
        cfg = _current_registry().get(model_id)

    model_uri = _resolve_model_uri(model_id=model_id, stage=stage, version=version, cfg=cfg)
    start = time.perf_counter()

    try:
        payload = await file.read()
        if not payload:
            raise HTTPException(status_code=422, detail="uploaded file is empty")

        filename = (file.filename or "").lower()
        content_type = (file.content_type or "").lower()
        if filename.endswith(".csv") or "csv" in content_type:
            input_df = pd.read_csv(BytesIO(payload))
            source_format = "csv"
        elif filename.endswith(".parquet") or filename.endswith(".pq") or "parquet" in content_type:
            input_df = pd.read_parquet(BytesIO(payload))
            source_format = "parquet"
        else:
            raise HTTPException(
                status_code=415,
                detail="unsupported file type, use .csv or .parquet",
            )

        if input_df.empty:
            raise HTTPException(status_code=422, detail="uploaded file has no rows")

        if cfg is not None:
            prepared_df = _to_contract_bulk_frame(model_id=model_id, payload_df=input_df, cfg=cfg)
        else:
            prepared_df = _to_generic_bulk_frame(model_id=model_id, payload_df=input_df)

        model = model_manager.get_model(model_uri)
        predictions = model.predict(prepared_df)

        output_df = input_df.copy()
        output_df["prediction"] = predictions
        if hasattr(model, "predict_proba"):
            try:
                probabilities = model.predict_proba(prepared_df)
                if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
                    output_df["prediction_score"] = probabilities[:, 1]
            except Exception:  # noqa: BLE001
                pass

        counts = pd.Series(predictions).value_counts()
        for cls, count in counts.items():
            PREDICTION_OUTPUT_TOTAL.labels(model_id=model_id, prediction=str(int(cls))).inc(int(count))

        PREDICT_REQUESTS_TOTAL.labels(
            model_id=model_id, model_uri=model_uri, outcome="success"
        ).inc()

        fmt = output_format.lower().strip()
        if fmt not in {"csv", "parquet", "json"}:
            raise HTTPException(
                status_code=422,
                detail="output_format must be one of: csv, parquet, json",
            )
        if fmt == "json":
            return {
                "model_id": model_id,
                "model_uri": model_uri,
                "input_format": source_format,
                "rows": int(output_df.shape[0]),
                "predictions": output_df.to_dict(orient="records"),
            }

        if fmt == "parquet":
            buffer = BytesIO()
            output_df.to_parquet(buffer, index=False)
            buffer.seek(0)
            return StreamingResponse(
                buffer,
                media_type="application/octet-stream",
                headers={
                    "Content-Disposition": (
                        f'attachment; filename="{model_id}-bulk-predictions.parquet"'
                    )
                },
            )

        buffer = BytesIO()
        output_df.to_csv(buffer, index=False)
        buffer.seek(0)
        return StreamingResponse(
            buffer,
            media_type="text/csv",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="{model_id}-bulk-predictions.csv"'
                )
            },
        )
    except HTTPException:
        PREDICT_REQUESTS_TOTAL.labels(
            model_id=model_id, model_uri=model_uri, outcome="error"
        ).inc()
        raise
    except Exception as exc:  # noqa: BLE001
        PREDICT_REQUESTS_TOTAL.labels(
            model_id=model_id, model_uri=model_uri, outcome="error"
        ).inc()
        raise HTTPException(status_code=500, detail=f"bulk prediction failed: {exc}") from exc
    finally:
        PREDICT_DURATION_SECONDS.labels(model_id=model_id, model_uri=model_uri).observe(
            time.perf_counter() - start
        )


@app.post("/feedback/{model_id}", response_model=FeedbackResponse)
def submit_feedback(model_id: str, payload: FeedbackRequest):
    event = prediction_store.pop(payload.prediction_id)
    if event is None:
        FEEDBACK_TOTAL.labels(model_id=model_id, outcome="missing_prediction").inc()
        raise HTTPException(status_code=404, detail="prediction_id not found")
    if event.model_id != model_id:
        FEEDBACK_TOTAL.labels(model_id=model_id, outcome="model_mismatch").inc()
        raise HTTPException(status_code=400, detail="prediction_id belongs to a different model")

    lag = max(0.0, time.time() - event.created_at)
    is_correct = int(payload.actual_label) == int(event.prediction)

    FEEDBACK_LAG_SECONDS.labels(model_id=model_id).observe(lag)
    FEEDBACK_TOTAL.labels(
        model_id=model_id,
        outcome="correct" if is_correct else "incorrect",
    ).inc()

    return FeedbackResponse(
        model_id=model_id,
        prediction_id=payload.prediction_id,
        lag_seconds=lag,
        is_correct=is_correct,
    )
