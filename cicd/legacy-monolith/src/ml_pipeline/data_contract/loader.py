from __future__ import annotations

from io import BytesIO
from pathlib import Path
import os
from urllib.parse import urlparse

import boto3
import pandas as pd
import psycopg2
import yaml
from sklearn.model_selection import train_test_split

from ml_pipeline.common.config import get_settings
from ml_pipeline.data_contract.registry import DatasetRecord, get_dataset, promotion_lineage_metadata


ROOT = Path(__file__).resolve().parents[3]
MODELS_ROOT = ROOT / "models"


def _as_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "y"}


def _load_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML object in {path}")
    return data


def _load_from_s3(record: DatasetRecord) -> pd.DataFrame:
    settings = get_settings()
    parsed = urlparse(record.uri)
    bucket = parsed.netloc
    key = parsed.path.lstrip("/")

    client = boto3.client(
        "s3",
        endpoint_url=settings.mlflow_s3_endpoint_url,
        aws_access_key_id=settings.aws_access_key_id,
        aws_secret_access_key=settings.aws_secret_access_key,
    )
    obj = client.get_object(Bucket=bucket, Key=key)
    body = obj["Body"].read()

    if record.file_format.lower() == "csv":
        return pd.read_csv(BytesIO(body))
    raise ValueError(f"Unsupported dataset file_format `{record.file_format}` for URI {record.uri}")


def _load_from_postgres(record: DatasetRecord) -> pd.DataFrame:
    query = str(record.metadata.get("query") or "").strip()
    table = str(record.metadata.get("table") or "").strip()
    if not query and table:
        query = f"SELECT * FROM {table}"
    if not query:
        raise ValueError(
            "For postgres dataset URIs, metadata must include `query` or `table`"
        )

    with psycopg2.connect(record.uri) as conn:
        return pd.read_sql_query(query, conn)


def load_dataframe(record: DatasetRecord) -> pd.DataFrame:
    uri = record.uri.lower()
    if uri.startswith("s3://"):
        return _load_from_s3(record)
    if uri.startswith("postgres://") or uri.startswith("postgresql://"):
        return _load_from_postgres(record)
    raise ValueError(f"Unsupported dataset URI scheme in `{record.uri}`")


def resolve_dataset_for_model(model_id: str) -> DatasetRecord | None:
    config_path = MODELS_ROOT / model_id / "config.yaml"
    if not config_path.is_file():
        return None

    cfg = _load_yaml(config_path)
    td = cfg.get("training_data") or {}
    if not isinstance(td, dict):
        return None

    dataset_name = str(td.get("dataset_name") or "").strip()
    if not dataset_name:
        return None

    env_key = f"{model_id.upper().replace('-', '_')}_DATASET_VERSION"
    version = (
        os.getenv(env_key)
        or os.getenv("DATASET_VERSION")
        or str(td.get("version") or get_settings().data_registry_default_version)
    )

    allow_fallback = _as_bool(os.getenv("ALLOW_DATASET_CONTRACT_FALLBACK"), default=True)
    try:
        record = get_dataset(dataset_name=dataset_name, version=version)
    except Exception as exc:  # noqa: BLE001
        if allow_fallback:
            return None
        raise RuntimeError(
            f"Dataset registry query failed for model `{model_id}`: {exc}"
        ) from exc
    if record is not None:
        return record

    if allow_fallback:
        return None
    raise RuntimeError(
        f"Dataset contract unresolved for model `{model_id}`: dataset_name={dataset_name}, version={version}"
    )


def load_training_split_for_model(
    model_id: str,
    random_state: int = 42,
) -> tuple[tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series], dict[str, str]] | None:
    record = resolve_dataset_for_model(model_id=model_id)
    if record is None:
        return None

    cfg = _load_yaml(MODELS_ROOT / model_id / "config.yaml")
    td = cfg.get("training_data") or {}
    test_size = float(td.get("test_size", 0.2))

    df = load_dataframe(record)
    target_column = record.target_column
    if target_column not in df.columns:
        raise ValueError(
            f"Target column `{target_column}` not found in dataset `{record.dataset_name}` version `{record.version}`"
        )

    y = df[target_column]
    X = df.drop(columns=[target_column])

    split = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return split, promotion_lineage_metadata(record)
