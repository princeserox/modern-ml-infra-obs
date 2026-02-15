#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, make_classification

from ml_pipeline.data_contract.registry import upsert_dataset


ROOT = Path(__file__).resolve().parents[2]
CAPSTONE_FEATURE_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
CAPSTONE_REQUIRED_COLUMNS = [*CAPSTONE_FEATURE_COLUMNS, "Class"]


def _build_iris_df() -> pd.DataFrame:
    data = load_iris(as_frame=True)
    frame = data.data.copy()
    frame.columns = [
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)",
    ]
    frame["target"] = data.target
    return frame


def _build_churn_df() -> pd.DataFrame:
    X, y = make_classification(
        n_samples=1200,
        n_features=5,
        n_informative=4,
        n_redundant=0,
        n_clusters_per_class=1,
        random_state=42,
    )
    columns = [
        "age",
        "monthly_charges",
        "tenure_months",
        "support_tickets",
        "contract_months",
    ]
    frame = pd.DataFrame(X, columns=columns)
    frame["age"] = (frame["age"] * 8 + 42).clip(18, 90)
    frame["monthly_charges"] = (frame["monthly_charges"] * 30 + 85).clip(10, 500)
    frame["tenure_months"] = (frame["tenure_months"] * 12 + 24).clip(0, 120)
    frame["support_tickets"] = np.round((frame["support_tickets"] * 2 + 3).clip(0, 20), 0)
    frame["contract_months"] = np.round((frame["contract_months"] * 6 + 12).clip(1, 48), 0)
    frame["target"] = y
    return frame


def _build_capstone_df() -> tuple[pd.DataFrame, dict[str, str]]:
    candidates: list[Path] = []
    env_path = os.getenv("CAPSTONE_CREDITCARD_CSV", "").strip()
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend(
        [
            Path("/external/capstone/data/raw/creditcard.csv"),
            Path("/external/capstone/data/raw/creditcardfraud/creditcard.csv"),
            Path("/external/capstone/data/raw/creditcard/creditcard.csv"),
        ]
    )

    for candidate in candidates:
        if not candidate.is_file():
            continue
        frame = pd.read_csv(candidate)
        missing = [col for col in CAPSTONE_REQUIRED_COLUMNS if col not in frame.columns]
        if missing:
            continue
        curated = frame[CAPSTONE_REQUIRED_COLUMNS].copy()
        curated = curated.rename(columns={"Class": "target"})
        source = {"source_path": str(candidate), "source_type": "real"}
        print({"capstone_source": str(candidate), "source_type": "real"})
        return curated, source

    X, y = make_classification(
        n_samples=30000,
        n_features=len(CAPSTONE_FEATURE_COLUMNS),
        n_informative=20,
        n_redundant=6,
        n_clusters_per_class=1,
        weights=[0.995, 0.005],
        class_sep=3.5,
        flip_y=0.001,
        random_state=42,
    )
    frame = pd.DataFrame(X, columns=CAPSTONE_FEATURE_COLUMNS)
    frame["Time"] = (frame["Time"] * 12000 + 86000).clip(0, 172800)
    frame["Amount"] = (np.abs(frame["Amount"]) * 70 + 15).clip(0, 5000)
    frame["target"] = y
    print({"capstone_source": "synthetic_fallback", "source_type": "synthetic"})
    return frame, {"source_path": "synthetic_fallback", "source_type": "synthetic"}


def _upload_csv_to_minio(local_file: Path, bucket: str, key: str):
    import boto3

    from ml_pipeline.common.config import get_settings

    settings = get_settings()
    client = boto3.client(
        "s3",
        endpoint_url=settings.mlflow_s3_endpoint_url,
        aws_access_key_id=settings.aws_access_key_id,
        aws_secret_access_key=settings.aws_secret_access_key,
    )
    try:
        client.create_bucket(Bucket=bucket)
    except client.exceptions.BucketAlreadyOwnedByYou:
        pass
    except client.exceptions.BucketAlreadyExists:
        pass
    client.upload_file(str(local_file), bucket, key)


def _register_dataset(
    df: pd.DataFrame,
    dataset_name: str,
    version: str,
    target_column: str,
    metadata: dict[str, str] | None = None,
):
    with tempfile.TemporaryDirectory() as tmpdir:
        file_path = Path(tmpdir) / f"{dataset_name}-{version}.csv"
        df.to_csv(file_path, index=False)

        bucket = "training-data"
        key = f"{dataset_name}/{version}/dataset.csv"
        _upload_csv_to_minio(local_file=file_path, bucket=bucket, key=key)

    uri = f"s3://{bucket}/{key}"
    rec = upsert_dataset(
        dataset_name=dataset_name,
        version=version,
        uri=uri,
        file_format="csv",
        target_column=target_column,
        metadata={"bootstrap": "local", **(metadata or {})},
    )
    print(
        {
            "dataset_name": rec.dataset_name,
            "version": rec.version,
            "uri": rec.uri,
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
        }
    )


def main() -> int:
    iris = _build_iris_df()
    churn = _build_churn_df()
    capstone, capstone_source = _build_capstone_df()

    _register_dataset(iris, dataset_name="iris-training", version="v1", target_column="target")
    _register_dataset(churn, dataset_name="churn-training", version="v1", target_column="target")
    _register_dataset(
        capstone,
        dataset_name="capstone-training",
        version="v1",
        target_column="target",
        metadata=capstone_source,
    )

    print("Bootstrap completed: iris-training:v1, churn-training:v1, capstone-training:v1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
