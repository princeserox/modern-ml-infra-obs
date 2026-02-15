#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, make_classification

from ml_pipeline.data_contract.registry import upsert_dataset


ROOT = Path(__file__).resolve().parents[2]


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


def _register_dataset(df: pd.DataFrame, dataset_name: str, version: str, target_column: str):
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
        metadata={"bootstrap": "local"},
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

    _register_dataset(iris, dataset_name="iris-training", version="v1", target_column="target")
    _register_dataset(churn, dataset_name="churn-training", version="v1", target_column="target")

    print("Bootstrap completed: iris-training:v1 and churn-training:v1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
