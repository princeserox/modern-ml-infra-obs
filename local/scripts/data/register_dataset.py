#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import urlparse

import boto3

from ml_pipeline.common.config import get_settings
from ml_pipeline.data_contract.registry import upsert_dataset


def _upload_to_s3(local_file: Path, uri: str) -> None:
    settings = get_settings()
    parsed = urlparse(uri)
    if parsed.scheme != "s3":
        return
    bucket = parsed.netloc
    key = parsed.path.lstrip("/")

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


def main() -> int:
    parser = argparse.ArgumentParser(description="Register a versioned training dataset")
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument(
        "--uri",
        default=None,
        help="Canonical dataset URI, e.g. s3://training-data/iris/v1.csv",
    )
    parser.add_argument("--bucket", default="training-data", help="Bucket used when --uri is omitted")
    parser.add_argument(
        "--object-key",
        default=None,
        help="Object key used when --uri is omitted (default: <dataset-name>/<version>/dataset.<ext>)",
    )
    parser.add_argument("--target-column", required=True)
    parser.add_argument("--file-format", default="csv")
    parser.add_argument("--local-file", default=None, help="Optional local file to upload to URI before registration")
    parser.add_argument("--metadata-json", default="{}")
    args = parser.parse_args()

    metadata = json.loads(args.metadata_json)

    uri = args.uri
    if not uri:
        ext = args.file_format.lstrip(".")
        object_key = args.object_key or f"{args.dataset_name}/{args.version}/dataset.{ext}"
        uri = f"s3://{args.bucket}/{object_key}"

    if args.local_file:
        local_file = Path(args.local_file)
        if not local_file.is_file():
            raise SystemExit(f"local file not found: {local_file}")
        _upload_to_s3(local_file=local_file, uri=uri)

    rec = upsert_dataset(
        dataset_name=args.dataset_name,
        version=args.version,
        uri=uri,
        file_format=args.file_format,
        target_column=args.target_column,
        metadata=metadata,
    )
    print(
        {
            "dataset_name": rec.dataset_name,
            "version": rec.version,
            "uri": rec.uri,
            "file_format": rec.file_format,
            "target_column": rec.target_column,
            "created_at": rec.created_at.isoformat(),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
