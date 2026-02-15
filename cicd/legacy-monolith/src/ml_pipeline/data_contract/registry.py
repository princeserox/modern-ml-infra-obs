from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, UTC
import json
from typing import Any

import psycopg2
from psycopg2.extras import RealDictCursor

from ml_pipeline.common.config import get_settings


@dataclass
class DatasetRecord:
    dataset_name: str
    version: str
    uri: str
    file_format: str
    target_column: str
    created_at: datetime
    metadata: dict[str, Any]


DDL = """
CREATE TABLE IF NOT EXISTS training_dataset_registry (
    dataset_name TEXT NOT NULL,
    version TEXT NOT NULL,
    uri TEXT NOT NULL,
    file_format TEXT NOT NULL DEFAULT 'csv',
    target_column TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (dataset_name, version)
);
"""


def _db_dsn() -> str:
    settings = get_settings()
    if settings.data_registry_db_dsn:
        return settings.data_registry_db_dsn
    return (
        f"dbname={settings.app_db_name} "
        f"user={settings.app_db_user} "
        f"password={settings.app_db_password} "
        f"host={settings.app_db_host} "
        f"port={settings.app_db_port}"
    )


def ensure_registry_table() -> None:
    with psycopg2.connect(_db_dsn()) as conn, conn.cursor() as cur:
        cur.execute(DDL)
        conn.commit()


def upsert_dataset(
    dataset_name: str,
    version: str,
    uri: str,
    file_format: str,
    target_column: str,
    metadata: dict[str, Any] | None = None,
) -> DatasetRecord:
    ensure_registry_table()
    metadata_json = json.dumps(metadata or {}, sort_keys=True)

    with psycopg2.connect(_db_dsn()) as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(
            """
            INSERT INTO training_dataset_registry (
                dataset_name, version, uri, file_format, target_column, metadata_json
            ) VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (dataset_name, version)
            DO UPDATE SET
                uri = EXCLUDED.uri,
                file_format = EXCLUDED.file_format,
                target_column = EXCLUDED.target_column,
                metadata_json = EXCLUDED.metadata_json,
                created_at = NOW()
            RETURNING dataset_name, version, uri, file_format, target_column, metadata_json, created_at;
            """,
            (dataset_name, version, uri, file_format, target_column, metadata_json),
        )
        row = cur.fetchone()
        conn.commit()

    return DatasetRecord(
        dataset_name=str(row["dataset_name"]),
        version=str(row["version"]),
        uri=str(row["uri"]),
        file_format=str(row["file_format"]),
        target_column=str(row["target_column"]),
        created_at=row["created_at"],
        metadata=json.loads(row["metadata_json"] or "{}"),
    )


def get_dataset(dataset_name: str, version: str) -> DatasetRecord | None:
    ensure_registry_table()

    query = """
        SELECT dataset_name, version, uri, file_format, target_column, metadata_json, created_at
        FROM training_dataset_registry
        WHERE dataset_name = %s
    """
    params: list[Any] = [dataset_name]

    if version == "latest":
        query += " ORDER BY created_at DESC LIMIT 1"
    else:
        query += " AND version = %s LIMIT 1"
        params.append(version)

    with psycopg2.connect(_db_dsn()) as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(query, tuple(params))
        row = cur.fetchone()

    if row is None:
        return None

    return DatasetRecord(
        dataset_name=str(row["dataset_name"]),
        version=str(row["version"]),
        uri=str(row["uri"]),
        file_format=str(row["file_format"]),
        target_column=str(row["target_column"]),
        created_at=row["created_at"],
        metadata=json.loads(row["metadata_json"] or "{}"),
    )


def list_dataset_versions(dataset_name: str) -> list[DatasetRecord]:
    ensure_registry_table()
    with psycopg2.connect(_db_dsn()) as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(
            """
            SELECT dataset_name, version, uri, file_format, target_column, metadata_json, created_at
            FROM training_dataset_registry
            WHERE dataset_name = %s
            ORDER BY created_at DESC;
            """,
            (dataset_name,),
        )
        rows = cur.fetchall()

    return [
        DatasetRecord(
            dataset_name=str(row["dataset_name"]),
            version=str(row["version"]),
            uri=str(row["uri"]),
            file_format=str(row["file_format"]),
            target_column=str(row["target_column"]),
            created_at=row["created_at"],
            metadata=json.loads(row["metadata_json"] or "{}"),
        )
        for row in rows
    ]


def list_latest_datasets() -> list[DatasetRecord]:
    ensure_registry_table()
    with psycopg2.connect(_db_dsn()) as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(
            """
            SELECT DISTINCT ON (dataset_name)
                dataset_name, version, uri, file_format, target_column, metadata_json, created_at
            FROM training_dataset_registry
            ORDER BY dataset_name, created_at DESC;
            """
        )
        rows = cur.fetchall()

    return [
        DatasetRecord(
            dataset_name=str(row["dataset_name"]),
            version=str(row["version"]),
            uri=str(row["uri"]),
            file_format=str(row["file_format"]),
            target_column=str(row["target_column"]),
            created_at=row["created_at"],
            metadata=json.loads(row["metadata_json"] or "{}"),
        )
        for row in rows
    ]


def promotion_lineage_metadata(record: DatasetRecord) -> dict[str, str]:
    return {
        "dataset_name": record.dataset_name,
        "dataset_version": record.version,
        "dataset_uri": record.uri,
        "dataset_format": record.file_format,
        "dataset_target_column": record.target_column,
        "dataset_registered_at_utc": record.created_at.astimezone(UTC).isoformat(),
    }
