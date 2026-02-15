#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
from typing import Any

import yaml

REQUIRED_TRAINING_KEYS = ("dataset_name", "version", "target_column", "file_format")
LEGACY_MODEL_ENV_ALIASES: dict[str, list[str]] = {
    "credit-card-fraud": ["CREDIT_FRAUD_DATASET_URI"],
}


def _load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML object in {path}")
    return data


def _model_id_from_dir(model_dir: Path) -> str:
    parts = model_dir.parts
    if len(parts) >= 2 and parts[-2] == "models":
        return parts[-1]
    return model_dir.name


def _default_dataset_uri_env(model_id: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", model_id).strip("_").upper()
    return f"{normalized}_DATASET_URI"


def dataset_env_candidates(model_id: str, config: dict[str, Any]) -> list[str]:
    training_data = config.get("training_data") if isinstance(config, dict) else None
    candidates: list[str] = []
    if isinstance(training_data, dict):
        uri_env = training_data.get("uri_env")
        if isinstance(uri_env, str) and uri_env.strip():
            candidates.append(uri_env.strip())

    candidates.append(_default_dataset_uri_env(model_id))
    candidates.extend(LEGACY_MODEL_ENV_ALIASES.get(model_id, []))
    candidates.append("MODEL_DATASET_URI")

    seen: set[str] = set()
    ordered: list[str] = []
    for env_name in candidates:
        if env_name not in seen:
            ordered.append(env_name)
            seen.add(env_name)
    return ordered


def validate_model_dataset_env(model_dir: Path) -> list[str]:
    errors: list[str] = []
    if not model_dir.is_dir():
        return [f"{model_dir}: model directory not found"]

    config_path = model_dir / "config.yaml"
    if not config_path.is_file():
        return [f"{model_dir}: missing required file `config.yaml`"]

    try:
        config = _load_yaml(config_path)
    except Exception as exc:  # noqa: BLE001
        return [f"{model_dir}: failed to parse config.yaml ({exc})"]

    training_data = config.get("training_data")
    if not isinstance(training_data, dict):
        return [f"{model_dir}: `config.yaml` must define `training_data` section"]

    for key in REQUIRED_TRAINING_KEYS:
        if not str(training_data.get(key) or "").strip():
            errors.append(f"{model_dir}: training_data.{key} is required in config.yaml")

    model_id = _model_id_from_dir(model_dir)
    env_candidates = dataset_env_candidates(model_id=model_id, config=config)
    resolved = [name for name in env_candidates if str(os.getenv(name) or "").strip()]
    if not resolved:
        errors.append(
            f"{model_dir}: no dataset URI environment variable is set. "
            f"Set one of: {', '.join(env_candidates)}"
        )

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate that changed model projects have required dataset URI env wiring."
    )
    parser.add_argument(
        "model_dirs",
        nargs="+",
        help="Model directory paths (e.g. models/credit-card-fraud)",
    )
    args = parser.parse_args()

    all_errors: list[str] = []
    for model_dir in args.model_dirs:
        all_errors.extend(validate_model_dataset_env(Path(model_dir)))

    if all_errors:
        for err in all_errors:
            print(f"ERROR: {err}")
        return 1

    print("Dataset URI env contract validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
