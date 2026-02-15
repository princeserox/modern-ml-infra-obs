#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

REQUIRED_FILES = (
    "metadata.yaml",
    "config.yaml",
    "requirements.txt",
    "train.py",
    "evaluate.py",
)


def validate_model_dir(model_dir: Path) -> list[str]:
    errors: list[str] = []
    if not model_dir.exists() or not model_dir.is_dir():
        return [f"{model_dir}: model directory not found"]

    for rel in REQUIRED_FILES:
        target = model_dir / rel
        if not target.is_file():
            errors.append(f"{model_dir}: missing required file `{rel}`")

    notebooks_dir = model_dir / "notebooks"
    if not notebooks_dir.is_dir():
        errors.append(f"{model_dir}: missing required directory `notebooks/`")

    src_dir = model_dir / "src"
    if not src_dir.is_dir():
        errors.append(f"{model_dir}: missing required directory `src/`")
    else:
        packages = [p for p in src_dir.iterdir() if p.is_dir() and (p / "__init__.py").is_file()]
        if not packages:
            errors.append(
                f"{model_dir}: expected one Python package under `src/` with an `__init__.py`"
            )

    config_path = model_dir / "config.yaml"
    if config_path.is_file():
        try:
            config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
            td = config.get("training_data")
            if not isinstance(td, dict):
                errors.append(f"{model_dir}: `config.yaml` must define `training_data` section")
            else:
                for key in ("dataset_name", "version", "target_column", "file_format"):
                    if not str(td.get(key) or "").strip():
                        errors.append(
                            f"{model_dir}: training_data.{key} is required in config.yaml"
                        )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{model_dir}: failed to parse config.yaml ({exc})")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate model project contract.")
    parser.add_argument("model_dirs", nargs="+", help="Model directory paths (e.g. models/iris)")
    args = parser.parse_args()

    all_errors: list[str] = []
    for model in args.model_dirs:
        all_errors.extend(validate_model_dir(Path(model)))

    if all_errors:
        for err in all_errors:
            print(f"ERROR: {err}")
        return 1

    print("Model project validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
