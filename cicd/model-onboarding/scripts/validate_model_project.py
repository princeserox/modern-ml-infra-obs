#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import re

import yaml

REQUIRED_FILES = (
    "README.md",
    "metadata.yaml",
    "config.yaml",
    "requirements.txt",
    "train.py",
    "evaluate.py",
)

UNPINNED_SPECIFIERS = (">=", "<=", "~=", "!=", ">", "<")
REQUIRED_TRAINING_DATA_KEYS = ("dataset_name", "version", "target_column", "file_format")


def _validate_pinned_requirements(requirements_path: Path) -> list[str]:
    errors: list[str] = []
    if not requirements_path.is_file():
        return errors

    lines = requirements_path.read_text(encoding="utf-8").splitlines()
    pinned_count = 0
    for lineno, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue

        if line.startswith(("-r ", "--requirement ", "-c ", "--constraint ")):
            errors.append(
                f"{requirements_path}: line {lineno} uses nested requirements/constraints; "
                "list pinned package versions directly in this file"
            )
            continue

        if line.startswith("-"):
            # Allow pip options (index-url, extra-index-url, trusted-host, etc.)
            continue

        # Allow direct URL requirement syntax if it is explicitly pinned to an immutable ref.
        if " @ " in line:
            pinned_count += 1
            continue

        if any(spec in line for spec in UNPINNED_SPECIFIERS) and "==" not in line:
            errors.append(
                f"{requirements_path}: line {lineno} must pin exact version with `==` "
                f"(found `{line}`)"
            )
            continue

        if "==" not in line:
            # Accept editable/local installs only when pinned versions are also present.
            if re.match(r"^[A-Za-z0-9_.-]+$", line):
                errors.append(
                    f"{requirements_path}: line {lineno} must pin exact version with `==` "
                    f"(found `{line}`)"
                )
                continue
            if line.startswith(("git+", "http://", "https://", "file:")):
                errors.append(
                    f"{requirements_path}: line {lineno} must use a pinned package version or "
                    "an immutable direct reference with `name @ ...`"
                )
                continue

        pinned_count += 1

    if pinned_count == 0:
        errors.append(f"{requirements_path}: must include at least one pinned dependency")

    return errors


def validate_model_dir(model_dir: Path) -> list[str]:
    errors: list[str] = []
    if not model_dir.exists() or not model_dir.is_dir():
        return [f"{model_dir}: model directory not found"]

    for rel in REQUIRED_FILES:
        target = model_dir / rel
        if not target.is_file():
            errors.append(f"{model_dir}: missing required file `{rel}`")

    errors.extend(_validate_pinned_requirements(model_dir / "requirements.txt"))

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
            model_name = str(config.get("model_name") or "").strip()
            if not model_name:
                errors.append(f"{model_dir}: `config.yaml` requires `model_name`")
            request_fields = config.get("features", {}).get("request_fields", [])
            if not isinstance(request_fields, list) or not request_fields:
                errors.append(
                    f"{model_dir}: `config.yaml` requires `features.request_fields` list"
                )
            training_data = config.get("training_data")
            if not isinstance(training_data, dict):
                errors.append(f"{model_dir}: `config.yaml` must define `training_data` section")
            else:
                for key in REQUIRED_TRAINING_DATA_KEYS:
                    if not str(training_data.get(key) or "").strip():
                        errors.append(
                            f"{model_dir}: training_data.{key} is required in config.yaml"
                        )
                uri_env = training_data.get("uri_env")
                if uri_env is not None:
                    if not isinstance(uri_env, str) or not uri_env.strip():
                        errors.append(
                            f"{model_dir}: training_data.uri_env must be a non-empty string when set"
                        )
                    elif not re.match(r"^[A-Z][A-Z0-9_]*$", uri_env.strip()):
                        errors.append(
                            f"{model_dir}: training_data.uri_env must look like an env var name "
                            "(e.g. CREDIT_CARD_FRAUD_DATASET_URI)"
                        )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{model_dir}: failed to parse config.yaml ({exc})")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate model project contract.")
    parser.add_argument("model_dirs", nargs="+", help="Model directory paths (e.g. models/example-model)")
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
