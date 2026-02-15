#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from detect_changed_models import _extract_model_dirs

ROOT = Path(__file__).resolve().parents[1]


def _staged_files() -> list[str]:
    proc = subprocess.run(
        ["git", "diff", "--cached", "--name-only"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _validate_model_dirs(model_dirs: list[str]) -> int:
    if not model_dirs:
        print("pre-commit: no model folder changes detected; skipping model validation.")
        return 0

    print("pre-commit: validating model folders:")
    for model_dir in model_dirs:
        print(f" - {model_dir}")

    for model_dir in model_dirs:
        proc = subprocess.run(
            [sys.executable, "scripts/validate_model_project.py", model_dir],
            cwd=ROOT,
            check=False,
        )
        if proc.returncode != 0:
            return proc.returncode
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate changed model projects during pre-commit. "
            "Runs full model contract checks, including pinned requirements rules."
        )
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="File paths from pre-commit hook; if empty, staged git files are used.",
    )
    args = parser.parse_args()

    files = [str(Path(file_path)) for file_path in args.files] if args.files else _staged_files()
    model_dirs = _extract_model_dirs(files)
    return _validate_model_dirs(model_dirs)


if __name__ == "__main__":
    raise SystemExit(main())
