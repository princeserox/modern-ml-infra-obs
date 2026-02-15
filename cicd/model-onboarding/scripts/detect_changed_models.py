#!/usr/bin/env python3
from __future__ import annotations

import os
import subprocess
from pathlib import Path

IGNORED_MODEL_DIRS = {"TEMPLATE"}


def _git_changed_files(base: str, head: str) -> list[str]:
    try:
        result = subprocess.run(
            ["git", "diff", "--name-only", f"{base}..{head}"],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _resolve_range() -> tuple[str, str]:
    pr_target = os.getenv("BITBUCKET_PR_DESTINATION_BRANCH")
    commit = os.getenv("BITBUCKET_COMMIT", "HEAD")

    if pr_target:
        return (f"origin/{pr_target}", commit)

    return ("HEAD~1", commit)


def _is_ignored_model_dir(model_dir: str) -> bool:
    return model_dir.upper() in IGNORED_MODEL_DIRS


def _extract_model_dirs(file_paths: list[str]) -> list[str]:
    model_dirs: set[str] = set()
    for file_path in file_paths:
        parts = Path(file_path).parts
        if len(parts) >= 2 and parts[0] == "models":
            model_dir = str(parts[1])
            if _is_ignored_model_dir(model_dir):
                continue
            model_dirs.add(str(Path(parts[0]) / model_dir))
    return sorted(model_dirs)


def main() -> None:
    base, head = _resolve_range()
    changed = _git_changed_files(base, head)
    for model_dir in _extract_model_dirs(changed):
        print(model_dir)


if __name__ == "__main__":
    main()
