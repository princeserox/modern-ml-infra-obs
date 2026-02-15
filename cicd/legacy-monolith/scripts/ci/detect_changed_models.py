#!/usr/bin/env python3
from __future__ import annotations

import os
import subprocess
from pathlib import Path


def git_changed_files(base: str, head: str) -> list[str]:
    try:
        result = subprocess.run(
            ["git", "diff", "--name-only", f"{base}..{head}"],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError:
        # Happens on shallow repos or first-commit branches; CI caller will treat as no model changes.
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def resolve_range() -> tuple[str, str]:
    bitbucket_target = os.getenv("BITBUCKET_PR_DESTINATION_BRANCH")
    bitbucket_commit = os.getenv("BITBUCKET_COMMIT")
    if bitbucket_target:
        return (f"origin/{bitbucket_target}", bitbucket_commit or "HEAD")

    event_name = os.getenv("GITHUB_EVENT_NAME", "")
    sha = os.getenv("GITHUB_SHA", "HEAD")

    if event_name == "pull_request":
        base_ref = os.getenv("GITHUB_BASE_REF", "main")
        return (f"origin/{base_ref}", sha)

    before = os.getenv("GITHUB_EVENT_BEFORE")
    if before and set(before) != {"0"}:
        return (before, sha)

    return ("HEAD~1", sha)


def main() -> None:
    base, head = resolve_range()
    changed = git_changed_files(base, head)

    model_dirs: set[str] = set()
    for file_path in changed:
        parts = Path(file_path).parts
        if len(parts) >= 2 and parts[0] == "models":
            model_dirs.add(str(Path(parts[0]) / parts[1]))

    for model_dir in sorted(model_dirs):
        print(model_dir)


if __name__ == "__main__":
    main()
