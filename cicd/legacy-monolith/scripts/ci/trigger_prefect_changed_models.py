#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path
from urllib.parse import urlparse, urlunparse

from prefect.deployments import run_deployment


ROOT = Path(__file__).resolve().parents[2]


def changed_model_ids() -> list[str]:
    try:
        proc = subprocess.run(
            ["python", "scripts/ci/detect_changed_models.py"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError:
        return []
    model_ids: list[str] = []
    for line in proc.stdout.splitlines():
        parts = Path(line.strip()).parts
        if len(parts) >= 2 and parts[0] == "models":
            model_ids.append(parts[1])
    return sorted(set(model_ids))


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "y"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Trigger Prefect deployment for changed model projects.")
    parser.add_argument(
        "--deployment",
        default="model-projects-flow/model-projects",
        help="Deployment name in <flow>/<deployment> format",
    )
    parser.add_argument(
        "--promote-on-pass",
        default=None,
        help="Override promote_on_pass parameter (true/false).",
    )
    args = parser.parse_args()

    api_url = os.getenv("PREFECT_API_URL")
    auth_user = os.getenv("PREFECT_AUTH_USER")
    auth_password = os.getenv("PREFECT_AUTH_PASSWORD")
    if api_url and auth_user and auth_password:
        parsed = urlparse(api_url)
        if "@" not in parsed.netloc:
            netloc = f"{auth_user}:{auth_password}@{parsed.netloc}"
            os.environ["PREFECT_API_URL"] = urlunparse(parsed._replace(netloc=netloc))

    if not os.getenv("PREFECT_API_URL"):
        print("PREFECT_API_URL is not set; skipping Prefect deployment trigger.")
        return 0

    model_ids = changed_model_ids()
    if not model_ids:
        print("No changed model projects detected; skipping Prefect deployment trigger.")
        return 0

    promote_on_pass = _as_bool(args.promote_on_pass, default=False)
    flow_run = run_deployment(
        name=args.deployment,
        parameters={
            "selected_models": model_ids,
            "promote_on_pass": promote_on_pass,
        },
    )
    print(
        f"Triggered Prefect deployment `{args.deployment}` for models={model_ids}, "
        f"flow_run_id={flow_run.id}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
