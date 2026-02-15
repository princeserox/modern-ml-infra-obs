#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import os
import subprocess
from pathlib import Path

from prefect.client.orchestration import get_client
from prefect.deployments import run_deployment

ROOT = Path(__file__).resolve().parents[1]
TERMINAL_STATES = {"COMPLETED", "FAILED", "CRASHED", "CANCELLED"}


def changed_model_ids() -> list[str]:
    proc = subprocess.run(
        ["python", "scripts/detect_changed_models.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []

    model_ids: list[str] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = Path(line).parts
        if len(parts) >= 2 and parts[0] == "models":
            model_ids.append(parts[1])
    return sorted(set(model_ids))


async def wait_for_terminal_state(flow_run_id: str, poll_seconds: int = 10, timeout_seconds: int = 7200) -> str:
    elapsed = 0
    async with get_client() as client:
        while elapsed <= timeout_seconds:
            run = await client.read_flow_run(flow_run_id)
            state_name = str(run.state_name or "UNKNOWN").upper()
            if state_name in TERMINAL_STATES:
                return state_name
            await asyncio.sleep(poll_seconds)
            elapsed += poll_seconds
    return "TIMEOUT"


def main() -> int:
    model_ids = changed_model_ids()
    if not model_ids:
        print("No changed model projects detected; skipping Prefect trigger.")
        return 0

    deployment = os.getenv("PREFECT_DEPLOYMENT_FULL_NAME", "model-onboarding-flow/model-onboarding")
    register_model = os.getenv("MLFLOW_REGISTER_MODEL", "true").lower() in {"1", "true", "yes", "y"}
    promote_to_production = os.getenv("MLFLOW_PROMOTE_TO_PRODUCTION", "false").lower() in {"1", "true", "yes", "y"}
    wait_for_completion = os.getenv("WAIT_FOR_PREFECT_RUN", "true").lower() in {"1", "true", "yes", "y"}

    flow_run = run_deployment(
        name=deployment,
        parameters={
            "selected_models": model_ids,
            "register_model": register_model,
            "promote_to_production": promote_to_production,
        },
        timeout=0,
    )

    flow_run_id = str(flow_run.id)
    print(f"Triggered deployment={deployment} models={model_ids} flow_run_id={flow_run_id}")

    if not wait_for_completion:
        return 0

    state = asyncio.run(wait_for_terminal_state(flow_run_id=flow_run_id))
    print(f"Flow run terminal state: {state}")

    if state != "COMPLETED":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
