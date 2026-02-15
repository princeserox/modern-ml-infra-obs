#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import venv

from prefect import flow, get_run_logger, task

ROOT = Path(__file__).resolve().parents[1]
IGNORED_MODEL_IDS = {"TEMPLATE"}


def _normalize_selected_models(selected_models: list[str] | None) -> list[str]:
    if not selected_models:
        return []
    normalized: list[str] = []
    seen: set[str] = set()
    for model_id in selected_models:
        candidate = str(model_id).strip()
        if not candidate:
            continue
        if candidate.upper() in IGNORED_MODEL_IDS:
            continue
        if candidate in seen:
            continue
        normalized.append(candidate)
        seen.add(candidate)
    return normalized


def _run(cmd: list[str], env: dict[str, str] | None = None) -> str:
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        env={**os.environ, **(env or {})},
        text=True,
        capture_output=True,
        check=True,
    )
    return proc.stdout.strip()


def _venv_python_path(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _runtime_key(model_dir: str, requirements_path: Path) -> str:
    hasher = hashlib.sha256()
    hasher.update(model_dir.encode("utf-8"))
    if requirements_path.is_file():
        hasher.update(requirements_path.read_bytes())
    return hasher.hexdigest()[:12]


def _ensure_model_runtime(model_dir: str) -> str:
    req = ROOT / model_dir / "requirements.txt"
    runtime_root = Path(os.getenv("PREFECT_MODEL_VENV_ROOT", "/tmp/prefect-model-venvs"))
    runtime_key = _runtime_key(model_dir=model_dir, requirements_path=req)
    venv_dir = runtime_root / f"{Path(model_dir).name}-{runtime_key}"
    python_exec = _venv_python_path(venv_dir)

    if not python_exec.is_file():
        venv_dir.parent.mkdir(parents=True, exist_ok=True)
        builder = venv.EnvBuilder(with_pip=True, clear=False, symlinks=True)
        builder.create(venv_dir)

    return str(python_exec)


@task
def validate_model_contract(model_dir: str) -> None:
    _run([sys.executable, "scripts/validate_model_project.py", model_dir])


@task
def prepare_model_runtime(model_dir: str) -> str:
    python_exec = _ensure_model_runtime(model_dir=model_dir)
    req = ROOT / model_dir / "requirements.txt"
    if req.is_file():
        _run(
            [python_exec, "-m", "pip", "install", "--no-cache-dir", "-r", str(req)],
            env={"PIP_DISABLE_PIP_VERSION_CHECK": "1"},
        )
    return python_exec


@task
def run_model_entrypoints(
    model_dir: str,
    python_exec: str,
    register_model: bool,
    promote_to_production: bool,
) -> dict[str, str]:
    train_env = {
        "MLFLOW_REGISTER_MODEL": "true" if register_model else "false",
        "MLFLOW_PROMOTE_TO_PRODUCTION": "false",
    }
    eval_env = {
        "MLFLOW_PROMOTE_TO_PRODUCTION": "true" if promote_to_production else "false",
        "EVALUATE_LATEST_REGISTERED": "true",
        "SKIP_REGISTRY_EVALUATE_IF_MISSING": "false",
    }

    train_out = _run([python_exec, f"{model_dir}/train.py"], env=train_env)
    eval_out = _run([python_exec, f"{model_dir}/evaluate.py"], env=eval_env)
    return {
        "model_dir": model_dir,
        "python_exec": python_exec,
        "train": train_out,
        "evaluate": eval_out,
    }


@flow(name="model-onboarding-flow")
def model_onboarding_flow(
    selected_models: list[str] | None = None,
    register_model: bool = True,
    promote_to_production: bool = False,
) -> dict[str, object]:
    logger = get_run_logger()

    # Important enterprise guardrail:
    # onboarding flow only runs models explicitly passed by CI changed-model detection.
    model_ids = _normalize_selected_models(selected_models)
    if not model_ids:
        logger.info("No explicitly selected models; skipping onboarding run.")
        return {"status": "skipped", "reason": "no_selected_models"}

    results: list[dict[str, str]] = []
    for model_id in model_ids:
        model_dir = f"models/{model_id}"
        logger.info("Running onboarding flow for %s", model_dir)

        validate_model_contract(model_dir)
        python_exec = prepare_model_runtime(model_dir)
        result = run_model_entrypoints(
            model_dir=model_dir,
            python_exec=python_exec,
            register_model=register_model,
            promote_to_production=promote_to_production,
        )
        results.append(result)

    return {
        "status": "completed",
        "models": model_ids,
        "register_model": register_model,
        "promote_to_production": promote_to_production,
        "results": results,
    }


if __name__ == "__main__":
    print(model_onboarding_flow())
