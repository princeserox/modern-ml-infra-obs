from __future__ import annotations

import ast
import json
import logging
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import docker
from prometheus_client import start_http_server
from requests import exceptions as requests_exceptions
import yaml
from prefect import flow, task

from ml_pipeline.observability.metrics import (
    ORCHESTRATION_CONTAINER_EVENTS_TOTAL,
    ORCHESTRATION_DEP_INSTALL_TOTAL,
    ORCHESTRATION_RUN_DURATION_SECONDS,
    ORCHESTRATION_RUNS_TOTAL,
)
from ml_pipeline.promotion.run import promote_version


ROOT = Path(__file__).resolve().parents[3]
MODELS_ROOT = ROOT / "models"
LOGGER = logging.getLogger(__name__)
_ORCHESTRATION_METRICS_SERVER_STARTED = False

ML_ENV_KEYS = [
    "MLFLOW_TRACKING_URI",
    "MLFLOW_MODEL_NAME",
    "MLFLOW_MODEL_STAGE",
    "MLFLOW_MODEL_VERSION",
    "MLFLOW_REGISTER_MODEL",
    "MLFLOW_PROMOTE_TO_PRODUCTION",
    "MLFLOW_EXPERIMENT_NAME",
    "MIN_ACCURACY_THRESHOLD",
    "MIN_F1_THRESHOLD",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "MLFLOW_S3_ENDPOINT_URL",
    "APP_ENV",
    "PIP_INDEX_URL",
    "PIP_EXTRA_INDEX_URL",
    "PIP_TRUSTED_HOST",
    "TRAINER_IMAGE",
    "TESTER_IMAGE",
    "DOCKER_NETWORK_NAME",
]


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML object in {path}")
    return data


def _parse_script_output(stdout: str) -> dict[str, Any]:
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        return {}
    payload = lines[-1]
    for parser in (json.loads, ast.literal_eval):
        try:
            result = parser(payload)
            if isinstance(result, dict):
                return result
        except Exception:
            continue
    return {"raw_output": payload}


def _discover_models() -> list[str]:
    if not MODELS_ROOT.exists():
        return []
    return sorted(
        p.name
        for p in MODELS_ROOT.iterdir()
        if p.is_dir() and (p / "metadata.yaml").is_file() and (p / "config.yaml").is_file()
    )


def _as_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "y"}


def _compose_project_name() -> str:
    raw = os.getenv("COMPOSE_PROJECT_NAME")
    if raw:
        return raw
    return "newproject"


def _resolve_runner_image(runner: str) -> str:
    env_key = "TRAINER_IMAGE" if runner == "trainer" else "TESTER_IMAGE"
    override = os.getenv(env_key)
    if override:
        return override
    return f"{_compose_project_name()}-{runner}"


def _resolve_network_name() -> str:
    override = os.getenv("DOCKER_NETWORK_NAME")
    if override:
        return override
    return f"{_compose_project_name()}_default"


def _container_env() -> dict[str, str]:
    payload: dict[str, str] = {}
    for key in ML_ENV_KEYS:
        value = os.getenv(key)
        if value is not None:
            payload[key] = value
    return payload


def _maybe_start_orchestration_metrics_server() -> None:
    global _ORCHESTRATION_METRICS_SERVER_STARTED
    if _ORCHESTRATION_METRICS_SERVER_STARTED:
        return
    enabled = _as_bool(os.getenv("ORCHESTRATION_METRICS_ENABLED"), default=False)
    if not enabled:
        return
    raw_port = os.getenv("ORCHESTRATION_METRICS_PORT", "9106")
    try:
        port = int(raw_port)
    except ValueError:
        port = 9106
    try:
        start_http_server(max(1, port))
        _ORCHESTRATION_METRICS_SERVER_STARTED = True
    except OSError as exc:
        LOGGER.warning("Unable to start orchestration metrics server on port %s: %s", port, exc)


def _container_timeout_seconds() -> int:
    raw = os.getenv("MODEL_RUN_TIMEOUT_SECONDS", "1800")
    try:
        timeout = int(raw)
    except ValueError:
        timeout = 1800
    return max(timeout, 30)


def _resolve_requirements_path(
    model_id: str,
    metadata: dict[str, Any] | None = None,
) -> str:
    metadata = metadata or {}
    contract = metadata.get("contract")
    if isinstance(contract, dict):
        configured = contract.get("requirements")
        if configured and str(configured).strip():
            return str(configured)
    return f"models/{model_id}/requirements.txt"


def _build_container_command(
    entrypoint_path: str,
    args: list[str] | None,
    requirements_path: str | None,
) -> list[str]:
    entrypoint_cmd = " ".join(
        shlex.quote(part) for part in ["python", entrypoint_path, *(args or [])]
    )
    if not requirements_path:
        return ["python", entrypoint_path, *(args or [])]

    req = shlex.quote(requirements_path)
    script = (
        f"set -e; "
        f"if [ ! -f {req} ]; then "
        f"echo '__DEPENDENCY_INSTALL_ERROR__:missing_requirements_file:{requirements_path}' 1>&2; "
        f"exit 10; "
        f"fi; "
        f"echo '__DEPENDENCY_INSTALL_START__:{requirements_path}'; "
        f"python -m pip install --no-cache-dir -r {req}; "
        f"echo '__DEPENDENCY_INSTALL_DONE__:{requirements_path}'; "
        f"{entrypoint_cmd}"
    )
    return ["/bin/sh", "-lc", script]


def _install_requirements_local(requirements_path: str, model_id: str, runner: str) -> None:
    req_file = ROOT / requirements_path
    if not req_file.is_file():
        ORCHESTRATION_DEP_INSTALL_TOTAL.labels(
            model_id=model_id, runner=runner, outcome="error"
        ).inc()
        raise FileNotFoundError(f"Missing requirements file for model `{model_id}`: {requirements_path}")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-cache-dir", "-r", str(req_file)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    ORCHESTRATION_DEP_INSTALL_TOTAL.labels(
        model_id=model_id, runner=runner, outcome="success"
    ).inc()


def _run_in_short_lived_container(
    model_id: str,
    runner: str,
    entrypoint_path: str,
    args: list[str] | None = None,
    requirements_path: str | None = None,
) -> tuple[str, str]:
    command = _build_container_command(
        entrypoint_path=entrypoint_path,
        args=args,
        requirements_path=requirements_path,
    )
    image = _resolve_runner_image(runner=runner)
    network_name = _resolve_network_name()
    environment = _container_env()
    environment["RUNNER_IMAGE"] = image
    environment["RUNNER_TYPE"] = runner
    timeout_seconds = _container_timeout_seconds()

    client = docker.from_env()
    ORCHESTRATION_CONTAINER_EVENTS_TOTAL.labels(
        model_id=model_id, runner=runner, event="create_attempt"
    ).inc()
    container = client.containers.run(
        image=image,
        command=command,
        network=network_name,
        environment=environment,
        detach=True,
        auto_remove=False,
    )
    try:
        ORCHESTRATION_CONTAINER_EVENTS_TOTAL.labels(
            model_id=model_id, runner=runner, event="started"
        ).inc()
        try:
            result = container.wait(timeout=timeout_seconds)
        except requests_exceptions.ReadTimeout as exc:
            ORCHESTRATION_CONTAINER_EVENTS_TOTAL.labels(
                model_id=model_id, runner=runner, event="timeout"
            ).inc()
            try:
                container.kill()
                ORCHESTRATION_CONTAINER_EVENTS_TOTAL.labels(
                    model_id=model_id, runner=runner, event="killed"
                ).inc()
            except Exception:  # noqa: BLE001
                ORCHESTRATION_CONTAINER_EVENTS_TOTAL.labels(
                    model_id=model_id, runner=runner, event="kill_error"
                ).inc()
            raise TimeoutError(
                f"Container run timed out after {timeout_seconds}s for model={model_id} runner={runner}"
            ) from exc

        status_code = int(result.get("StatusCode", 1))
        stdout = container.logs(stdout=True, stderr=False).decode("utf-8", errors="replace")
        stderr = container.logs(stdout=False, stderr=True).decode("utf-8", errors="replace")
        dep_start = "__DEPENDENCY_INSTALL_START__" in stdout
        dep_done = "__DEPENDENCY_INSTALL_DONE__" in stdout

        if dep_start and dep_done:
            ORCHESTRATION_DEP_INSTALL_TOTAL.labels(
                model_id=model_id, runner=runner, outcome="success"
            ).inc()
        elif dep_start and status_code != 0:
            ORCHESTRATION_DEP_INSTALL_TOTAL.labels(
                model_id=model_id, runner=runner, outcome="error"
            ).inc()

        if status_code != 0:
            ORCHESTRATION_CONTAINER_EVENTS_TOTAL.labels(
                model_id=model_id, runner=runner, event="exit_error"
            ).inc()
            dep_issue = (
                "__DEPENDENCY_INSTALL_ERROR__" in stderr
                or (dep_start and not dep_done)
                or "pip install" in stderr.lower()
            )
            failure_kind = "dependency_install_failed" if dep_issue else "entrypoint_failed"
            raise RuntimeError(
                "Containerized runner failed: "
                f"model={model_id}, runner={runner}, image={image}, status={status_code}, "
                f"failure_kind={failure_kind}, stderr={stderr.strip()}"
            )
        ORCHESTRATION_CONTAINER_EVENTS_TOTAL.labels(
            model_id=model_id, runner=runner, event="completed"
        ).inc()
        return stdout, stderr
    except docker.errors.DockerException:
        ORCHESTRATION_CONTAINER_EVENTS_TOTAL.labels(
            model_id=model_id, runner=runner, event="docker_error"
        ).inc()
        raise
    finally:
        try:
            container.remove(force=True)
            ORCHESTRATION_CONTAINER_EVENTS_TOTAL.labels(
                model_id=model_id, runner=runner, event="removed"
            ).inc()
        except Exception:  # noqa: BLE001
            ORCHESTRATION_CONTAINER_EVENTS_TOTAL.labels(
                model_id=model_id, runner=runner, event="remove_error"
            ).inc()
            pass


@task
def run_model_entrypoint(
    model_id: str,
    entrypoint_path: str,
    args: list[str] | None = None,
    runner: str = "trainer",
    requirements_path: str | None = None,
) -> dict[str, Any]:
    use_container_runner = _as_bool(os.getenv("MODEL_RUN_IN_CONTAINERS"), default=True)
    allow_process_fallback = _as_bool(
        os.getenv("MODEL_RUN_FALLBACK_TO_PROCESS"),
        default=False,
    )
    used_container_runner = False
    resolved_requirements_path = requirements_path or _resolve_requirements_path(model_id=model_id)
    start_time = time.monotonic()

    stdout = ""
    stderr = ""
    mode = "process"
    if use_container_runner:
        try:
            stdout, stderr = _run_in_short_lived_container(
                model_id=model_id,
                runner=runner,
                entrypoint_path=entrypoint_path,
                args=args,
                requirements_path=resolved_requirements_path,
            )
            used_container_runner = True
            mode = "container"
        except Exception as exc:  # noqa: BLE001
            ORCHESTRATION_RUNS_TOTAL.labels(
                model_id=model_id, runner=runner, mode="container", outcome="error"
            ).inc()
            ORCHESTRATION_RUN_DURATION_SECONDS.labels(
                model_id=model_id, runner=runner, mode="container", outcome="error"
            ).observe(time.monotonic() - start_time)
            if not allow_process_fallback:
                raise
            LOGGER.warning(
                "Containerized runner failed for model `%s` (`%s`): %s. Falling back to local process.",
                model_id,
                entrypoint_path,
                exc,
            )

    if not stdout:
        _install_requirements_local(
            requirements_path=resolved_requirements_path,
            model_id=model_id,
            runner=runner,
        )
        cmd = [sys.executable, entrypoint_path, *(args or [])]
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        stdout = proc.stdout
        stderr = proc.stderr
        mode = "process"

    result = _parse_script_output(stdout)
    result["entrypoint"] = entrypoint_path
    result["entrypoint_args"] = args or []
    result["runner"] = runner
    result["runner_mode"] = "container" if used_container_runner else "process"
    result["requirements_path"] = resolved_requirements_path
    if stderr.strip():
        result["stderr"] = stderr.strip()
    ORCHESTRATION_RUNS_TOTAL.labels(
        model_id=model_id, runner=runner, mode=mode, outcome="success"
    ).inc()
    ORCHESTRATION_RUN_DURATION_SECONDS.labels(
        model_id=model_id, runner=runner, mode=mode, outcome="success"
    ).observe(time.monotonic() - start_time)
    return result


@task
def gate_model(model_id: str, eval_result: dict[str, Any], min_accuracy: float, min_f1_macro: float) -> dict[str, Any]:
    acc = float(eval_result.get("accuracy", 0.0))
    f1 = float(eval_result.get("f1_macro", 0.0))
    passed = acc >= min_accuracy and f1 >= min_f1_macro
    return {
        "model_id": model_id,
        "accuracy": acc,
        "f1_macro": f1,
        "min_accuracy": min_accuracy,
        "min_f1_macro": min_f1_macro,
        "passed": passed,
    }


@task
def promote_model(model_id: str, model_version: str, model_name: str, stage: str = "Production") -> dict[str, Any]:
    return promote_version(model_version=model_version, model_name=model_name, stage=stage)


@flow(name="model-projects-flow")
def model_projects_flow(selected_models: list[str] | None = None, promote_on_pass: bool = False) -> dict[str, Any]:
    _maybe_start_orchestration_metrics_server()
    selected_models = selected_models or _discover_models()
    if not selected_models:
        return {"models": {}, "selected_models": [], "promote_on_pass": promote_on_pass}

    results: dict[str, Any] = {}
    for model_id in selected_models:
        metadata = _load_yaml(MODELS_ROOT / model_id / "metadata.yaml")
        config = _load_yaml(MODELS_ROOT / model_id / "config.yaml")

        entrypoints = metadata.get("entrypoints", {})
        train_entry = str(entrypoints.get("train", f"models/{model_id}/train.py"))
        eval_entry = str(entrypoints.get("evaluate", f"models/{model_id}/evaluate.py"))

        train_result = run_model_entrypoint(
            model_id=model_id,
            entrypoint_path=train_entry,
            runner="trainer",
            requirements_path=_resolve_requirements_path(model_id=model_id, metadata=metadata),
        )

        model_name = str(config.get("model_name", f"{model_id}-model"))
        model_version = str(train_result.get("model_version") or "")
        if not model_version:
            raise ValueError(
                f"Model `{model_id}` training did not return model_version; cannot evaluate candidate"
            )
        eval_result = run_model_entrypoint(
            model_id=model_id,
            entrypoint_path=eval_entry,
            args=["--model-name", model_name, "--model-version", model_version],
            runner="tester",
            requirements_path=_resolve_requirements_path(model_id=model_id, metadata=metadata),
        )

        quality_gates = config.get("quality_gates", {})
        gate_result = gate_model(
            model_id=model_id,
            eval_result=eval_result,
            min_accuracy=float(quality_gates.get("min_accuracy", 0.0)),
            min_f1_macro=float(quality_gates.get("min_f1_macro", 0.0)),
        )

        promotion_result = None
        if promote_on_pass and gate_result["passed"]:
            promotion_result = promote_model(
                model_id=model_id,
                model_version=model_version,
                model_name=model_name,
                stage=str(config.get("default_stage", "Production")),
            )

        results[model_id] = {
            "train": train_result,
            "evaluate": eval_result,
            "gate": gate_result,
            "promotion": promotion_result,
        }

    return {
        "models": results,
        "selected_models": selected_models,
        "promote_on_pass": promote_on_pass,
    }


if __name__ == "__main__":
    print(model_projects_flow())
