from __future__ import annotations

import importlib
from pathlib import Path
import sys
import time

import pytest
import yaml

serving_app = None
SERVING_IMPORT_ERROR: Exception | None = None
try:
    from ml_pipeline.serving import app as serving_app
except ModuleNotFoundError as exc:
    SERVING_IMPORT_ERROR = exc


def _write_yaml(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")


def _require_serving_app() -> None:
    if serving_app is None:
        pytest.skip(f"model-serving test dependencies unavailable: {SERVING_IMPORT_ERROR}")


def _create_model_contract(
    models_root: Path,
    model_id: str,
    package_name: str,
    request_fields: list[str],
    mapping: dict[str, str],
) -> Path:
    model_dir = models_root / model_id
    _write_yaml(
        model_dir / "metadata.yaml",
        {
            "model_id": model_id,
            "owner": "test",
        },
    )
    _write_yaml(
        model_dir / "config.yaml",
        {
            "model_name": model_id,
            "default_stage": "Production",
            "features": {"request_fields": request_fields},
        },
    )
    pkg_dir = model_dir / "src" / package_name
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    workflow_src = "REQUEST_TO_TRAINING_COLUMNS = " + repr(mapping) + "\n"
    (pkg_dir / "workflow.py").write_text(workflow_src, encoding="utf-8")
    return model_dir


def test_build_contract_reloads_workflow_module(tmp_path, monkeypatch):
    _require_serving_app()
    models_root = tmp_path / "models"
    model_dir = _create_model_contract(
        models_root=models_root,
        model_id="reload-model",
        package_name="reload_model_pkg",
        request_fields=["a"],
        mapping={"a": "A"},
    )
    monkeypatch.setattr(serving_app, "MODELS_ROOT", models_root)

    contract_v1 = serving_app._build_contract(model_dir)
    assert contract_v1.request_to_training_columns["a"] == "A"

    _write_yaml(
        model_dir / "config.yaml",
        {
            "model_name": "reload-model",
            "default_stage": "Production",
            "features": {"request_fields": ["b"]},
        },
    )
    workflow_path = model_dir / "src" / "reload_model_pkg" / "workflow.py"
    workflow_path.write_text("REQUEST_TO_TRAINING_COLUMNS = {'b': 'B'}\n", encoding="utf-8")
    importlib.invalidate_caches()

    contract_v2 = serving_app._build_contract(model_dir)
    assert contract_v2.request_to_training_columns["b"] == "B"
    assert "a" not in contract_v2.request_to_training_columns


def test_registry_signature_changes_when_contract_changes(tmp_path, monkeypatch):
    _require_serving_app()
    models_root = tmp_path / "models"
    _create_model_contract(
        models_root=models_root,
        model_id="sig-model",
        package_name="sig_model_pkg",
        request_fields=["x"],
        mapping={"x": "X"},
    )
    monkeypatch.setattr(serving_app, "MODELS_ROOT", models_root)

    sig_v1 = serving_app._registry_signature()
    time.sleep(0.002)
    _write_yaml(
        models_root / "sig-model" / "config.yaml",
        {
            "model_name": "sig-model",
            "default_stage": "Production",
            "features": {"request_fields": ["x", "y"]},
        },
    )
    sig_v2 = serving_app._registry_signature()
    assert sig_v1 != sig_v2


def test_maybe_refresh_model_registry_detects_new_model(tmp_path, monkeypatch):
    _require_serving_app()
    models_root = tmp_path / "models"
    monkeypatch.setattr(serving_app, "MODELS_ROOT", models_root)
    monkeypatch.setattr(serving_app, "_MODEL_REGISTRY_LAST_REFRESH_TS", 0.0)
    monkeypatch.setattr(serving_app, "_MODEL_REGISTRY_LAST_SIGNATURE", "")

    _create_model_contract(
        models_root=models_root,
        model_id="first-model",
        package_name="first_model_pkg",
        request_fields=["x"],
        mapping={"x": "X"},
    )
    serving_app._maybe_refresh_model_registry(force=True)
    assert "first-model" in serving_app._current_registry()

    _create_model_contract(
        models_root=models_root,
        model_id="second-model",
        package_name="second_model_pkg",
        request_fields=["z"],
        mapping={"z": "Z"},
    )
    serving_app._maybe_refresh_model_registry(force=True)
    assert "second-model" in serving_app._current_registry()


def teardown_module():
    if serving_app is None:
        return
    for module_name in list(sys.modules):
        if (
            module_name.startswith("reload_model_pkg")
            or module_name.startswith("sig_model_pkg")
            or module_name.startswith("first_model_pkg")
            or module_name.startswith("second_model_pkg")
        ):
            del sys.modules[module_name]
