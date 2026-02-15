from __future__ import annotations

from pathlib import Path
import sys

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import detect_changed_models


def test_extract_model_dirs_ignores_template_and_deduplicates():
    changed_files = [
        "models/TEMPLATE/config.yaml",
        "models/my-model/config.yaml",
        "models/my-model/train.py",
        "models/another-model/metadata.yaml",
        "README.md",
    ]
    model_dirs = detect_changed_models._extract_model_dirs(changed_files)
    assert "models/TEMPLATE" not in model_dirs
    assert model_dirs == ["models/another-model", "models/my-model"]


def test_is_ignored_model_dir_case_insensitive():
    assert detect_changed_models._is_ignored_model_dir("TEMPLATE") is True
    assert detect_changed_models._is_ignored_model_dir("template") is True
    assert detect_changed_models._is_ignored_model_dir("credit-card-fraud") is False


def test_prefect_flow_normalizes_selected_models_and_skips_when_none():
    prefect = pytest.importorskip("prefect")
    assert prefect is not None
    import prefect_model_onboarding_flow as onboarding_flow

    normalized = onboarding_flow._normalize_selected_models(
        ["", "alpha-model", "TEMPLATE", "alpha-model", "beta-model"]
    )
    assert normalized == ["alpha-model", "beta-model"]

    skipped = onboarding_flow.model_onboarding_flow(
        selected_models=None,
        register_model=True,
        promote_to_production=False,
    )
    assert skipped["status"] == "skipped"
    assert skipped["reason"] == "no_selected_models"
