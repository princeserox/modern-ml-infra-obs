from __future__ import annotations

from pathlib import Path
import sys

import yaml

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import validate_dataset_env_contract as dataset_env_validator
import validate_model_project as model_validator


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _write_yaml(path: Path, payload: dict) -> None:
    _write(path, yaml.safe_dump(payload))


def _scaffold_minimal_model(model_dir: Path, include_training_data: bool) -> None:
    _write(model_dir / "README.md", "# sample\n")
    _write_yaml(model_dir / "metadata.yaml", {"model_id": model_dir.name, "owner": "qa"})

    config_payload: dict = {
        "model_name": model_dir.name,
        "features": {"request_fields": ["f1", "f2"]},
    }
    if include_training_data:
        config_payload["training_data"] = {
            "dataset_name": f"{model_dir.name}-training",
            "version": "latest",
            "target_column": "target",
            "file_format": "csv",
            "uri_env": "TEST_DATASET_URI",
        }
    _write_yaml(model_dir / "config.yaml", config_payload)

    _write(model_dir / "requirements.txt", "scikit-learn==1.5.1\n")
    _write(model_dir / "train.py", "print('train')\n")
    _write(model_dir / "evaluate.py", "print('evaluate')\n")
    _write(model_dir / "notebooks" / "README.md", "# notebooks\n")
    _write(model_dir / "src" / "sample_model" / "__init__.py", "")


def test_validate_model_project_requires_training_data(tmp_path):
    model_dir = tmp_path / "models" / "sample-model"
    _scaffold_minimal_model(model_dir=model_dir, include_training_data=False)

    errors = model_validator.validate_model_dir(model_dir)
    assert any("training_data" in err for err in errors)


def test_validate_dataset_env_contract_honors_uri_env(tmp_path, monkeypatch):
    model_dir = tmp_path / "models" / "sample-model"
    _scaffold_minimal_model(model_dir=model_dir, include_training_data=True)

    errors_without_env = dataset_env_validator.validate_model_dataset_env(model_dir)
    assert any("dataset URI environment variable" in err for err in errors_without_env)

    monkeypatch.setenv("TEST_DATASET_URI", "s3://bucket/path.csv")
    errors_with_env = dataset_env_validator.validate_model_dataset_env(model_dir)
    assert errors_with_env == []


def test_dataset_env_candidates_include_default_and_global(tmp_path):
    model_dir = tmp_path / "models" / "credit-card-fraud"
    _scaffold_minimal_model(model_dir=model_dir, include_training_data=True)
    cfg = dataset_env_validator._load_yaml(model_dir / "config.yaml")

    candidates = dataset_env_validator.dataset_env_candidates("credit-card-fraud", cfg)
    assert "CREDIT_CARD_FRAUD_DATASET_URI" in candidates
    assert "MODEL_DATASET_URI" in candidates
