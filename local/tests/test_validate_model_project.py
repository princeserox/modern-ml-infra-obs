import subprocess
import sys
from pathlib import Path


def _write(path: Path, content: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _create_minimal_valid_model(tmp_path: Path, model_id: str = "demo") -> Path:
    model_dir = tmp_path / "models" / model_id
    _write(
        model_dir / "metadata.yaml",
        "model_id: demo\nentrypoints:\n  train: models/demo/train.py\n  evaluate: models/demo/evaluate.py\n",
    )
    _write(
        model_dir / "config.yaml",
        "training_data:\n  dataset_name: demo-training\n  version: v1\n  target_column: target\n  file_format: csv\n",
    )
    _write(model_dir / "requirements.txt", "# demo deps\n")
    _write(model_dir / "train.py", "print('ok')\n")
    _write(model_dir / "evaluate.py", "print('ok')\n")
    _write(model_dir / "notebooks" / "README.md", "# nb\n")
    _write(model_dir / "src" / "demo_model" / "__init__.py", "")
    return model_dir


def _run_validator(model_dir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "scripts/ci/validate_model_project.py", str(model_dir)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_validate_model_project_requires_requirements_txt(tmp_path: Path):
    model_dir = _create_minimal_valid_model(tmp_path)
    (model_dir / "requirements.txt").unlink()
    result = _run_validator(model_dir)
    assert result.returncode == 1
    assert "missing required file `requirements.txt`" in result.stdout


def test_validate_model_project_passes_with_requirements_txt(tmp_path: Path):
    model_dir = _create_minimal_valid_model(tmp_path)
    result = _run_validator(model_dir)
    assert result.returncode == 0
    assert "Model project validation passed." in result.stdout
