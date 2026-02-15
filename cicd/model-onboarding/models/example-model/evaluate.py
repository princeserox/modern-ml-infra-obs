from __future__ import annotations

from pathlib import Path
import os

import mlflow
import yaml
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

MODEL_DIR = Path(__file__).resolve().parent


def _load_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Invalid yaml object in {path}")
    return data


def _as_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _resolve_model_uri(model_name: str, default_stage: str) -> str:
    model_version = os.getenv("MLFLOW_MODEL_VERSION")
    if model_version:
        return f"models:/{model_name}/{model_version}"
    stage = os.getenv("MLFLOW_MODEL_STAGE", default_stage)
    return f"models:/{model_name}/{stage}"


def main() -> None:
    cfg = _load_yaml(MODEL_DIR / "config.yaml")
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    model_name = str(cfg.get("model_name") or MODEL_DIR.name)
    default_stage = str(cfg.get("default_stage", "Staging"))
    model_uri = _resolve_model_uri(model_name=model_name, default_stage=default_stage)

    mlflow.set_tracking_uri(tracking_uri)
    model = mlflow.pyfunc.load_model(model_uri)

    data = load_iris(as_frame=True)
    x = data.data
    y = data.target
    _, x_test, _, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

    preds = model.predict(x_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")

    min_acc = _as_float("MIN_ACCURACY_THRESHOLD", 0.8)
    min_f1 = _as_float("MIN_F1_THRESHOLD", 0.8)
    passed = acc >= min_acc and f1 >= min_f1

    result = {
        "model_uri": model_uri,
        "accuracy": acc,
        "f1_macro": f1,
        "thresholds": {"min_accuracy": min_acc, "min_f1_macro": min_f1},
        "passed": passed,
    }
    print(result)

    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
