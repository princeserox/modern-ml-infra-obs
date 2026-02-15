from __future__ import annotations

from pathlib import Path
import os
import sys

import mlflow
import mlflow.sklearn
import yaml
from sklearn.metrics import accuracy_score, f1_score

MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIR / "src"))

from template_model.workflow import build_pipeline, load_dataset


def _load_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Invalid yaml object in {path}")
    return data


def _as_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.lower() in {"1", "true", "yes", "y"}


def main() -> None:
    cfg = _load_yaml(MODEL_DIR / "config.yaml")
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", str(cfg.get("experiment_name", "template-model")))
    model_name = str(cfg.get("model_name") or MODEL_DIR.name)
    register_model = _as_bool("MLFLOW_REGISTER_MODEL", default=False)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    x_train, x_test, y_train, y_test = load_dataset()
    model = build_pipeline()

    with mlflow.start_run(run_name=f"train-{MODEL_DIR.name}"):
        model.fit(x_train, y_train)
        preds = model.predict(x_test)
        acc = float(accuracy_score(y_test, preds))
        f1 = float(f1_score(y_test, preds, average="macro"))

        mlflow.log_metrics({"accuracy": acc, "f1_macro": f1})
        mlflow.log_param("model_id", MODEL_DIR.name)

        registered_name = model_name if register_model else None
        logged = mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=registered_name,
            input_example=x_train.head(3),
        )

        print(
            {
                "accuracy": acc,
                "f1_macro": f1,
                "run_id": mlflow.active_run().info.run_id,
                "model_name": model_name if register_model else None,
                "model_version": logged.registered_model_version,
            }
        )


if __name__ == "__main__":
    main()
