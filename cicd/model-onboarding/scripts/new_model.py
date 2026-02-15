#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"


def _write(path: Path, content: str, force: bool) -> None:
    if path.exists() and not force:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _dataset_uri_env_name(model_id: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", model_id).strip("_").upper()
    return f"{normalized}_DATASET_URI"


def _templates(model_id: str, package_name: str, model_name: str, dataset_uri_env: str, owner: str) -> dict[str, str]:
    return {
        "README.md": f"""# {model_id}

## Purpose
Describe business objective, data assumptions, and expected consumers.

## Dataset Contract
- Set dataset URI in `{dataset_uri_env}` (or fallback `MODEL_DATASET_URI`).
- `config.yaml` contains schema-level contract for training and serving.

## Entrypoints
- train: `models/{model_id}/train.py`
- evaluate: `models/{model_id}/evaluate.py`
""",
        "metadata.yaml": f"""model_id: {model_id}
owner: {owner}
entrypoints:
  train: models/{model_id}/train.py
  evaluate: models/{model_id}/evaluate.py
contract:
  raw_input_schema_endpoint: /models/{model_id}/parameters
  prediction_endpoint: /predict/{model_id}
""",
        "config.yaml": f"""model_name: {model_name}
experiment_name: {model_name}
default_stage: Production
training_data:
  dataset_name: {model_id}-training
  version: latest
  target_column: target
  file_format: csv
  uri_env: {dataset_uri_env}
features:
  request_fields:
    - feature_1
    - feature_2
    - feature_3
    - feature_4
    - feature_5
""",
        "requirements.txt": """mlflow==2.14.3
pandas==2.2.2
scikit-learn==1.5.1
pyyaml==6.0.2
""",
        "notebooks/README.md": f"# {model_id} notebooks\n\nKeep EDA and experiment notebooks here.\n",
        f"src/{package_name}/__init__.py": "",
        f"src/{package_name}/workflow.py": """from __future__ import annotations

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

REQUEST_TO_TRAINING_COLUMNS = {
    "feature_1": "feature_1",
    "feature_2": "feature_2",
    "feature_3": "feature_3",
    "feature_4": "feature_4",
    "feature_5": "feature_5",
}


def load_dataset(random_state: int = 42):
    X, y = make_classification(
        n_samples=1000,
        n_features=5,
        n_informative=4,
        n_redundant=0,
        random_state=random_state,
    )
    frame = pd.DataFrame(X, columns=list(REQUEST_TO_TRAINING_COLUMNS.values()))
    return train_test_split(frame, y, test_size=0.2, random_state=random_state, stratify=y)


def build_pipeline(random_state: int = 42):
    return Pipeline(
        steps=[
            ("model", RandomForestClassifier(n_estimators=200, random_state=random_state)),
        ]
    )
""",
        "train.py": f"""from __future__ import annotations

from pathlib import Path
import os
import sys

import mlflow
import mlflow.sklearn
import yaml
from sklearn.metrics import accuracy_score, f1_score

MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIR / "src"))

from {package_name}.workflow import build_pipeline, load_dataset


def _load_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {{}}
    if not isinstance(data, dict):
        raise ValueError(f"Invalid yaml object in {{path}}")
    return data


def _as_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.lower() in {{"1", "true", "yes", "y"}}


def main() -> None:
    cfg = _load_yaml(MODEL_DIR / "config.yaml")
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", str(cfg.get("experiment_name", "{model_name}")))
    model_name = str(cfg.get("model_name") or MODEL_DIR.name)
    register_model = _as_bool("MLFLOW_REGISTER_MODEL", default=False)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    x_train, x_test, y_train, y_test = load_dataset()
    model = build_pipeline()

    with mlflow.start_run(run_name=f"train-{{MODEL_DIR.name}}"):
        model.fit(x_train, y_train)
        preds = model.predict(x_test)

        acc = float(accuracy_score(y_test, preds))
        f1 = float(f1_score(y_test, preds, average="macro"))

        mlflow.log_metrics({{"accuracy": acc, "f1_macro": f1}})
        mlflow.log_param("model_id", MODEL_DIR.name)

        registered_name = model_name if register_model else None
        logged = mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=registered_name,
            input_example=x_train.head(3),
        )

        print(
            {{
                "accuracy": acc,
                "f1_macro": f1,
                "run_id": mlflow.active_run().info.run_id,
                "model_name": model_name if register_model else None,
                "model_version": logged.registered_model_version,
            }}
        )


if __name__ == "__main__":
    main()
""",
        "evaluate.py": f"""from __future__ import annotations

from pathlib import Path
import os
import sys

import mlflow
import yaml
from sklearn.metrics import accuracy_score, f1_score

MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIR / "src"))

from {package_name}.workflow import load_dataset


def _load_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {{}}
    if not isinstance(data, dict):
        raise ValueError(f"Invalid yaml object in {{path}}")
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
        return f"models:/{{model_name}}/{{model_version}}"
    stage = os.getenv("MLFLOW_MODEL_STAGE", default_stage)
    return f"models:/{{model_name}}/{{stage}}"


def main() -> None:
    cfg = _load_yaml(MODEL_DIR / "config.yaml")
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    model_name = str(cfg.get("model_name") or MODEL_DIR.name)
    default_stage = str(cfg.get("default_stage", "Production"))
    model_uri = _resolve_model_uri(model_name=model_name, default_stage=default_stage)

    mlflow.set_tracking_uri(tracking_uri)
    model = mlflow.pyfunc.load_model(model_uri)

    _, x_test, _, y_test = load_dataset()
    preds = model.predict(x_test)
    acc = float(accuracy_score(y_test, preds))
    f1 = float(f1_score(y_test, preds, average="macro"))

    min_acc = _as_float("MIN_ACCURACY_THRESHOLD", 0.75)
    min_f1 = _as_float("MIN_F1_THRESHOLD", 0.75)
    passed = acc >= min_acc and f1 >= min_f1

    print(
        {{
            "model_uri": model_uri,
            "accuracy": acc,
            "f1_macro": f1,
            "thresholds": {{"min_accuracy": min_acc, "min_f1_macro": min_f1}},
            "passed": passed,
        }}
    )
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
""",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Scaffold a new model project under models/<model_id>.")
    parser.add_argument("model_id", help="Model identifier (e.g. credit-risk, churn-v2)")
    parser.add_argument("--model-name", default=None, help="MLflow registered model name (default: model_id)")
    parser.add_argument("--owner", default="ds-team", help="Owner tag written to metadata.yaml")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files")
    args = parser.parse_args()

    model_id = args.model_id.strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", model_id):
        raise SystemExit("model_id must match: [a-z0-9][a-z0-9-]*")

    model_name = (args.model_name or model_id).strip()
    package_name = model_id.replace("-", "_")
    dataset_uri_env = _dataset_uri_env_name(model_id)
    model_dir = MODELS_DIR / model_id

    if model_dir.exists() and not args.force:
        raise SystemExit(
            f"Model directory already exists: {model_dir}. "
            "Use --force to overwrite existing files."
        )

    templates = _templates(
        model_id=model_id,
        package_name=package_name,
        model_name=model_name,
        dataset_uri_env=dataset_uri_env,
        owner=args.owner.strip(),
    )
    for rel, content in templates.items():
        _write(model_dir / rel, content, force=args.force)

    print(
        {
            "status": "created",
            "model_id": model_id,
            "model_dir": str(model_dir),
            "dataset_uri_env": dataset_uri_env,
            "next_steps": [
                f"Set {dataset_uri_env} in Bitbucket variables (or MODEL_DATASET_URI)",
                f"Update {model_dir / 'config.yaml'} request_fields and training_data",
                "Commit and open PR",
            ],
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
