#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"


def _write(path: Path, content: str, force: bool) -> None:
    if path.exists() and not force:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _model_templates(model_id: str, package_name: str, model_name: str) -> dict[str, str]:
    return {
        "metadata.yaml": f"""model_id: {model_id}
owner: ds-team
entrypoints:
  train: models/{model_id}/train.py
  evaluate: models/{model_id}/evaluate.py
contract:
  raw_input_schema_endpoint: /models/{model_id}/parameters
  prediction_endpoint: /predict/{model_id}
""",
        "config.yaml": f"""model_name: {model_name}
default_stage: Production
quality_gates:
  min_accuracy: 0.75
  min_f1_macro: 0.75
features:
  request_fields:
    - feature_1
    - feature_2
    - feature_3
    - feature_4
    - feature_5
training_data:
  dataset_name: {model_id}-training
  version: latest
  target_column: target
  file_format: csv
  test_size: 0.20
""",
        "requirements.txt": """# Model-specific dependencies for train/evaluate runtime.
# Keep this minimal; shared platform deps are already in requirements/common.txt
""",
        "notebooks/README.md": f"# {model_id} notebooks\n\nPlace EDA and experiment notebooks here.\n",
        f"src/{package_name}/__init__.py": "",
        f"src/{package_name}/workflow.py": """from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


REQUEST_TO_TRAINING_COLUMNS = {
    "feature_1": "feature_1",
    "feature_2": "feature_2",
    "feature_3": "feature_3",
    "feature_4": "feature_4",
    "feature_5": "feature_5",
}


def load_dataset(random_state: int = 42):
    X, y = make_classification(
        n_samples=600,
        n_features=5,
        n_informative=4,
        n_redundant=0,
        n_clusters_per_class=1,
        random_state=random_state,
    )
    frame = pd.DataFrame(X, columns=list(REQUEST_TO_TRAINING_COLUMNS.values()))
    return train_test_split(frame, y, test_size=0.2, random_state=random_state, stratify=y)


def build_pipeline(random_state: int = 42) -> Pipeline:
    numeric_features = list(REQUEST_TO_TRAINING_COLUMNS.values())
    preprocess = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("model", LogisticRegression(max_iter=500, random_state=random_state)),
        ]
    )
""",
        "train.py": f"""from __future__ import annotations

from pathlib import Path
import os
import sys

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.metrics import accuracy_score, f1_score

from ml_pipeline.data_contract.loader import load_training_split_for_model

ROOT = Path(__file__).resolve().parents[2]
MODEL_SRC_DIR = ROOT / "models" / "{model_id}" / "src"
if str(MODEL_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_SRC_DIR))

from {package_name}.workflow import build_pipeline, load_dataset


def _as_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    value = str(default if raw is None else raw).lower()
    return value in {{"1", "true", "yes", "y"}}


def train(random_state: int = 42):
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "file:/tmp/mlruns")
    model_name = os.environ.get("{model_id.upper()}_MLFLOW_MODEL_NAME", "{model_name}")
    register = _as_bool("MLFLOW_REGISTER_MODEL", False)
    promote = _as_bool("MLFLOW_PROMOTE_TO_PRODUCTION", False)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("{model_id}-baseline")

    lineage = {{}}
    contract_split = load_training_split_for_model(model_id="{model_id}", random_state=random_state)
    if contract_split is not None:
        (X_train, X_test, y_train, y_test), lineage = contract_split
    else:
        X_train, X_test, y_train, y_test = load_dataset(random_state=random_state)
    model = build_pipeline(random_state=random_state)

    with mlflow.start_run(run_name="train-{model_id}"):
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="macro")
        mlflow.log_metrics({{"accuracy": acc, "f1_macro": f1}})
        if lineage:
            mlflow.log_params(lineage)
            for k, v in lineage.items():
                mlflow.set_tag(k, v)

        register_name = model_name if register else None
        logged = mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=register_name,
            input_example=X_train.head(3),
        )

        if register and promote and logged.registered_model_version:
            client = MlflowClient(tracking_uri=tracking_uri)
            client.transition_model_version_stage(
                name=model_name,
                version=logged.registered_model_version,
                stage="Production",
                archive_existing_versions=True,
            )

        return {{
            "accuracy": acc,
            "f1_macro": f1,
            "run_id": mlflow.active_run().info.run_id,
            "model_name": model_name if register else None,
            "model_version": logged.registered_model_version,
        }}


if __name__ == "__main__":
    print(train())
""",
        "evaluate.py": f"""from __future__ import annotations

import argparse
from pathlib import Path
import os
import sys

import mlflow
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
MODEL_SRC_DIR = ROOT / "models" / "{model_id}" / "src"
if str(MODEL_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_SRC_DIR))

from {package_name}.workflow import build_pipeline, load_dataset


def _resolve_model_uri(model_name: str, model_version: str | None, model_stage: str | None) -> str:
    if model_version:
        return f"models:/{{model_name}}/{{model_version}}"
    stage = model_stage or "Production"
    return f"models:/{{model_name}}/{{stage}}"


def evaluate(
    random_state: int = 42,
    model_name: str = "{model_name}",
    model_version: str | None = None,
    model_stage: str | None = None,
    tracking_uri: str | None = None,
):
    X_train, X_test, y_train, y_test = load_dataset(random_state=random_state)

    if model_version or model_stage:
        mlflow.set_tracking_uri(tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", "file:/tmp/mlruns"))
        model_uri = _resolve_model_uri(
            model_name=model_name,
            model_version=model_version,
            model_stage=model_stage,
        )
        model = mlflow.pyfunc.load_model(model_uri)
    else:
        model_uri = "offline"
        model = build_pipeline(random_state=random_state)
        model.fit(X_train, y_train)

    preds = model.predict(X_test)

    return {{
        "accuracy": accuracy_score(y_test, preds),
        "f1_macro": f1_score(y_test, preds, average="macro"),
        "model_uri": model_uri,
    }}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="{model_name}")
    parser.add_argument("--model-version", default=None)
    parser.add_argument("--model-stage", default=None)
    parser.add_argument("--tracking-uri", default=None)
    args = parser.parse_args()
    print(
        evaluate(
            model_name=args.model_name,
            model_version=args.model_version,
            model_stage=args.model_stage,
            tracking_uri=args.tracking_uri,
        )
    )


if __name__ == "__main__":
    main()
""",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Scaffold a new model project under models/<model_id>.")
    parser.add_argument("model_id", help="Model identifier (e.g. fraud, credit-risk)")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files.")
    args = parser.parse_args()

    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.model_id):
        raise SystemExit("model_id must match [a-z0-9][a-z0-9_-]*")

    model_id = args.model_id
    package_name = f"{model_id.replace('-', '_')}_model"
    model_name = f"{model_id}-model"
    target_dir = MODELS_DIR / model_id

    templates = _model_templates(model_id=model_id, package_name=package_name, model_name=model_name)
    for rel, content in templates.items():
        _write(target_dir / rel, content, force=args.force)

    print(f"Scaffolded model project at {target_dir}")
    print("Next steps:")
    print("1) Update workflow.py feature logic and dataset loader.")
    print("2) Ensure config.yaml request_fields match REQUEST_TO_TRAINING_COLUMNS.")
    print("3) Commit; serving auto-discovers model contracts and CI runs train/evaluate checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
