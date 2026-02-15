from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import platform
import tempfile
import sys

import mlflow
import mlflow.sklearn
from sklearn.metrics import accuracy_score, f1_score

from ml_pipeline.common.config import get_settings
from ml_pipeline.data_contract.loader import load_training_split_for_model

# Allow model-package code under models/<model_id>/src to be imported in all runtimes.
ROOT = Path(__file__).resolve().parents[3]
IRIS_MODEL_SRC = ROOT / "models" / "iris" / "src"
if IRIS_MODEL_SRC.exists():
    sys.path.insert(0, str(IRIS_MODEL_SRC))

from iris_model.workflow import build_pipeline, load_dataset, save_confusion_matrix_plot


def _sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def train(random_state: int = 42, n_estimators: int = 200):
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    lineage: dict[str, str] = {}
    contract_split = load_training_split_for_model(model_id="iris", random_state=random_state)
    if contract_split is not None:
        (X_train, X_test, y_train, y_test), lineage = contract_split
    else:
        X_train, X_test, y_train, y_test = load_dataset(random_state=random_state)
    model = build_pipeline(random_state=random_state, n_estimators=n_estimators)

    with mlflow.start_run(run_name="train-iris"):
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="macro")

        mlflow.log_params(
            {
                "random_state": random_state,
                "n_estimators": n_estimators,
                "model": "Pipeline(RandomForestClassifier)",
                "preprocess": "SimpleImputer+StandardScaler",
                "feature_selector": "SelectKBest(f_classif)",
            }
        )
        mlflow.log_metrics({"accuracy": acc, "f1_macro": f1})
        if lineage:
            mlflow.log_params(lineage)
            for k, v in lineage.items():
                mlflow.set_tag(k, v)
        with tempfile.TemporaryDirectory() as tmpdir:
            cm_path = save_confusion_matrix_plot(y_test, preds, Path(tmpdir))
            mlflow.log_artifact(str(cm_path), artifact_path="plots")

        register_name = settings.mlflow_model_name if settings.mlflow_register_model else None
        logged_model = mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=register_name,
            input_example=X_train.head(3),
        )
        run_id = mlflow.active_run().info.run_id
        model_name = settings.mlflow_model_name if register_name else None
        model_version = logged_model.registered_model_version

        model_root = ROOT / "models" / "iris"
        manifest_payload = {
            "run_id": run_id,
            "model_name": model_name,
            "model_version": model_version,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "runtime": {
                "runner_image": os.getenv("RUNNER_IMAGE"),
                "runner_type": os.getenv("RUNNER_TYPE"),
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "app_env": settings.app_env,
            },
            "dataset": {
                "rows_train": int(len(X_train)),
                "rows_test": int(len(X_test)),
                "feature_count": int(X_train.shape[1]),
                "feature_columns": [str(c) for c in X_train.columns],
                "lineage": lineage or None,
            },
            "training": {
                "random_state": random_state,
                "n_estimators": n_estimators,
                "accuracy": float(acc),
                "f1_macro": float(f1),
            },
            "artifacts": {
                "model_artifact_path": "model",
                "confusion_matrix_artifact_path": "plots",
            },
            "code_hashes_sha256": {
                "models/iris/config.yaml": _sha256_file(model_root / "config.yaml"),
                "models/iris/metadata.yaml": _sha256_file(model_root / "metadata.yaml"),
                "models/iris/requirements.txt": _sha256_file(model_root / "requirements.txt"),
                "models/iris/train.py": _sha256_file(model_root / "train.py"),
                "models/iris/src/iris_model/workflow.py": _sha256_file(
                    model_root / "src" / "iris_model" / "workflow.py"
                ),
                "src/ml_pipeline/training/run.py": _sha256_file(
                    ROOT / "src" / "ml_pipeline" / "training" / "run.py"
                ),
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path = Path(tmpdir) / "iris_run_manifest.json"
            manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(manifest_path), artifact_path="reports")

        return {
            "accuracy": acc,
            "f1_macro": f1,
            "run_id": run_id,
            "model_name": model_name,
            "model_version": model_version,
            "dataset_lineage": lineage or None,
            "run_manifest_path": "reports/iris_run_manifest.json",
        }


if __name__ == "__main__":
    result = train()
    print(result)
