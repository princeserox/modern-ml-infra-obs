from __future__ import annotations

from pathlib import Path
import sys
import os

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.metrics import accuracy_score, f1_score

from ml_pipeline.data_contract.loader import load_training_split_for_model

ROOT = Path(__file__).resolve().parents[2]
MODEL_SRC_DIR = ROOT / "models" / "churn" / "src"
if str(MODEL_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_SRC_DIR))

from churn_model.workflow import build_pipeline, load_dataset


def _as_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    value = str(default if raw is None else raw).lower()
    return value in {"1", "true", "yes", "y"}


def train(random_state: int = 42):
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "file:/tmp/mlruns")
    model_name = os.environ.get("CHURN_MLFLOW_MODEL_NAME", "churn-model")
    register = _as_bool("MLFLOW_REGISTER_MODEL", False)
    promote = _as_bool("MLFLOW_PROMOTE_TO_PRODUCTION", False)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("churn-baseline")

    lineage: dict[str, str] = {}
    contract_split = load_training_split_for_model(model_id="churn", random_state=random_state)
    if contract_split is not None:
        (X_train, X_test, y_train, y_test), lineage = contract_split
    else:
        X_train, X_test, y_train, y_test = load_dataset(random_state=random_state)
    model = build_pipeline(random_state=random_state)

    with mlflow.start_run(run_name="train-churn"):
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="macro")

        mlflow.log_params(
            {
                "random_state": random_state,
                "model": "Pipeline(LogisticRegression)",
                "preprocess": "SimpleImputer+StandardScaler",
            }
        )
        mlflow.log_metrics({"accuracy": acc, "f1_macro": f1})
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

        return {
            "accuracy": acc,
            "f1_macro": f1,
            "run_id": mlflow.active_run().info.run_id,
            "model_name": model_name if register else None,
            "model_version": logged.registered_model_version,
            "dataset_lineage": lineage or None,
        }


if __name__ == "__main__":
    print(train())
