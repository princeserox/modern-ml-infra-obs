from pathlib import Path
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

        return {
            "accuracy": acc,
            "f1_macro": f1,
            "run_id": mlflow.active_run().info.run_id,
            "model_name": settings.mlflow_model_name if register_name else None,
            "model_version": logged_model.registered_model_version,
            "dataset_lineage": lineage or None,
        }


if __name__ == "__main__":
    result = train()
    print(result)
