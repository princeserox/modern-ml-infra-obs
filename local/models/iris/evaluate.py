from __future__ import annotations

import argparse
from pathlib import Path
import os
import sys

import mlflow
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
MODEL_SRC_DIR = ROOT / "models" / "iris" / "src"
if str(MODEL_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_SRC_DIR))

from iris_model.workflow import build_pipeline, load_dataset


def _resolve_model_uri(model_name: str, model_version: str | None, model_stage: str | None) -> str:
    if model_version:
        return f"models:/{model_name}/{model_version}"
    stage = model_stage or "Production"
    return f"models:/{model_name}/{stage}"


def evaluate(
    random_state: int = 42,
    n_estimators: int = 200,
    model_name: str = "iris-model",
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
        model = build_pipeline(random_state=random_state, n_estimators=n_estimators)
        model.fit(X_train, y_train)

    preds = model.predict(X_test)

    return {
        "accuracy": accuracy_score(y_test, preds),
        "f1_macro": f1_score(y_test, preds, average="macro"),
        "model_uri": model_uri,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="iris-model")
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
