import argparse

import mlflow
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from ml_pipeline.common.config import get_settings


def evaluate(
    model_stage: str | None = None,
    model_version: str | None = None,
    min_accuracy: float | None = None,
    min_f1_macro: float | None = None,
):
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    if model_version:
        model_uri = f"models:/{settings.mlflow_model_name}/{model_version}"
    else:
        stage = model_stage or settings.mlflow_model_stage
        model_uri = f"models:/{settings.mlflow_model_name}/{stage}"

    model = mlflow.pyfunc.load_model(model_uri)

    data = load_iris(as_frame=True)
    X = data.data
    y = data.target

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")

    acc_threshold = (
        min_accuracy if min_accuracy is not None else settings.min_accuracy_threshold
    )
    f1_threshold = min_f1_macro if min_f1_macro is not None else settings.min_f1_threshold
    passed = acc >= acc_threshold and f1 >= f1_threshold

    return {
        "accuracy": acc,
        "f1_macro": f1,
        "model_uri": model_uri,
        "passed": passed,
        "thresholds": {
            "min_accuracy": acc_threshold,
            "min_f1_macro": f1_threshold,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-stage", default=None)
    parser.add_argument("--model-version", default=None)
    args = parser.parse_args()

    print(evaluate(model_stage=args.model_stage, model_version=args.model_version))


if __name__ == "__main__":
    main()
