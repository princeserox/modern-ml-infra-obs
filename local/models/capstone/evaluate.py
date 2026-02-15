from __future__ import annotations

import argparse
from pathlib import Path
import os
import sys

import mlflow
import mlflow.sklearn
import numpy as np
from mlflow.tracking import MlflowClient
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
MODEL_SRC_DIR = ROOT / "models" / "capstone" / "src"
if str(MODEL_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_SRC_DIR))

from capstone_model.workflow import FEATURE_COLUMNS, load_training_frame


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def _predict_proba_like(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    if hasattr(model, "decision_function"):
        return _sigmoid(np.asarray(model.decision_function(X), dtype=float))
    return np.asarray(model.predict(X), dtype=float)


def _resolve_model_uri_and_version(
    client: MlflowClient,
    model_name: str,
    model_version: str | None,
    model_stage: str | None,
) -> tuple[str, str | None]:
    if model_version:
        return f"models:/{model_name}/{model_version}", model_version

    stage = model_stage or "Production"
    latest = client.get_latest_versions(model_name, stages=[stage])
    if not latest:
        return f"models:/{model_name}/{stage}", None
    resolved = str(latest[0].version)
    return f"models:/{model_name}/{stage}", resolved


def evaluate(
    random_state: int = 42,
    model_name: str = "capstone-model",
    model_version: str | None = None,
    model_stage: str | None = None,
    tracking_uri: str | None = None,
):
    tracking_uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", "file:/tmp/mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    X, y, _ = load_training_frame(model_id="capstone", random_state=random_state)
    X = X[FEATURE_COLUMNS].copy()
    y = y.astype(int)

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y,
    )

    model_uri, resolved_version = _resolve_model_uri_and_version(
        client=client,
        model_name=model_name,
        model_version=model_version,
        model_stage=model_stage,
    )

    threshold = 0.5
    if resolved_version:
        mv = client.get_model_version(name=model_name, version=resolved_version)
        if mv.tags and mv.tags.get("threshold"):
            try:
                threshold = float(mv.tags["threshold"])
            except ValueError:
                threshold = 0.5

    model = mlflow.sklearn.load_model(model_uri)
    proba = _predict_proba_like(model, X_test)
    preds = (proba >= threshold).astype(int)

    return {
        "accuracy": float(accuracy_score(y_test, preds)),
        "f1_macro": float(f1_score(y_test, preds, average="macro", zero_division=0)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "average_precision": float(average_precision_score(y_test, proba)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "threshold": float(threshold),
        "resolved_version": resolved_version,
        "model_uri": model_uri,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="capstone-model")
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
