from __future__ import annotations

import os
from pathlib import Path
import sys

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
import yaml

MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIR / "src"))

from credit_card_fraud_model.workflow import load_creditcard_dataset  # noqa: E402


def _load_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Invalid yaml object in {path}")
    return data


def _as_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "y"}


def _as_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _latest_version(client: MlflowClient, model_name: str) -> str | None:
    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        return None
    latest = max(versions, key=lambda x: int(x.version))
    return str(latest.version)


def main() -> None:
    cfg = _load_yaml(MODEL_DIR / "config.yaml")
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    model_name = str(cfg.get("model_name") or MODEL_DIR.name)
    default_stage = str(cfg.get("default_stage", "Production"))

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    explicit_version = os.getenv("MLFLOW_MODEL_VERSION")
    evaluate_latest = _as_bool("EVALUATE_LATEST_REGISTERED", default=True)

    resolved_version: str | None = None
    if explicit_version:
        resolved_version = explicit_version
    elif evaluate_latest:
        resolved_version = _latest_version(client=client, model_name=model_name)

    if resolved_version:
        model_uri = f"models:/{model_name}/{resolved_version}"
    else:
        stage = os.getenv("MLFLOW_MODEL_STAGE", default_stage)
        model_uri = f"models:/{model_name}/{stage}"

    skip_if_missing = _as_bool("SKIP_REGISTRY_EVALUATE_IF_MISSING", default=False)
    if resolved_version is None and evaluate_latest and skip_if_missing:
        # First PRs may not have any registered version yet.
        candidate_versions = client.search_model_versions(f"name='{model_name}'")
        if not candidate_versions:
            print(
                {
                    "model_uri": model_uri,
                    "passed": True,
                    "skipped": True,
                    "reason": "no registered model version found yet",
                }
            )
            return

    model = mlflow.sklearn.load_model(model_uri)

    X, y, dataset_uri = load_creditcard_dataset()
    _, X_val, _, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    y_pred = model.predict(X_val)
    if hasattr(model, "predict_proba"):
        y_scores = model.predict_proba(X_val)[:, 1]
    else:
        y_scores = y_pred

    auprc = float(average_precision_score(y_val, y_scores))
    rocauc = float(roc_auc_score(y_val, y_scores))
    f1 = float(f1_score(y_val, y_pred))
    precision = float(precision_score(y_val, y_pred, zero_division=0))
    recall = float(recall_score(y_val, y_pred, zero_division=0))

    min_auprc = _as_float("MIN_AUPRC_THRESHOLD", 0.80)
    min_rocauc = _as_float("MIN_ROCAUC_THRESHOLD", 0.95)
    passed = auprc >= min_auprc and rocauc >= min_rocauc

    result = {
        "model_uri": model_uri,
        "resolved_version": resolved_version,
        "dataset_uri": dataset_uri,
        "metrics": {
            "auprc": auprc,
            "rocauc": rocauc,
            "f1": f1,
            "precision": precision,
            "recall": recall,
        },
        "thresholds": {
            "min_auprc": min_auprc,
            "min_rocauc": min_rocauc,
        },
        "passed": passed,
        "promotion_policy": "manual_via_mlflow_ui",
    }
    print(result)

    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
