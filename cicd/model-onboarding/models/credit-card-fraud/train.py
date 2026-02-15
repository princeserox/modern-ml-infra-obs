from __future__ import annotations

from dataclasses import asdict
import os
from pathlib import Path
import sys

import matplotlib
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIR / "src"))

from credit_card_fraud_model.workflow import (  # noqa: E402
    ThresholdedCalibratedModel,
    build_pipelines,
    fit_calibrated_best,
    load_creditcard_dataset,
    pick_best_strategy,
)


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


def _log_evaluation_artifacts(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray, threshold: float) -> None:
    precision_curve, recall_curve, pr_thresholds = precision_recall_curve(y_true, y_score)
    fpr_curve, tpr_curve, roc_thresholds = roc_curve(y_true, y_score)

    sweep_thresholds = np.linspace(0.05, 0.95, 19)
    sweep_f1 = [
        float(f1_score(y_true, (y_score >= thr).astype(int), zero_division=0))
        for thr in sweep_thresholds
    ]
    cm = confusion_matrix(y_true, y_pred)

    mlflow.log_dict(
        {
            "pr_curve": {
                "precision": [float(v) for v in precision_curve.tolist()],
                "recall": [float(v) for v in recall_curve.tolist()],
                "thresholds": [float(v) for v in pr_thresholds.tolist()],
            },
            "roc_curve": {
                "fpr": [float(v) for v in fpr_curve.tolist()],
                "tpr": [float(v) for v in tpr_curve.tolist()],
                "thresholds": [float(v) for v in roc_thresholds.tolist()],
            },
            "threshold_sweep": {
                "thresholds": [float(v) for v in sweep_thresholds.tolist()],
                "f1": sweep_f1,
                "selected_threshold": float(threshold),
            },
            "confusion_matrix": cm.astype(int).tolist(),
        },
        artifact_file="reports/validation_curves.json",
    )

    fig_pr, ax_pr = plt.subplots(figsize=(6, 4))
    ax_pr.plot(recall_curve, precision_curve, color="#16a34a", linewidth=2)
    ax_pr.set_title("Validation Precision-Recall")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.grid(alpha=0.2)
    mlflow.log_figure(fig_pr, "reports/figures/validation_pr_curve.png")
    plt.close(fig_pr)

    fig_roc, ax_roc = plt.subplots(figsize=(6, 4))
    ax_roc.plot(fpr_curve, tpr_curve, color="#2563eb", linewidth=2)
    ax_roc.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", linewidth=1)
    ax_roc.set_title("Validation ROC")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.grid(alpha=0.2)
    mlflow.log_figure(fig_roc, "reports/figures/validation_roc_curve.png")
    plt.close(fig_roc)

    fig_thr, ax_thr = plt.subplots(figsize=(6, 4))
    ax_thr.plot(sweep_thresholds, sweep_f1, color="#d97706", linewidth=2)
    ax_thr.axvline(float(threshold), color="#991b1b", linestyle="--", linewidth=1)
    ax_thr.set_title("Validation Threshold Sweep (F1)")
    ax_thr.set_xlabel("Threshold")
    ax_thr.set_ylabel("F1")
    ax_thr.grid(alpha=0.2)
    mlflow.log_figure(fig_thr, "reports/figures/validation_threshold_sweep.png")
    plt.close(fig_thr)

    fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
    im = ax_cm.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
    ax_cm.set_title("Validation Confusion Matrix")
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax_cm.text(j, i, str(int(cm[i, j])), ha="center", va="center", color="black")
    mlflow.log_figure(fig_cm, "reports/figures/validation_confusion_matrix.png")
    plt.close(fig_cm)


def main() -> None:
    cfg = _load_yaml(MODEL_DIR / "config.yaml")
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", str(cfg.get("experiment_name", "credit-card-fraud")))
    model_name = str(cfg.get("model_name") or MODEL_DIR.name)
    register_model = _as_bool("MLFLOW_REGISTER_MODEL", default=False)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    X, y, dataset_uri = load_creditcard_dataset()

    winner_name, winner_strategy, winner_cv, strategy_results = pick_best_strategy(X=X, y=y, random_state=42)
    pipelines = build_pipelines(random_state=42)
    calibrated, threshold = fit_calibrated_best(
        pipeline=pipelines[winner_name],
        X=X,
        y=y,
        sampling=winner_strategy,
    )
    wrapped_model = ThresholdedCalibratedModel(model=calibrated, threshold=threshold)

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )
    y_val_proba = wrapped_model.predict_proba(X_val)[:, 1]
    y_val_pred = wrapped_model.predict(X_val)

    validation_auprc = float(average_precision_score(y_val, y_val_proba))
    validation_rocauc = float(roc_auc_score(y_val, y_val_proba))
    validation_f1 = float(f1_score(y_val, y_val_pred))
    validation_precision = float(precision_score(y_val, y_val_pred, zero_division=0))
    validation_recall = float(recall_score(y_val, y_val_pred, zero_division=0))

    with mlflow.start_run(run_name=f"train-{MODEL_DIR.name}"):
        mlflow.log_params(
            {
                "model_id": MODEL_DIR.name,
                "best_model": winner_name,
                "sampling_strategy": winner_strategy,
                "threshold": threshold,
                "dataset_uri": dataset_uri,
                "num_rows": int(X.shape[0]),
                "num_features": int(X.shape[1]),
            }
        )

        mlflow.log_metrics(
            {
                "cv_auprc_mean": winner_cv.auprc_mean,
                "cv_auprc_std": winner_cv.auprc_std,
                "cv_rocauc_mean": winner_cv.rocauc_mean,
                "cv_rocauc_std": winner_cv.rocauc_std,
                "validation_auprc": validation_auprc,
                "validation_rocauc": validation_rocauc,
                "validation_f1": validation_f1,
                "validation_precision": validation_precision,
                "validation_recall": validation_recall,
            }
        )
        _log_evaluation_artifacts(
            y_true=y_val.to_numpy(),
            y_pred=np.asarray(y_val_pred).astype(int),
            y_score=np.asarray(y_val_proba).astype(float),
            threshold=float(threshold),
        )

        # Persist full CV table as tags for quick traceability.
        for model_key, cv in strategy_results.items():
            mlflow.set_tag(
                f"cv_summary.{model_key}",
                f"auprc={cv.auprc_mean:.6f}|rocauc={cv.rocauc_mean:.6f}",
            )

        registered_name = model_name if register_model else None
        logged = mlflow.sklearn.log_model(
            sk_model=wrapped_model,
            artifact_path="model",
            registered_model_name=registered_name,
            input_example=X_train.head(3),
        )

        result = {
            "dataset": "creditcard_fraud",
            "best_model": winner_name,
            "winning_strategy": winner_strategy,
            "cv": asdict(winner_cv),
            "threshold": threshold,
            "validation": {
                "auprc": validation_auprc,
                "rocauc": validation_rocauc,
                "f1": validation_f1,
                "precision": validation_precision,
                "recall": validation_recall,
            },
            "run_id": mlflow.active_run().info.run_id,
            "model_name": model_name if register_model else None,
            "model_version": logged.registered_model_version,
        }
        print(result)


if __name__ == "__main__":
    main()
