from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import html
import hashlib
import json
import os
import platform
import sys

import matplotlib
import mlflow
import mlflow.sklearn
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from mlflow.tracking import MlflowClient
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
MODEL_SRC_DIR = ROOT / "models" / "capstone" / "src"
if str(MODEL_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_SRC_DIR))

from capstone_model.workflow import FEATURE_COLUMNS, load_training_frame


@dataclass
class CVResult:
    auprc_mean: float
    auprc_std: float
    rocauc_mean: float
    rocauc_std: float


def _sha256_file(path: Path) -> str:
    if not path.is_file():
        return "missing"
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _as_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    value = str(default if raw is None else raw).lower()
    return value in {"1", "true", "yes", "y"}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def _predict_proba_like(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    if hasattr(model, "decision_function"):
        return _sigmoid(np.asarray(model.decision_function(X), dtype=float))
    return np.asarray(model.predict(X), dtype=float)


def _undersample(X, y, neg_pos_ratio: int = 5, random_state: int = 42):
    rng = np.random.default_rng(random_state)
    y_values = np.asarray(y)
    pos_idx = np.where(y_values == 1)[0]
    neg_idx = np.where(y_values == 0)[0]
    n_neg = min(len(neg_idx), neg_pos_ratio * max(1, len(pos_idx)))
    if n_neg < len(neg_idx):
        neg_idx = rng.choice(neg_idx, size=n_neg, replace=False)
    keep = np.concatenate([pos_idx, neg_idx])
    return X.iloc[keep], y.iloc[keep]


def _stratified_cap(X, y, max_rows: int, random_state: int) -> tuple:
    if max_rows <= 0 or len(X) <= max_rows:
        return X, y
    y_values = np.asarray(y).astype(int)
    pos_idx = np.where(y_values == 1)[0]
    neg_idx = np.where(y_values == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        keep = np.random.default_rng(random_state).choice(len(X), size=max_rows, replace=False)
        return X.iloc[keep], y.iloc[keep]

    rng = np.random.default_rng(random_state)
    pos_rate = len(pos_idx) / len(y_values)
    n_pos = max(1, int(round(max_rows * pos_rate)))
    n_neg = max_rows - n_pos
    n_pos = min(n_pos, len(pos_idx))
    n_neg = min(n_neg, len(neg_idx))
    if n_pos + n_neg < max_rows:
        remaining = max_rows - (n_pos + n_neg)
        extra_neg = min(remaining, len(neg_idx) - n_neg)
        n_neg += extra_neg
        remaining -= extra_neg
        if remaining > 0:
            n_pos += min(remaining, len(pos_idx) - n_pos)

    keep_pos = rng.choice(pos_idx, size=n_pos, replace=False)
    keep_neg = rng.choice(neg_idx, size=n_neg, replace=False)
    keep = np.concatenate([keep_pos, keep_neg])
    rng.shuffle(keep)
    return X.iloc[keep], y.iloc[keep]


def _build_candidates(X_train, y_train, random_state: int = 42):
    lr = Pipeline(
        [("scaler", StandardScaler()), ("lr", LogisticRegression(max_iter=1000, class_weight="balanced"))]
    )
    svm = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svm",
                LinearSVC(
                    dual="auto",
                    max_iter=2500,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )
    rf = RandomForestClassifier(
        n_estimators=350,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )

    # Notebook-inspired HGB tuning
    hgb_base = HistGradientBoostingClassifier(random_state=random_state)
    hgb_search = RandomizedSearchCV(
        estimator=hgb_base,
        param_distributions={
            "learning_rate": loguniform(1e-3, 1e-1),
            "max_depth": randint(2, 10),
            "max_leaf_nodes": randint(16, 128),
        },
        n_iter=8,
        scoring="average_precision",
        cv=3,
        random_state=random_state,
        n_jobs=-1,
        refit=True,
    )
    hgb_search.fit(X_train, y_train)
    hgb = hgb_search.best_estimator_

    mlp = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    early_stopping=True,
                    n_iter_no_change=5,
                    max_iter=200,
                    random_state=random_state,
                ),
            ),
        ]
    )

    return {
        "lr_balanced": lr,
        "linear_svm": svm,
        "random_forest": rf,
        "hgb": hgb,
        "mlp": mlp,
    }, hgb_search.best_params_, float(hgb_search.best_score_)


def _evaluate_cv(estimator, X, y, sampling: str, random_state: int = 42) -> CVResult:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    ap_scores: list[float] = []
    roc_scores: list[float] = []

    for fold_id, (tr, va) in enumerate(skf.split(X, y), start=1):
        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        X_va, y_va = X.iloc[va], y.iloc[va]

        if sampling == "undersample":
            X_fit, y_fit = _undersample(X_tr, y_tr, random_state=random_state + fold_id)
            model = clone(estimator)
            model.fit(X_fit, y_fit)
        elif sampling == "smote":
            model = ImbPipeline(
                steps=[
                    ("smote", SMOTE(random_state=random_state + fold_id)),
                    ("clf", clone(estimator)),
                ]
            )
            model.fit(X_tr, y_tr)
        else:
            model = clone(estimator)
            model.fit(X_tr, y_tr)

        proba = _predict_proba_like(model, X_va)
        ap_scores.append(float(average_precision_score(y_va, proba)))
        roc_scores.append(float(roc_auc_score(y_va, proba)))

    return CVResult(
        auprc_mean=float(np.mean(ap_scores)),
        auprc_std=float(np.std(ap_scores)),
        rocauc_mean=float(np.mean(roc_scores)),
        rocauc_std=float(np.std(roc_scores)),
    )


def _optimal_threshold(y_true, proba: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    if thresholds.size == 0:
        return 0.5
    f1 = (2 * precision[:-1] * recall[:-1]) / np.clip(precision[:-1] + recall[:-1], 1e-9, None)
    idx = int(np.nanargmax(f1))
    return float(thresholds[idx])


def _probability_metrics(y_true, proba: np.ndarray, threshold: float) -> dict[str, float]:
    preds = (proba >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "f1_macro": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "average_precision": float(average_precision_score(y_true, proba)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
    }


def _svg_polyline(
    x_values: list[float],
    y_values: list[float],
    width: int = 560,
    height: int = 320,
    padding: int = 36,
    line_color: str = "#2b7cff",
) -> str:
    def _clamp(v: float) -> float:
        return max(0.0, min(1.0, float(v)))

    inner_w = max(1, width - (2 * padding))
    inner_h = max(1, height - (2 * padding))
    points: list[str] = []
    for x, y in zip(x_values, y_values):
        x_plot = padding + (_clamp(x) * inner_w)
        y_plot = height - padding - (_clamp(y) * inner_h)
        points.append(f"{x_plot:.2f},{y_plot:.2f}")

    axis_style = 'stroke="#8fa3bf" stroke-width="1"'
    svg = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#0b1220"/>',
        f'<line x1="{padding}" y1="{height-padding}" x2="{width-padding}" y2="{height-padding}" {axis_style}/>',
        f'<line x1="{padding}" y1="{padding}" x2="{padding}" y2="{height-padding}" {axis_style}/>',
        f'<polyline fill="none" stroke="{line_color}" stroke-width="2" points="{" ".join(points)}"/>',
        "</svg>",
    ]
    return "".join(svg)


def _build_html_report(
    run_id: str,
    model_name: str,
    model_version: str | None,
    best_model: str,
    best_sampling: str,
    validation_metrics: dict[str, float],
    validation_curves: dict[str, dict[str, list[float]]],
    ensemble_metrics: dict[str, float] | None,
    ensemble_curves: dict[str, dict[str, list[float]]] | None,
) -> str:
    def _metric_rows(metrics: dict[str, float]) -> str:
        keys = [
            "accuracy",
            "f1_macro",
            "precision",
            "recall",
            "average_precision",
            "roc_auc",
            "threshold",
        ]
        rows: list[str] = []
        for key in keys:
            if key in metrics:
                rows.append(
                    f"<tr><td>{html.escape(key)}</td><td>{float(metrics[key]):.6f}</td></tr>"
                )
        return "".join(rows)

    def _section(title: str, metrics: dict[str, float], curves: dict[str, dict[str, list[float]]]) -> str:
        pr_svg = _svg_polyline(
            x_values=curves["pr_curve"]["recall"],
            y_values=curves["pr_curve"]["precision"],
            line_color="#31c48d",
        )
        roc_svg = _svg_polyline(
            x_values=curves["roc_curve"]["fpr"],
            y_values=curves["roc_curve"]["tpr"],
            line_color="#60a5fa",
        )
        thr_svg = _svg_polyline(
            x_values=curves["threshold_sweep"]["thresholds"],
            y_values=curves["threshold_sweep"]["f1"],
            line_color="#f59e0b",
        )
        cm = curves["confusion_matrix"]["matrix"]
        cm_html = (
            "<table><tr><th></th><th>Pred 0</th><th>Pred 1</th></tr>"
            f"<tr><th>True 0</th><td>{int(cm[0][0])}</td><td>{int(cm[0][1])}</td></tr>"
            f"<tr><th>True 1</th><td>{int(cm[1][0])}</td><td>{int(cm[1][1])}</td></tr>"
            "</table>"
        )
        return (
            f"<h2>{html.escape(title)}</h2>"
            "<div class='grid'>"
            "<div><h3>Metrics</h3><table>"
            f"{_metric_rows(metrics)}"
            "</table></div>"
            f"<div><h3>PR Curve</h3>{pr_svg}</div>"
            f"<div><h3>ROC Curve</h3>{roc_svg}</div>"
            f"<div><h3>Threshold Sweep (F1)</h3>{thr_svg}</div>"
            f"<div><h3>Confusion Matrix</h3>{cm_html}</div>"
            "</div>"
        )

    body = [
        "<!doctype html><html><head><meta charset='utf-8'/>",
        "<title>Capstone Training Report</title>",
        "<style>",
        "body{font-family:Arial,sans-serif;background:#020617;color:#e2e8f0;padding:18px;}",
        "h1,h2,h3{margin:8px 0;}",
        ".meta{padding:10px 12px;background:#111827;border-radius:8px;margin-bottom:12px;}",
        ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:14px;}",
        "table{border-collapse:collapse;width:100%;background:#0f172a;}",
        "th,td{border:1px solid #1f2937;padding:6px 8px;text-align:left;}",
        "th{background:#111827;}",
        "svg{max-width:100%;height:auto;border:1px solid #1f2937;border-radius:6px;}",
        "</style></head><body>",
        "<h1>Capstone MLflow Training Report</h1>",
        "<div class='meta'>",
        f"<div><b>Run ID:</b> {html.escape(run_id)}</div>",
        f"<div><b>Model:</b> {html.escape(model_name)}",
        (f" (version {html.escape(str(model_version))})" if model_version else ""),
        "</div>",
        f"<div><b>Best model:</b> {html.escape(best_model)} | <b>Sampling:</b> {html.escape(best_sampling)}</div>",
        "</div>",
        _section("Validation", validation_metrics, validation_curves),
    ]
    if ensemble_metrics is not None and ensemble_curves is not None:
        body.append(_section("Ensemble Validation", ensemble_metrics, ensemble_curves))
    body.append("</body></html>")
    return "".join(body)


def _downsample_curve(x_values: np.ndarray, y_values: np.ndarray, max_points: int = 200) -> tuple[np.ndarray, np.ndarray]:
    if len(x_values) <= max_points:
        return x_values, y_values
    idx = np.linspace(0, len(x_values) - 1, num=max_points, dtype=int)
    return x_values[idx], y_values[idx]


def _log_curve_metric_points(name: str, x_values: np.ndarray, y_values: np.ndarray, scale: int = 1000) -> None:
    x_clamped = np.clip(np.asarray(x_values, dtype=float), 0.0, 1.0)
    y_arr = np.asarray(y_values, dtype=float)
    point_map: dict[int, float] = {}
    for x, y in zip(x_clamped, y_arr):
        step = int(round(x * scale))
        point_map[step] = float(y)
    for step in sorted(point_map):
        mlflow.log_metric(name, point_map[step], step=step)


def _log_evaluation_artifacts(y_true, proba: np.ndarray, threshold: float, prefix: str) -> dict[str, dict[str, list[float]]]:
    y_true_arr = np.asarray(y_true).astype(int)
    preds = (proba >= threshold).astype(int)

    precision, recall, pr_thresholds = precision_recall_curve(y_true_arr, proba)
    fpr, tpr, roc_thresholds = roc_curve(y_true_arr, proba)
    cm = confusion_matrix(y_true_arr, preds, labels=[0, 1])

    roc_x, roc_y = _downsample_curve(fpr, tpr, max_points=200)
    _log_curve_metric_points(name=f"{prefix}_roc_tpr_by_fpr", x_values=roc_x, y_values=roc_y)

    pr_x, pr_y = _downsample_curve(recall, precision, max_points=200)
    _log_curve_metric_points(name=f"{prefix}_pr_precision_by_recall", x_values=pr_x, y_values=pr_y)

    threshold_grid = np.linspace(0.0, 1.0, 101)
    sweep_precision: list[float] = []
    sweep_recall: list[float] = []
    sweep_f1: list[float] = []
    for thr in threshold_grid:
        thr_preds = (proba >= thr).astype(int)
        sweep_precision.append(float(precision_score(y_true_arr, thr_preds, zero_division=0)))
        sweep_recall.append(float(recall_score(y_true_arr, thr_preds, zero_division=0)))
        sweep_f1.append(float(f1_score(y_true_arr, thr_preds, zero_division=0)))

    payload = {
        "pr_curve": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "thresholds": pr_thresholds.tolist(),
        },
        "roc_curve": {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "thresholds": roc_thresholds.tolist(),
        },
        "threshold_sweep": {
            "thresholds": threshold_grid.tolist(),
            "precision": sweep_precision,
            "recall": sweep_recall,
            "f1": sweep_f1,
            "selected_threshold": float(threshold),
        },
        "confusion_matrix": {
            "labels": [0, 1],
            "matrix": cm.tolist(),
        },
    }
    mlflow.log_dict(payload, artifact_file=f"reports/{prefix}_evaluation_curves.json")

    fig_pr, ax_pr = plt.subplots(figsize=(7, 5))
    ax_pr.plot(recall, precision, label="PR curve")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title(f"{prefix} Precision-Recall")
    ax_pr.grid(alpha=0.3)
    ax_pr.legend(loc="lower left")
    mlflow.log_figure(fig_pr, f"reports/figures/{prefix}_pr_curve.png")
    plt.close(fig_pr)

    fig_roc, ax_roc = plt.subplots(figsize=(7, 5))
    ax_roc.plot(fpr, tpr, label="ROC curve")
    ax_roc.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color="gray")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title(f"{prefix} ROC")
    ax_roc.grid(alpha=0.3)
    ax_roc.legend(loc="lower right")
    mlflow.log_figure(fig_roc, f"reports/figures/{prefix}_roc_curve.png")
    plt.close(fig_roc)

    fig_thr, ax_thr = plt.subplots(figsize=(8, 5))
    ax_thr.plot(threshold_grid, sweep_precision, label="Precision")
    ax_thr.plot(threshold_grid, sweep_recall, label="Recall")
    ax_thr.plot(threshold_grid, sweep_f1, label="F1")
    ax_thr.axvline(float(threshold), linestyle="--", linewidth=1, color="black", label="Selected threshold")
    ax_thr.set_xlabel("Threshold")
    ax_thr.set_ylabel("Score")
    ax_thr.set_title(f"{prefix} Threshold Sweep")
    ax_thr.grid(alpha=0.3)
    ax_thr.legend(loc="best")
    mlflow.log_figure(fig_thr, f"reports/figures/{prefix}_threshold_sweep.png")
    plt.close(fig_thr)

    fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
    im = ax_cm.imshow(cm, interpolation="nearest")
    fig_cm.colorbar(im, ax=ax_cm)
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["Pred 0", "Pred 1"])
    ax_cm.set_yticklabels(["True 0", "True 1"])
    ax_cm.set_title(f"{prefix} Confusion Matrix")
    for row_idx in range(cm.shape[0]):
        for col_idx in range(cm.shape[1]):
            ax_cm.text(col_idx, row_idx, int(cm[row_idx, col_idx]), ha="center", va="center")
    fig_cm.tight_layout()
    mlflow.log_figure(fig_cm, f"reports/figures/{prefix}_confusion_matrix.png")
    plt.close(fig_cm)
    return payload


def _fit_calibrated(estimator, X_train, y_train, X_val, y_val, sampling: str, random_state: int = 42):
    if sampling == "undersample":
        X_fit, y_fit = _undersample(X_train, y_train, random_state=random_state)
        base_model = clone(estimator)
        base_model.fit(X_fit, y_fit)
        calibrated = CalibratedClassifierCV(base_model, method="isotonic", cv="prefit")
        calibrated.fit(X_val, y_val)
    elif sampling == "smote":
        base_model = ImbPipeline(
            steps=[
                ("smote", SMOTE(random_state=random_state)),
                ("clf", clone(estimator)),
            ]
        )
        calibrated = CalibratedClassifierCV(base_model, method="isotonic", cv=3)
        calibrated.fit(X_train, y_train)
    else:
        base_model = clone(estimator)
        calibrated = CalibratedClassifierCV(base_model, method="isotonic", cv=3)
        calibrated.fit(X_train, y_train)

    proba = _predict_proba_like(calibrated, X_val)
    threshold = _optimal_threshold(y_val, proba)
    metrics = _probability_metrics(y_val, proba, threshold)
    return calibrated, threshold, metrics, proba


def train(random_state: int = 42):
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "file:/tmp/mlruns")
    model_name = os.environ.get("CAPSTONE_MLFLOW_MODEL_NAME", "capstone-model")
    register = _as_bool("MLFLOW_REGISTER_MODEL", False)
    promote = _as_bool("MLFLOW_PROMOTE_TO_PRODUCTION", False)
    selection_max_rows = int(os.environ.get("CAPSTONE_MODEL_SELECTION_MAX_ROWS", "0"))

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("capstone-fraud")

    X, y, lineage = load_training_frame(model_id="capstone", random_state=random_state)
    X = X[FEATURE_COLUMNS].copy()
    y = y.astype(int)
    X_select, y_select = _stratified_cap(X, y, max_rows=selection_max_rows, random_state=random_state)

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=random_state,
    )

    candidates, hgb_best_params, hgb_best_ap = _build_candidates(X_select, y_select, random_state=random_state)

    cv_results: dict[str, dict[str, CVResult]] = {"undersample": {}, "smote": {}}
    for sampling in ("undersample", "smote"):
        for name, estimator in candidates.items():
            cv_results[sampling][name] = _evaluate_cv(
                estimator=estimator,
                X=X_select,
                y=y_select,
                sampling=sampling,
                random_state=random_state,
            )

    best_sampling = "undersample"
    best_model_name = ""
    best_cv = CVResult(0.0, 0.0, 0.0, 0.0)
    for sampling, results in cv_results.items():
        for name, result in results.items():
            if result.auprc_mean > best_cv.auprc_mean:
                best_sampling = sampling
                best_model_name = name
                best_cv = result

    best_estimator = candidates[best_model_name]
    calibrated, threshold, val_metrics, val_proba = _fit_calibrated(
        estimator=best_estimator,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        sampling=best_sampling,
        random_state=random_state,
    )

    ranked = sorted(
        cv_results[best_sampling].items(),
        key=lambda kv: kv[1].auprc_mean,
        reverse=True,
    )
    top3_names = [name for name, _ in ranked[:3]]

    ensemble_avg: np.ndarray | None = None
    ensemble_threshold: float | None = None
    ensemble_probas: list[np.ndarray] = []
    for idx, name in enumerate(top3_names):
        _, _, _, proba = _fit_calibrated(
            estimator=candidates[name],
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            sampling=best_sampling,
            random_state=random_state + idx + 100,
        )
        ensemble_probas.append(proba)

    ensemble_metrics: dict[str, float] | None = None
    if ensemble_probas:
        ensemble_avg = np.mean(np.vstack(ensemble_probas), axis=0)
        ensemble_threshold = _optimal_threshold(y_val, ensemble_avg)
        ensemble_metrics = _probability_metrics(y_val, ensemble_avg, ensemble_threshold)
        ensemble_metrics["threshold"] = float(ensemble_threshold)

    with mlflow.start_run(run_name="train-capstone"):
        mlflow.log_params(
            {
                "random_state": random_state,
                "dataset_rows": int(X.shape[0]),
                "selection_rows": int(X_select.shape[0]),
                "dataset_features": int(X.shape[1]),
                "positive_rate": float(y.mean()),
                "best_model": best_model_name,
                "best_sampling_strategy": best_sampling,
                "calibrated_threshold": threshold,
                "hgb_tuned_best_ap": hgb_best_ap,
                "hgb_tuned_best_params": json.dumps(hgb_best_params, sort_keys=True),
                "ensemble_models": ",".join(top3_names),
            }
        )

        mlflow.log_metrics(
            {
                "cv_auprc_mean": best_cv.auprc_mean,
                "cv_auprc_std": best_cv.auprc_std,
                "cv_rocauc_mean": best_cv.rocauc_mean,
                "cv_rocauc_std": best_cv.rocauc_std,
                "val_accuracy": val_metrics["accuracy"],
                "val_f1_macro": val_metrics["f1_macro"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_auprc": val_metrics["average_precision"],
                "val_rocauc": val_metrics["roc_auc"],
            }
        )

        if ensemble_metrics is not None:
            mlflow.log_metrics(
                {
                    "ensemble_val_accuracy": ensemble_metrics["accuracy"],
                    "ensemble_val_f1_macro": ensemble_metrics["f1_macro"],
                    "ensemble_val_precision": ensemble_metrics["precision"],
                    "ensemble_val_recall": ensemble_metrics["recall"],
                    "ensemble_val_auprc": ensemble_metrics["average_precision"],
                    "ensemble_val_rocauc": ensemble_metrics["roc_auc"],
                }
            )

        artifact_payload = {
            "best_model": best_model_name,
            "best_sampling_strategy": best_sampling,
            "threshold": threshold,
            "cv_results": {
                sampling: {name: asdict(res) for name, res in results.items()}
                for sampling, results in cv_results.items()
            },
            "validation_metrics": val_metrics,
            "ensemble_metrics": ensemble_metrics,
            "hgb_tuning": {
                "best_params": hgb_best_params,
                "best_average_precision": hgb_best_ap,
            },
        }
        artifact_path = ROOT / "reports" / "capstone_training_summary.json"
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        artifact_path.write_text(json.dumps(artifact_payload, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(artifact_path), artifact_path="reports")
        validation_curves = _log_evaluation_artifacts(
            y_true=y_val,
            proba=val_proba,
            threshold=threshold,
            prefix="validation",
        )
        ensemble_curves: dict[str, dict[str, list[float]]] | None = None
        if ensemble_avg is not None and ensemble_threshold is not None:
            ensemble_curves = _log_evaluation_artifacts(
                y_true=y_val,
                proba=ensemble_avg,
                threshold=ensemble_threshold,
                prefix="ensemble_validation",
            )

        if lineage:
            mlflow.log_params(lineage)
            for k, v in lineage.items():
                mlflow.set_tag(k, v)

        register_name = model_name if register else None
        logged_model = mlflow.sklearn.log_model(
            sk_model=calibrated,
            artifact_path="model",
            registered_model_name=register_name,
            input_example=X_train.head(3),
        )
        active_run_id = mlflow.active_run().info.run_id
        manifest_payload = {
            "manifest_version": "1.0",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": active_run_id,
            "model_id": "capstone",
            "model_name": model_name,
            "model_version": logged_model.registered_model_version,
            "runner_type": os.getenv("RUNNER_TYPE", "unknown"),
            "runner_image": os.getenv("RUNNER_IMAGE") or os.getenv("TRAINER_IMAGE") or "unknown",
            "app_env": os.getenv("APP_ENV", "unknown"),
            "python_version": sys.version,
            "platform": platform.platform(),
            "dataset": {
                "rows": int(X.shape[0]),
                "selection_rows": int(X_select.shape[0]),
                "feature_count": len(FEATURE_COLUMNS),
                "feature_columns": FEATURE_COLUMNS,
                "lineage": lineage or {},
            },
            "selection": {
                "max_rows_env": selection_max_rows,
                "best_model": best_model_name,
                "best_sampling_strategy": best_sampling,
                "threshold": float(threshold),
            },
            "artifacts": {
                "summary_json": "reports/capstone_training_summary.json",
                "html_report": "reports/capstone_mlflow_report.html",
                "curves_json": "reports/validation_evaluation_curves.json",
                "figures_dir": "reports/figures",
            },
            "file_hashes_sha256": {
                "model_config": _sha256_file(ROOT / "models" / "capstone" / "config.yaml"),
                "model_metadata": _sha256_file(ROOT / "models" / "capstone" / "metadata.yaml"),
                "model_requirements": _sha256_file(ROOT / "models" / "capstone" / "requirements.txt"),
                "train_script": _sha256_file(ROOT / "models" / "capstone" / "train.py"),
                "workflow_module": _sha256_file(
                    ROOT / "models" / "capstone" / "src" / "capstone_model" / "workflow.py"
                ),
            },
        }
        manifest_path = ROOT / "reports" / "capstone_run_manifest.json"
        manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(manifest_path), artifact_path="reports")
        report_html = _build_html_report(
            run_id=active_run_id,
            model_name=model_name,
            model_version=logged_model.registered_model_version,
            best_model=best_model_name,
            best_sampling=best_sampling,
            validation_metrics={**val_metrics, "threshold": float(threshold)},
            validation_curves=validation_curves,
            ensemble_metrics=ensemble_metrics,
            ensemble_curves=ensemble_curves,
        )
        report_path = ROOT / "reports" / "capstone_mlflow_report.html"
        report_path.write_text(report_html, encoding="utf-8")
        mlflow.log_artifact(str(report_path), artifact_path="reports")

        model_version = logged_model.registered_model_version
        if register and model_version:
            client = MlflowClient(tracking_uri=tracking_uri)
            client.set_model_version_tag(model_name, model_version, "threshold", str(threshold))
            client.set_model_version_tag(model_name, model_version, "best_model", best_model_name)
            client.set_model_version_tag(model_name, model_version, "sampling", best_sampling)
            client.set_model_version_tag(model_name, model_version, "val_auprc", str(val_metrics["average_precision"]))
            client.set_model_version_tag(model_name, model_version, "val_rocauc", str(val_metrics["roc_auc"]))
            if promote:
                client.transition_model_version_stage(
                    name=model_name,
                    version=model_version,
                    stage="Production",
                    archive_existing_versions=True,
                )

        return {
            "accuracy": val_metrics["accuracy"],
            "f1_macro": val_metrics["f1_macro"],
            "average_precision": val_metrics["average_precision"],
            "roc_auc": val_metrics["roc_auc"],
            "threshold": threshold,
            "best_model": best_model_name,
            "sampling": best_sampling,
            "run_id": active_run_id,
            "model_name": model_name if register else None,
            "model_version": model_version,
            "dataset_lineage": lineage or None,
            "run_manifest_path": "reports/capstone_run_manifest.json",
        }


if __name__ == "__main__":
    print(train())
