from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import os
from pathlib import Path
from urllib.parse import urlparse

import boto3
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

FEATURE_COLUMNS = [
    "Time",
    "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10",
    "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19", "V20",
    "V21", "V22", "V23", "V24", "V25", "V26", "V27", "V28",
    "Amount",
]

REQUEST_TO_TRAINING_COLUMNS = {name: name for name in FEATURE_COLUMNS}


@dataclass
class CVResult:
    auprc_mean: float
    auprc_std: float
    rocauc_mean: float
    rocauc_std: float


def _dataset_uri() -> str:
    uri = (
        os.getenv("CREDIT_CARD_FRAUD_DATASET_URI")
        or os.getenv("CREDIT_FRAUD_DATASET_URI")
        or os.getenv("MODEL_DATASET_URI")
    )
    if not uri:
        raise ValueError(
            "CREDIT_CARD_FRAUD_DATASET_URI (or CREDIT_FRAUD_DATASET_URI / MODEL_DATASET_URI) is required. "
            "Example: s3://my-bucket/datasets/creditcard.csv"
        )
    return uri


def _load_csv(uri: str) -> pd.DataFrame:
    if uri.startswith("s3://"):
        parsed = urlparse(uri)
        bucket = parsed.netloc
        key = parsed.path.lstrip("/")
        if not bucket or not key:
            raise ValueError(f"Invalid S3 dataset URI: {uri}")

        endpoint = os.getenv("MODEL_S3_ENDPOINT_URL") or os.getenv("MLFLOW_S3_ENDPOINT_URL")
        client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            aws_session_token=os.getenv("AWS_SESSION_TOKEN"),
            region_name=os.getenv("AWS_DEFAULT_REGION"),
        )
        body = client.get_object(Bucket=bucket, Key=key)["Body"].read()
        return pd.read_csv(BytesIO(body))

    path = Path(uri)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {uri}")
    return pd.read_csv(path)


def load_creditcard_dataset() -> tuple[pd.DataFrame, pd.Series, str]:
    uri = _dataset_uri()
    df = _load_csv(uri)

    if "Class" not in df.columns:
        raise ValueError("Expected target column `Class` in credit card fraud dataset")

    missing_features = [f for f in FEATURE_COLUMNS if f not in df.columns]
    if missing_features:
        raise ValueError(
            "Dataset missing required features: " + ", ".join(missing_features)
        )

    y = df["Class"].astype(int)
    X = df[FEATURE_COLUMNS].copy()

    # Keep the same treatment used in capstone helpers.
    amt = X["Amount"].astype(float)
    X["Amount"] = (amt - amt.mean()) / (amt.std() + 1e-9)

    return X, y, uri


def build_pipelines(random_state: int = 42) -> dict[str, Pipeline | RandomForestClassifier | HistGradientBoostingClassifier]:
    return {
        "lr_balanced": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "linear_svm": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "svm",
                    LinearSVC(
                        dual="auto",
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            random_state=random_state,
            n_jobs=-1,
            class_weight="balanced",
        ),
        "hgb": HistGradientBoostingClassifier(random_state=random_state),
        "mlp": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        early_stopping=True,
                        n_iter_no_change=5,
                        max_iter=150,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def _undersample_indices(y: pd.Series, neg_pos_ratio: int = 5, random_state: int = 42) -> np.ndarray:
    rng = np.random.default_rng(random_state)
    pos_idx = np.where(y.values == 1)[0]
    neg_idx = np.where(y.values == 0)[0]
    n_neg = min(len(neg_idx), neg_pos_ratio * len(pos_idx))
    if n_neg < len(neg_idx):
        neg_idx = rng.choice(neg_idx, size=n_neg, replace=False)
    return np.concatenate([pos_idx, neg_idx])


def evaluate_cv(
    pipeline: Pipeline | RandomForestClassifier | HistGradientBoostingClassifier,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    sampling: str = "smote",
) -> CVResult:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    ap_scores: list[float] = []
    roc_scores: list[float] = []

    for tr, va in skf.split(X, y):
        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        X_va, y_va = X.iloc[va], y.iloc[va]

        if sampling == "undersample":
            keep = _undersample_indices(y_tr)
            X_tr, y_tr = X_tr.iloc[keep], y_tr.iloc[keep]
            pipeline.fit(X_tr, y_tr)
            scores = (
                pipeline.predict_proba(X_va)[:, 1]
                if hasattr(pipeline, "predict_proba")
                else pipeline.decision_function(X_va)
            )
        elif sampling == "smote":
            imb = ImbPipeline(steps=[("smote", SMOTE(random_state=42)), ("clf", pipeline)])
            imb.fit(X_tr, y_tr)
            scores = (
                imb.predict_proba(X_va)[:, 1]
                if hasattr(imb, "predict_proba")
                else imb.decision_function(X_va)
            )
        else:
            pipeline.fit(X_tr, y_tr)
            scores = (
                pipeline.predict_proba(X_va)[:, 1]
                if hasattr(pipeline, "predict_proba")
                else pipeline.decision_function(X_va)
            )

        ap_scores.append(float(average_precision_score(y_va, scores)))
        roc_scores.append(float(roc_auc_score(y_va, scores)))

    return CVResult(
        auprc_mean=float(np.mean(ap_scores)),
        auprc_std=float(np.std(ap_scores)),
        rocauc_mean=float(np.mean(roc_scores)),
        rocauc_std=float(np.std(roc_scores)),
    )


def fit_calibrated_best(
    pipeline: Pipeline | RandomForestClassifier | HistGradientBoostingClassifier,
    X: pd.DataFrame,
    y: pd.Series,
    sampling: str = "smote",
) -> tuple[CalibratedClassifierCV, float]:
    X_tr, X_va, y_tr, y_va = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    if sampling == "undersample":
        keep = _undersample_indices(y_tr)
        X_tr, y_tr = X_tr.iloc[keep], y_tr.iloc[keep]
        cal = CalibratedClassifierCV(pipeline, method="isotonic", cv=3)
        cal.fit(X_tr, y_tr)
    elif sampling == "smote":
        imb = ImbPipeline(steps=[("smote", SMOTE(random_state=42)), ("clf", pipeline)])
        cal = CalibratedClassifierCV(imb, method="isotonic", cv=3)
        cal.fit(X_tr, y_tr)
    else:
        cal = CalibratedClassifierCV(pipeline, method="isotonic", cv=3)
        cal.fit(X_tr, y_tr)

    va_proba = cal.predict_proba(X_va)[:, 1]
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y_va, va_proba)
    f1 = (2 * precision * recall) / np.clip(precision + recall, 1e-9, None)
    best_idx = int(np.nanargmax(f1))
    threshold = thresholds[max(0, best_idx - 1)] if len(thresholds) > 0 else 0.5
    return cal, float(threshold)


class ThresholdedCalibratedModel:
    def __init__(self, model: CalibratedClassifierCV, threshold: float):
        self.model = model
        self.threshold = float(threshold)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)[:, 1]
        return (proba >= self.threshold).astype(int)

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)


def pick_best_strategy(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int = 42,
) -> tuple[str, str, CVResult, dict[str, CVResult]]:
    pipelines = build_pipelines(random_state=random_state)

    results_under = {
        name: evaluate_cv(pipeline, X, y, n_splits=5, sampling="undersample")
        for name, pipeline in pipelines.items()
    }
    results_smote = {
        name: evaluate_cv(pipeline, X, y, n_splits=5, sampling="smote")
        for name, pipeline in pipelines.items()
    }

    all_results: dict[str, tuple[str, CVResult]] = {}
    for name, result in results_under.items():
        all_results[f"{name}::undersample"] = ("undersample", result)
    for name, result in results_smote.items():
        all_results[f"{name}::smote"] = ("smote", result)

    winner_key = max(all_results, key=lambda item: all_results[item][1].auprc_mean)
    winner_name = winner_key.split("::", 1)[0]
    winner_strategy, winner_result = all_results[winner_key]

    strategy_results = results_smote if winner_strategy == "smote" else results_under
    return winner_name, winner_strategy, winner_result, strategy_results
