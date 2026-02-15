from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_pipeline.data_contract.loader import (
    load_dataframe,
    resolve_dataset_for_model,
    load_training_split_for_model,
)
from ml_pipeline.data_contract.registry import promotion_lineage_metadata


REQUEST_TO_TRAINING_COLUMNS = {"time": "Time"}
REQUEST_TO_TRAINING_COLUMNS.update({f"v{i}": f"V{i}" for i in range(1, 29)})
REQUEST_TO_TRAINING_COLUMNS["amount"] = "Amount"

FEATURE_COLUMNS = list(REQUEST_TO_TRAINING_COLUMNS.values())
TARGET_COLUMN = "target"


def _fallback_dataset(random_state: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    X_raw, y = make_classification(
        n_samples=30000,
        n_features=len(FEATURE_COLUMNS),
        n_informative=20,
        n_redundant=6,
        n_clusters_per_class=1,
        class_sep=3.5,
        weights=[0.995, 0.005],
        flip_y=0.001,
        random_state=random_state,
    )
    frame = pd.DataFrame(X_raw, columns=FEATURE_COLUMNS)
    frame["Time"] = (frame["Time"] * 15000 + 86000).clip(0, 172800)
    frame["Amount"] = (np.abs(frame["Amount"]) * 90 + 10).clip(0, 5000)
    return frame, pd.Series(y, name=TARGET_COLUMN).astype(int)


def load_training_frame(model_id: str = "capstone", random_state: int = 42) -> tuple[pd.DataFrame, pd.Series, dict[str, str]]:
    record = resolve_dataset_for_model(model_id=model_id)
    if record is not None:
        df = load_dataframe(record)
        if record.target_column not in df.columns:
            raise ValueError(
                f"Target column `{record.target_column}` missing in registered dataset {record.dataset_name}:{record.version}"
            )
        X = df.drop(columns=[record.target_column]).copy()
        y = pd.to_numeric(df[record.target_column], errors="coerce").fillna(0).astype(int)

        missing = [col for col in FEATURE_COLUMNS if col not in X.columns]
        if missing:
            raise ValueError(
                "Capstone dataset is missing required feature columns: " + ", ".join(missing)
            )
        X = X[FEATURE_COLUMNS]
        return X, y, promotion_lineage_metadata(record)

    X, y = _fallback_dataset(random_state=random_state)
    return X, y, {}


def load_dataset(random_state: int = 42):
    # Serving drift baseline path prefers existing model contract split when available.
    contract_split = load_training_split_for_model(model_id="capstone", random_state=random_state)
    if contract_split is not None:
        split, _ = contract_split
        return split

    X, y, _ = load_training_frame(random_state=random_state)
    return train_test_split(X, y, test_size=0.2, random_state=random_state, stratify=y)


def build_pipeline(random_state: int = 42) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=500,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )
