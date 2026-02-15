from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_pipeline.data_contract.loader import load_training_split_for_model

REQUEST_TO_TRAINING_COLUMNS = {
    "age": "age",
    "monthly_charges": "monthly_charges",
    "tenure_months": "tenure_months",
    "support_tickets": "support_tickets",
    "contract_months": "contract_months",
}


def load_dataset(random_state: int = 42):
    contract_split = load_training_split_for_model(model_id="churn", random_state=random_state)
    if contract_split is not None:
        split, _ = contract_split
        return split

    X, y = make_classification(
        n_samples=600,
        n_features=5,
        n_informative=4,
        n_redundant=0,
        n_clusters_per_class=1,
        random_state=random_state,
    )

    columns = [
        "age",
        "monthly_charges",
        "tenure_months",
        "support_tickets",
        "contract_months",
    ]
    frame = pd.DataFrame(X, columns=columns)

    # Make synthetic values resemble business semantics.
    frame["age"] = (frame["age"] * 8 + 42).clip(18, 90)
    frame["monthly_charges"] = (frame["monthly_charges"] * 30 + 85).clip(10, 500)
    frame["tenure_months"] = (frame["tenure_months"] * 12 + 24).clip(0, 120)
    frame["support_tickets"] = np.round((frame["support_tickets"] * 2 + 3).clip(0, 20), 0)
    frame["contract_months"] = np.round((frame["contract_months"] * 6 + 12).clip(1, 48), 0)

    return train_test_split(frame, y, test_size=0.2, random_state=random_state, stratify=y)


def build_pipeline(random_state: int = 42) -> Pipeline:
    numeric_features = list(REQUEST_TO_TRAINING_COLUMNS.values())

    preprocess = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("model", LogisticRegression(max_iter=500, random_state=random_state)),
        ]
    )
