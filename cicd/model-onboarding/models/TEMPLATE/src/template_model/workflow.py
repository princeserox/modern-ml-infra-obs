from __future__ import annotations

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

REQUEST_TO_TRAINING_COLUMNS = {
    "feature_1": "feature_1",
    "feature_2": "feature_2",
    "feature_3": "feature_3",
    "feature_4": "feature_4",
    "feature_5": "feature_5",
}


def load_dataset(random_state: int = 42):
    X, y = make_classification(
        n_samples=1000,
        n_features=5,
        n_informative=4,
        n_redundant=0,
        random_state=random_state,
    )
    frame = pd.DataFrame(X, columns=list(REQUEST_TO_TRAINING_COLUMNS.values()))
    return train_test_split(frame, y, test_size=0.2, random_state=random_state, stratify=y)


def build_pipeline(random_state: int = 42):
    return Pipeline(
        steps=[
            ("model", RandomForestClassifier(n_estimators=200, random_state=random_state)),
        ]
    )
