from __future__ import annotations

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

REQUEST_TO_TRAINING_COLUMNS = {
    "sepal_length": "sepal length (cm)",
    "sepal_width": "sepal width (cm)",
    "petal_length": "petal length (cm)",
    "petal_width": "petal width (cm)",
}


def load_dataset(random_state: int = 42):
    data = load_iris(as_frame=True)
    x = data.data
    y = data.target
    return train_test_split(x, y, test_size=0.2, random_state=random_state, stratify=y)


def build_pipeline(random_state: int = 42):
    return Pipeline(
        steps=[
            ("model", RandomForestClassifier(n_estimators=200, random_state=random_state)),
        ]
    )
