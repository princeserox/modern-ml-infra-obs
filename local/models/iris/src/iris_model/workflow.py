from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_pipeline.data_contract.loader import load_training_split_for_model

REQUEST_TO_TRAINING_COLUMNS = {
    "sepal_length": "sepal length (cm)",
    "sepal_width": "sepal width (cm)",
    "petal_length": "petal length (cm)",
    "petal_width": "petal width (cm)",
}


def load_dataset(random_state: int = 42):
    contract_split = load_training_split_for_model(model_id="iris", random_state=random_state)
    if contract_split is not None:
        split, _ = contract_split
        return split

    data = load_iris(as_frame=True)
    X = data.data
    y = data.target
    return train_test_split(X, y, test_size=0.2, random_state=random_state, stratify=y)


def build_pipeline(random_state: int = 42, n_estimators: int = 200) -> Pipeline:
    data = load_iris(as_frame=True)
    numeric_features = list(data.data.columns)

    numeric_preprocess = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocess = ColumnTransformer(
        transformers=[("num", numeric_preprocess, numeric_features)],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("feature_selector", SelectKBest(score_func=f_classif, k=min(3, len(numeric_features)))),
            ("model", RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)),
        ]
    )


def save_confusion_matrix_plot(y_true, y_pred, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "confusion_matrix.png"

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

    return out_path
