from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder


def build_load_forecast_pipeline(
    numeric_cols: list[str],
    categorical_cols: list[str],
    max_iter: int = 250,
    learning_rate: float = 0.05,
    max_leaf_nodes: int = 31,
    min_samples_leaf: int = 20,
    random_state: int = 42,
) -> Pipeline:
    """Build a leakage-safe forecasting pipeline using Scikit-Learn."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_cols),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )

    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=max_iter,
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )


def evaluate_cv(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
) -> float:
    """Evaluate training set performance with expanding TimeSeriesSplit."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=tscv,
        scoring="neg_mean_absolute_error",
    )
    return float(-scores.mean())