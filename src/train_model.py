"""Training and held-out evaluation for the academic performance models."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor


def feature_columns(data: pd.DataFrame, schema: str) -> list[str]:
    if schema == "uci":
        candidates = ["subject", "previous_mark", "second_period_mark", "studytime", "absences", "failures"]
    else:
        candidates = ["subject", "previous_mark", "attendance_pct", "study_hours", "assignments_pct", "sleep_hours"]
    return [column for column in candidates if column in data.columns]


def _build_pipeline(model, features: list[str], data: pd.DataFrame) -> Pipeline:
    categorical = [column for column in features if data[column].dtype == "object"]
    numeric = [column for column in features if column not in categorical]
    prep = ColumnTransformer(
        transformers=[
            ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("numbers", "passthrough", numeric),
        ],
        remainder="drop",
    )
    return Pipeline([("prepare", prep), ("model", model)])


def train_models(data: pd.DataFrame, schema: str):
    features = feature_columns(data, schema)
    if not features:
        raise ValueError("No usable prediction features were found in this dataset.")
    x = data[features].copy()
    y = data["final_mark"].astype(float)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    definitions = {
        "Random Forest": RandomForestRegressor(n_estimators=220, min_samples_leaf=2, random_state=42),
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=6, min_samples_leaf=4, random_state=42),
    }
    models, scores = {}, {}
    for name, estimator in definitions.items():
        evaluator = _build_pipeline(estimator, features, data)
        evaluator.fit(x_train, y_train)
        predictions = evaluator.predict(x_test)
        scores[name] = {
            "MAE": mean_absolute_error(y_test, predictions),
            "R²": r2_score(y_test, predictions),
        }
        final_model = _build_pipeline(estimator, features, data)
        final_model.fit(x, y)
        models[name] = final_model
    return models, scores, features

