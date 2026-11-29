"""Training and held-out evaluation for the academic performance models."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .preprocessing import risk_band

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"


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
    risk_target = y.map(lambda mark: risk_band(mark, int(data["score_scale"].iloc[0])))
    risk_definitions = {
        "Random Forest Classifier": RandomForestClassifier(n_estimators=220, min_samples_leaf=3, class_weight="balanced", random_state=42),
        "Decision Tree Classifier": DecisionTreeClassifier(max_depth=6, min_samples_leaf=4, class_weight="balanced", random_state=42),
    }
    risk_models, risk_scores = {}, {}
    y_risk_train, y_risk_test = risk_target.loc[x_train.index], risk_target.loc[x_test.index]
    for name, estimator in risk_definitions.items():
        evaluator = _build_pipeline(estimator, features, data)
        evaluator.fit(x_train, y_risk_train)
        risk_predictions = evaluator.predict(x_test)
        risk_scores[name] = {
            "Accuracy": accuracy_score(y_risk_test, risk_predictions),
            "Balanced accuracy": balanced_accuracy_score(y_risk_test, risk_predictions),
        }
        final_model = _build_pipeline(estimator, features, data)
        final_model.fit(x, risk_target)
        risk_models[name] = final_model
    return models, scores, features, risk_models, risk_scores


def dataset_fingerprint(data: pd.DataFrame, schema: str) -> str:
    """Create a stable signature for the columns used to fit the bundled models."""
    features = feature_columns(data, schema)
    canonical = data[features + ["final_mark"]].to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def save_model_artifacts(data, schema, trained):
    """Persist full-data regressors/classifiers plus their held-out metrics."""
    models, scores, features, risk_models, risk_scores = trained
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    common = {
        "schema": schema,
        "features": features,
        "score_scale": int(data["score_scale"].iloc[0]),
        "dataset_fingerprint": dataset_fingerprint(data, schema),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "scikit_learn_version": sklearn.__version__,
    }
    joblib.dump({**common, "models": models, "scores": scores}, MODEL_DIR / "regression_model.pkl", compress=3)
    joblib.dump({**common, "models": risk_models, "scores": risk_scores}, MODEL_DIR / "classification_model.pkl", compress=3)
    metrics = {
        "training_records": int(len(data)),
        "training_records_by_subject": {str(key): int(value) for key, value in data["subject"].value_counts().items()},
        "target": "final_mark (G3)",
        "score_scale": f"0-{common['score_scale']}",
        "evaluation": "80/20 train/test split; saved estimators then refit on all records",
        "regression_models": scores,
        "classification_models": risk_scores,
        "dataset_fingerprint": common["dataset_fingerprint"],
        "scikit_learn_version": sklearn.__version__,
        "trained_at_utc": common["trained_at_utc"],
    }
    (MODEL_DIR / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def load_model_artifacts(data: pd.DataFrame, schema: str):
    """Load bundled estimators only when they match this dataset and sklearn version."""
    regression_path = MODEL_DIR / "regression_model.pkl"
    classification_path = MODEL_DIR / "classification_model.pkl"
    if not regression_path.exists() or not classification_path.exists():
        return None
    try:
        regression = joblib.load(regression_path)
        classification = joblib.load(classification_path)
    except Exception:
        return None
    expected_fingerprint = dataset_fingerprint(data, schema)
    if any(
        artifact.get("schema") != schema
        or artifact.get("dataset_fingerprint") != expected_fingerprint
        or artifact.get("scikit_learn_version") != sklearn.__version__
        for artifact in (regression, classification)
    ):
        return None
    return (
        regression["models"],
        regression["scores"],
        regression["features"],
        classification["models"],
        classification["scores"],
    )


if __name__ == "__main__":
    from src.preprocessing import load_frames, normalize_frames

    dataset, dataset_schema, _ = normalize_frames(load_frames())
    fitted = train_models(dataset, dataset_schema)
    report = save_model_artifacts(dataset, dataset_schema, fitted)
    print(json.dumps(report, indent=2))

