# Trained models

- `regression_model.pkl` stores the full-data Linear Regression, Decision Tree, and Random Forest mark predictors.
- `classification_model.pkl` stores the full-data Decision Tree and Random Forest risk classifiers.
- `training_metrics.json` records the held-out evaluation results and dataset fingerprint.

Retrain from the bundled data with `python -m src.train_model`. The Streamlit app loads these artifacts only when the data fingerprint and pinned scikit-learn version match; otherwise, it trains from the active data at runtime.

