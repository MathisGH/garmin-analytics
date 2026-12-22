"""
model_isolation_forest.py -- train the baseline Isolation Forest on daily tabular features.

Goal: fit an anomaly detector on the 16 per-day features (mean/std/min/max of each channel)
and log it in MLflow, with the mean score on the validation days as a sanity metric.

How: loads train/val features from dataset_normalized_v2.npz, fits IsolationForest (fixed
random_state), scores the validation days with score_samples (the lower, the more abnormal)
and logs parameters, metric and model (experiment "isolation_forest_baseline", tag version=v2).
"""

import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.ensemble import IsolationForest

N_ESTIMATORS = 100
CONTAMINATION = 0.1
RANDOM_STATE = 15


if __name__ == "__main__":
    data_loaded = np.load("data/dataset_normalized_v2.npz")

    features_train = data_loaded["features_train"]
    features_val = data_loaded["features_val"]
    dates_val = data_loaded["dates_val"]

    n_train_days = len(features_train)
    val_start = dates_val[0]

    mlflow.set_tracking_uri("sqlite:///mlflow.db") # mlflow ui --backend-store-uri sqlite:///mlflow.db
    mlflow.set_experiment("isolation_forest_baseline")

    with mlflow.start_run():
        mlflow.set_tag("version", "v2")
        if_model = IsolationForest(n_estimators=N_ESTIMATORS, contamination=CONTAMINATION, random_state=RANDOM_STATE)
        if_model.fit(features_train)
        score = if_model.score_samples(features_val)

        mlflow.log_params({
            "n_estimators": N_ESTIMATORS,
            "contamination": CONTAMINATION,
            "random_state": RANDOM_STATE,
            "n_train_days": n_train_days,
            "val_start": str(val_start),
        })
        mlflow.log_metric("mean_val_score", score.mean())
        mlflow.sklearn.log_model(if_model, "model")