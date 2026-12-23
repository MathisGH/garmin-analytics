"""
sleep_dataset.py -- chronological train/val split + normalization for the sleep dataset.

Goal: turn the night-by-night table from build_sleep_dataset() into arrays ready for
modelling, without leaking validation information into the normalization.

How: first 85 % of the rows (date order) = train, last 15 % = val; z-score of the causes
with mean/std fit on train only. Saves raw and normalized causes, effects, dates, mean/std
and the metric names to data/sleep_dataset_normalized.npz.
"""

from pathlib import Path

import pandas as pd
import numpy as np

from src.database import DB_PATH
from src.sleep.sleep_features import build_sleep_dataset, CAUSE_METRICS, EFFECT_METRICS

TRAIN_VAL_SPLIT_RATIO = 0.85
ARRAYS_PATH = Path("data")


def split_chronologically(dataset: pd.DataFrame, ratio: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a date-sorted DataFrame: the first ratio of the rows for train, the rest for val"""
    cutoff = int(ratio * len(dataset))
    return dataset.iloc[:cutoff], dataset.iloc[cutoff:]


def normalize_causes(causes_train: np.ndarray, causes_val: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Z-score both sets with the mean/std of the TRAIN set only.
    Return (train_norm, val_norm, mean, std).
    """
    mean = causes_train.mean(axis=0)
    std = causes_train.std(axis=0)
    return (causes_train - mean) / std, (causes_val - mean) / std, mean, std


if __name__ == "__main__":
    dataset = build_sleep_dataset(DB_PATH)

    train, val = split_chronologically(dataset=dataset, ratio=TRAIN_VAL_SPLIT_RATIO)

    causes_train = train[cause_metrics].values
    causes_val = val[cause_metrics].values

    effects_train = train[effect_metrics].values
    effects_val = val[effect_metrics].values

    dates_train = train["date"].astype(str).values
    dates_val = val["date"].astype(str).values

    # Normalization (causes only, fit on train)
    causes_train_norm, causes_val_norm, mean, std = normalize_causes(causes_train, causes_val)

    np.savez(
        file=ARRAYS_PATH / "sleep_dataset_normalized.npz",
        causes_train=causes_train, causes_val=causes_val,
        causes_train_norm=causes_train_norm, causes_val_norm=causes_val_norm,
        effects_train=effects_train, effects_val=effects_val,
        dates_train=dates_train, dates_val=dates_val,
        mean=mean, std=std,
        cause_metrics=np.array(cause_metrics), effect_metrics=np.array(effect_metrics),
    )

    print(f"Train: {len(train)} days, Val: {len(val)} days")