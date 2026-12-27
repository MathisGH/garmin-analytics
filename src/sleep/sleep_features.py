"""
sleep_features.py -- build the day-D-causes -> night-D+1-sleep dataset

Goal: join daily_summary activity/stress features (day D) with the sleep
outcome of the following night (day D+1), adding EMA-smoothed versions of
a few features to capture accumulated fatigue, not just the previous day
"""

import sqlite3
from pathlib import Path

import pandas as pd

from src.database import DB_PATH

CAUSE_METRICS = ["steps", "calories", "distance_meters", "avg_stress", "max_stress",
    "resting_hr", "min_hr", "max_hr", "body_battery_charged",
    "body_battery_drained", "body_battery_highest", "body_battery_lowest",
    "avg_respiration",
    "intensity_minutes_moderate", "intensity_minutes_vigorous", "vo2max",
    "avg_stress_ema3", "avg_stress_ema7", "avg_stress_ema14", "training_load_ema3",
    "training_load_ema7", "training_load_ema14", "training_load_ema28",
    "intensity_minutes_vigorous_ema3", "intensity_minutes_vigorous_ema7",
    "intensity_minutes_vigorous_ema14", "calories_ema3", "calories_ema7",
    "calories_ema14", "training_load_acwr"]
EFFECT_METRICS = ["sleep_score", "sleep_time_seconds", "deep_sleep_seconds",
                  "light_sleep_seconds", "rem_sleep_seconds", "awake_sleep_seconds"]

# Maps each EMA cause_metrics name to (source_column, span)
EMA_SPECS = {
    "avg_stress_ema3": ("avg_stress", 3),
    "avg_stress_ema7": ("avg_stress", 7),
    "avg_stress_ema14": ("avg_stress", 14),
    "training_load_ema3": ("training_load_weekly", 3),
    "training_load_ema7": ("training_load_weekly", 7),
    "training_load_ema14": ("training_load_weekly", 14),
    "training_load_ema28": ("training_load_weekly", 28),
    "intensity_minutes_vigorous_ema3": ("intensity_minutes_vigorous", 3),
    "intensity_minutes_vigorous_ema7": ("intensity_minutes_vigorous", 7),
    "intensity_minutes_vigorous_ema14": ("intensity_minutes_vigorous", 14),
    "calories_ema3": ("calories", 3),
    "calories_ema7": ("calories", 7),
    "calories_ema14": ("calories", 14),
}


def build_sleep_dataset(db_path: Path) -> pd.DataFrame:
    """Return one row per night: its date, the day-D causes and the night D->D+1 effects.

    EMA / ACWR features are computed first, then all causes are shifted by one day.
    Rows with any missing value are dropped.
    Raise ValueError if a calendar day is missing in daily_summary.
    """
    connection = sqlite3.connect(db_path)
    df = pd.read_sql_query("SELECT * FROM daily_summary ORDER BY date", con=connection)
    connection.close()

    df["date"] = pd.to_datetime(df["date"])

    complete_calendar = pd.date_range(df["date"].min(), df["date"].max())
    missing = complete_calendar.difference(df["date"])

    if len(missing) > 0:
        raise ValueError(
            f"daily_summary is missing {len(missing)} calendar day(s), "
            f"first ones: {missing[:5].strftime('%Y-%m-%d').tolist()}"
        )

    # EMA features, computed BEFORE the shift
    for ema_col, (source_col, span) in EMA_SPECS.items():
        df[ema_col] = df[source_col].ewm(span=span, adjust=False).mean()

    # Acute:Chronic Workload Ratio (ACWR) -> relative training load surge
    df["training_load_acwr"] = df["training_load_ema7"] / df["training_load_ema28"]

    base_cause_metrics = [m for m in CAUSE_METRICS if m not in EMA_SPECS]
    all_cause_metrics = base_cause_metrics + list(EMA_SPECS.keys())

    # Shift causes by 1 day so day D's values line up with the night D->D+1
    causes = df[all_cause_metrics].shift(1)

    effects = df[EFFECT_METRICS]

    result = pd.concat([df["date"], causes, effects], axis=1)
    result = result.dropna().reset_index(drop=True)

    return result


if __name__ == "__main__":
    dataset = build_sleep_dataset(DB_PATH)
    print(dataset.shape)
    print(dataset.describe())
    print(dataset.head())