"""
daily.py -- daily training table.

Goal: give one row per calendar day, combining training totals with the following night's sleep.

How: aggregate the activities table by day, fill rest days with 0, then attach the sleep of night D -> D+1.

Note: for max_aerobic_training_effect and max_anaerobic_training_effect, NaN means the activity had no
value for this feature; 0 means it was a rest day (no activity).
"""

import sqlite3
from pathlib import Path

import pandas as pd


def build_daily_training(db_path: Path) -> pd.DataFrame:
    """Return one row per calendar day (DatetimeIndex): training totals + next-night sleep.

    Rest days are filled with 0. Columns: n_sessions, total_* (sums over the day's activities),
    max_*_training_effect, then next_night_sleep_score and next_night_sleep_time_seconds
    (NaN when the night is unknown).
    """
    con = sqlite3.connect(db_path)
    df = pd.read_sql_query("SELECT activity_id, start_date, duration_s, distance_m, training_load, elevation_gain_m, aerobic_training_effect, anaerobic_training_effect FROM activities", con)

    # Per-day aggregates only; per-session details will come later
    daily = df.groupby("start_date").agg(
        n_sessions=("activity_id", "count"),
        total_duration_s=("duration_s", "sum"),
        total_distance_m=("distance_m", "sum"),
        total_training_load=("training_load", "sum"),
        total_elevation_gain_m=("elevation_gain_m", "sum"),
        max_aerobic_training_effect=("aerobic_training_effect", "max"),
        max_anaerobic_training_effect=("anaerobic_training_effect", "max"),
    )

    sleep = pd.read_sql_query(
        "SELECT date, sleep_score, sleep_time_seconds FROM daily_summary",
        con, parse_dates=["date"],
    ).set_index("date")
    con.close()

    daily.index = pd.to_datetime(daily.index)
    first_day = min(sleep.index.min(), daily.index.min())
    last_day = max(sleep.index.max(), daily.index.max())

    # Filling days with no activity with 0
    calendar = pd.date_range(first_day, last_day, freq="D")
    daily = daily.reindex(calendar, fill_value=0)
    assert daily["n_sessions"].sum() == len(df), (daily["n_sessions"].sum(), len(df))  # Making sure no activity is missed

    # Night ending D+1 is attached to training day D
    next_night = sleep.copy()
    next_night.index = next_night.index - pd.Timedelta(days=1)
    next_night = next_night.add_prefix("next_night_")
    daily = daily.join(next_night)

    return daily