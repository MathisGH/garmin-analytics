"""
daily.py -- daily training table.

Goal: give one row per calendar day, combining training totals with the following night's sleep.
How: aggregate the activities table by day, fill rest days with 0, then attach the sleep of night D -> D+1.

Note: for max_aerobic_training_effect and max_anaerobic_training_effect, NaN means the activity had no
value for this feature; 0 means it was a rest day (no activity).
"""

import sqlite3

import pandas as pd


def build_daily_training(db_path):
    """Return one row per calendar day: training totals + next-night sleep."""
    con = sqlite3.connect(db_path)
    df = pd.read_sql_query("SELECT * FROM activities", con)

    # For this one I only use the main values for each day (aggregated if more than 1 activity)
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
    assert daily["n_sessions"].sum() == len(df), (daily["n_sessions"].sum(), len(df)) # Making sure no activity is missed

    # Night ending D+1 is attached to training day D
    next_night = sleep.copy()
    next_night.index = next_night.index - pd.Timedelta(days=1)
    next_night = next_night.add_prefix("next_night_")
    daily = daily.join(next_night)

    return daily