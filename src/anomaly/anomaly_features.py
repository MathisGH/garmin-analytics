"""
anomaly_features.py -- turn raw SQLite timeseries into clean per-day matrices.

Goal: for each date, produce a fixed-shape (288, 4) matrix (5-min grid x
4 metrics), handling missing data and dropping days that are too
incomplete, so downstream code always gets uniform daily "snapshots".

How: build_daily_matrix() pivots + resamples one day onto a fixed
calendar grid and interpolates gaps; build_dataset() loops this over a
date range and stacks the results into one (n_days, 288, 4) array.
"""

import sqlite3
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.database import DB_PATH

LOCAL_TIMEZONE = "Europe/Paris"
MAX_MISSING_VALUES = 400  # I keep 400 for the moment, the results are OK with that

def build_daily_matrix(dates_str: str, connection: sqlite3.Connection) -> pd.DataFrame | None:
    """Return one day as a (288, 4) grid: 5-minute steps x (body_battery, heart_rate, respiration, stress).

    Return None if the day has no data or too many missing values (more than 400 out of 1152).
    Remaining gaps are linearly interpolated. dates_str format: 'YYYY-MM-DD'.
    """
    timeseries_data = pd.read_sql_query(
        "SELECT * FROM timeseries_data WHERE date = (?) ORDER BY timestamp",
        con = connection,
        params= (dates_str,)
    )

    if timeseries_data.empty:
        # print(f"Empty row for date: {dates_str}")
        return None
    
    timeseries_pivoted = timeseries_data.pivot_table(index="timestamp", columns="metric", values="value")
    
    # 1. Columns we need/expect
    expected_metrics = ['body_battery', 'heart_rate', 'respiration', 'stress']
    
    # 2. .reindex() in order to create NaN columns without getting errors
    df = timeseries_pivoted.reindex(columns=expected_metrics)

    # utc=true so that it gives an UTC time, then I convert it into Paris time (fixing the hour shift between summer/winter)
    df.index = pd.to_datetime(df.index, unit="ms", utc=True).tz_convert(LOCAL_TIMEZONE)     
    df_resampled = df.resample("5min").mean()

    # 3. In order to have the good shape for the grid (Exactly 288 steps from 00:00 to 23:55)
    day_start = pd.Timestamp(dates_str, tz=LOCAL_TIMEZONE)
    fixed_grid = pd.date_range(start=day_start, periods=288, freq="5min")
    df_resampled = df_resampled.reindex(fixed_grid)

    # 4. Quality filter
    # 288 rows * 4 columns = 1152 values. If more than 400 values are missing (~35%), we get rid of the entire day
    missing_count = df_resampled.isna().sum().sum()
    
    if missing_count > MAX_MISSING_VALUES:
        # print(f"Missing count:{missing_count} for date: {dates_str}")
        return None

    # 5. INTERPOLATION (Inside and at the edges)
    for col in expected_metrics:
        df_resampled[col] = (
            df_resampled[col]
            .interpolate(method="linear")
            .ffill()  # In case the last value is before 23:55
            .bfill()  # In case the first value is after 00:00
        )
    return df_resampled


def build_dataset(start_date: date, end_date: date, db_path: Path) -> tuple[np.ndarray, list[str]]:
    """Stack the daily matrices from start_date (included) to end_date (excluded).

    Return a float32 array of shape (n_days, 288, 4) and the matching 'YYYY-MM-DD' dates.
    Days rejected by build_daily_matrix() are skipped.
    """
    result = []
    current = start_date
    all_dates = []

    connection = sqlite3.connect(db_path)

    while current < end_date:
        r = build_daily_matrix(current.isoformat(), connection)
        if r is not None:
            all_dates.append(current.isoformat())
            result.append(r.values)
            
        current = current + timedelta(days=1)

    connection.close()

    final = np.stack(result, dtype=np.float32) # Conversion to float32, better for PyTorch
    return final, all_dates


# ----------------------------------------- #
# ---Features for the scikit-learn model--- #
# ----------------------------------------- #


def build_tabular_features(array: np.ndarray) -> np.ndarray:
    """Summarize each day as 16 features: mean, std, min, max of each of the 4 channels.

    array has shape (n_days, 288, 4); return shape (n_days, 16), blocks in that order.
    """
    mean_vals = array.mean(axis=1)
    std_vals = array.std(axis=1)
    min_vals = array.min(axis=1)
    max_vals = array.max(axis=1)

    features = np.concatenate([mean_vals, std_vals, min_vals, max_vals], axis=1)
    return features
    

if __name__ == "__main__":
    start_date = date(2026, 3, 1)
    end_date = date.today()
    final, all_dates = build_dataset(start_date, end_date, DB_PATH)

    print(final.shape)