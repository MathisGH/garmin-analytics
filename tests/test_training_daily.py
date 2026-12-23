"""
test_training_daily.py -- tests for src/training/daily.py

Goal: guarantee that
- rest days are present, with 0 sessions and 0 training load;
- the night ending on day D+1 is attached to the training day D;
- a session after the last day of daily_summary is not lost.

How: temporary database with a few activities and daily_summary rows (make_db below).
"""

import sqlite3
from pathlib import Path

import pandas as pd

from src.database import create_schema, upsert_activities
from src.training.daily import build_daily_training


def make_db(tmp_path: Path, activities: list[tuple[int, str, float]], sleeps: list[tuple[str, int]]) -> Path:
    """activities: list of (activity_id, 'YYYY-MM-DD', training_load); sleeps: list of (date, sleep_score)"""
    db_path = tmp_path / "data" / "test.db"
    create_schema(db_path)
    records = [
        ({"activity_id": activity_id, "activity_type": "running",
          "start_time_local": f"{day} 08:00:00", "start_date": day,
          "duration_s": 3000.0, "training_load": load}, {})
        for activity_id, day, load in activities
    ]
    upsert_activities(db_path, records)
    con = sqlite3.connect(db_path)
    con.executemany("INSERT INTO daily_summary (date, sleep_score, sleep_time_seconds) VALUES (?, ?, ?)",
                    [(day, score, 28000) for day, score in sleeps])
    con.commit()
    con.close()
    return db_path


def test_rest_day_is_zero(tmp_path):
    activities = [(1, "2026-01-05", 150), (2, "2026-01-07", 200)]
    sleeps = [("2026-01-05", 81), ("2026-01-06", 85), ("2026-01-07", 75)]
    db_path = make_db(tmp_path=tmp_path, activities=activities, sleeps=sleeps)

    daily = build_daily_training(db_path)

    assert daily.loc[pd.Timestamp("2026-01-06"), "n_sessions"] == 0
    assert daily.loc[pd.Timestamp("2026-01-06"), "total_training_load"] == 0


def test_next_night_is_attached_to_training_day(tmp_path):  # Making sure the shift is working for the sleep score
    activities = [(1, "2026-01-05", 150), (2, "2026-01-07", 200)]
    sleeps = [("2026-01-05", 81), ("2026-01-06", 85), ("2026-01-07", 75)]
    db_path = make_db(tmp_path=tmp_path, activities=activities, sleeps=sleeps)

    daily = build_daily_training(db_path)

    assert daily.loc[pd.Timestamp("2026-01-06"), "next_night_sleep_score"] == 75
    assert daily.loc[pd.Timestamp("2026-01-05"), "next_night_sleep_score"] == 85


def test_session_after_last_sleep_day_is_kept(tmp_path):
    activities = [(1, "2026-01-05", 150), (2, "2026-01-12", 200)]  # Jan 12 is after the last sleep date
    sleeps = [("2026-01-05", 81), ("2026-01-06", 85)]
    db_path = make_db(tmp_path=tmp_path, activities=activities, sleeps=sleeps)
    daily = build_daily_training(db_path)

    assert daily.loc[pd.Timestamp("2026-01-12"), "n_sessions"] == 1