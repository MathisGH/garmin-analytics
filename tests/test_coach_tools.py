"""
test_coach_tools.py -- tests for src/coach/tools.py

Goal: check the recent training summary on a small synthetic database.

How: build a temporary database with two sessions and three daily rows, call the tool, compare.
"""

import sqlite3
from pathlib import Path

from src.coach.tools import get_recent_training
from src.database import create_schema, upsert_activities


def make_db(tmp_path: Path, activities: list[tuple[int, str, float]], daily_dates: list[str]) -> Path:
    """activities: list of (activity_id, 'YYYY-MM-DD', training_load); daily_dates: extracted days"""
    db_path = tmp_path / "data" / "test.db"
    create_schema(db_path)
    records = [
        ({"activity_id": activity_id, "activity_type": "running",
          "start_time_local": f"{day} 08:00:00", "start_date": day,
          "duration_s": 3000.0, "distance_m": 9000.0, "training_load": load}, {})
        for activity_id, day, load in activities
    ]
    upsert_activities(db_path, records)
    con = sqlite3.connect(db_path)
    con.executemany(
        "INSERT INTO daily_summary (date, sleep_score, sleep_time_seconds, extracted) VALUES (?, 80, 28000, 1)",
        [(day,) for day in daily_dates],
    )
    con.commit()
    con.close()
    return db_path


def test_recent_session_after_last_daily_row_is_kept(tmp_path):
    activities = [(1, "2026-01-10", 100), (2, "2026-01-12", 200)]
    db_path = make_db(tmp_path, activities, ["2026-01-09", "2026-01-10", "2026-01-11"])

    summary = get_recent_training(db_path)

    assert summary["last_daily_data_date"] == "Sunday 2026-01-11"
    assert summary["as_of_date"] == "Monday 2026-01-12"  # the session of Jan 12 is newer than the daily rows
    assert summary["load_last_7_days"] == 300.0
    assert summary["load_vs_usual_pct"] == 300.0