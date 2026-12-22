"""
database.py -- SQLite schema and storage helpers.

Goal: centralize all direct database access so no other script writes raw
SQL of its own; defines the three tables (daily_summary, timeseries_data,
activities) and some helper functions.

How: using sqlite3. Each helper opens and closes its own
connection; metric name constants avoid typos across files.
"""

import json
import sqlite3
from pathlib import Path
from typing import Any

DB_PATH = Path("data") / "garmin_data.db"

# Constants for metric names
METRIC_HEART_RATE = "heart_rate"
METRIC_STRESS = "stress"
METRIC_BODY_BATTERY = "body_battery"
METRIC_RESPIRATION = "respiration"
METRIC_SLEEP_MOVEMENT = "sleep_movement"
METRIC_SLEEP_STAGE = "sleep_stage"

# One row per Garmin activity (workout). This list is the single source of truth for the
# table: both the CREATE TABLE statement and the upsert statement are generated from it,
# so they can never drift apart. Units are part of the column names:
# m = meters, s = seconds, mps = meters per second, spm = steps per minute, c = Celsius.
ACTIVITY_COLUMNS = [
    # Identity and timing
    ("activity_id", "INTEGER PRIMARY KEY"),  # Garmin's activityId
    ("activity_name", "TEXT"),
    ("activity_type", "TEXT NOT NULL"),  # Garmin typeKey: running, cycling, swimming...
    ("start_time_local", "TEXT NOT NULL"),  # 'YYYY-MM-DD HH:MM:SS' in the watch's local time
    ("start_date", "TEXT NOT NULL"),  # 'YYYY-MM-DD', same format as daily_summary.date (join key)
    # Volume
    ("distance_m", "REAL"),
    ("duration_s", "REAL"),  # timer time (pauses excluded)
    ("elapsed_duration_s", "REAL"),  # wall-clock time (pauses included)
    ("calories", "REAL"),
    # Terrain and speed
    ("elevation_gain_m", "REAL"),
    ("elevation_loss_m", "REAL"),
    ("min_elevation_m", "REAL"),
    ("max_elevation_m", "REAL"),
    ("avg_speed_mps", "REAL"),
    ("max_speed_mps", "REAL"),
    # Heart rate (time in zones is only available from late 2024 on)
    ("avg_hr", "INTEGER"),
    ("max_hr", "INTEGER"),
    ("hr_zone_1_s", "REAL"),
    ("hr_zone_2_s", "REAL"),
    ("hr_zone_3_s", "REAL"),
    ("hr_zone_4_s", "REAL"),
    ("hr_zone_5_s", "REAL"),
    # Running form
    ("avg_run_cadence_spm", "REAL"),
    ("max_run_cadence_spm", "REAL"),
    ("steps", "INTEGER"),
    ("avg_stride_length_cm", "REAL"),
    # Training load and effect
    ("training_load", "REAL"),
    ("aerobic_training_effect", "REAL"),
    ("anaerobic_training_effect", "REAL"),
    ("training_effect_label", "TEXT"),
    ("vo2max", "REAL"),
    ("intensity_minutes_moderate", "INTEGER"),
    ("intensity_minutes_vigorous", "INTEGER"),
    # Weather
    ("min_temperature_c", "REAL"),
    ("max_temperature_c", "REAL"),
    # Swimming (kept for later, mostly empty for other sports)
    ("avg_swim_cadence_spm", "REAL"),
    ("avg_swolf", "REAL"),
    ("active_lengths", "INTEGER"),
    ("pool_length_cm", "REAL"),
    ("strokes", "INTEGER"),
    ("avg_strokes", "REAL"),
]
ACTIVITY_FIELDS = [name for name, _ in ACTIVITY_COLUMNS]

# Upsert = "insert, or if this activity_id already exists, overwrite the row with the new values".
# `excluded` is SQLite's name for the row we tried to insert. updated_at is set by the database itself.
_ACTIVITY_WRITTEN_COLUMNS = ACTIVITY_FIELDS + ["raw_json", "updated_at"]
_UPSERT_ACTIVITY_SQL = (
    f"INSERT INTO activities ({', '.join(_ACTIVITY_WRITTEN_COLUMNS)}) "
    f"VALUES ({', '.join(['?'] * (len(ACTIVITY_FIELDS) + 1))}, datetime('now')) "
    "ON CONFLICT(activity_id) DO UPDATE SET "
    + ", ".join(f"{col} = excluded.{col}" for col in _ACTIVITY_WRITTEN_COLUMNS if col != "activity_id")
)


def create_schema(db_path: Path) -> None:
    """Create the three tables and the activities index if they do not already exist"""
    db_path.parent.mkdir(parents=True, exist_ok=True)  # Create the directory if it does not already exist

    connection = sqlite3.connect(db_path)
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS daily_summary (
            date TEXT PRIMARY KEY,
            steps INTEGER,
            calories REAL,
            distance_meters REAL,
            resting_hr INTEGER,
            min_hr INTEGER,
            max_hr INTEGER,
            avg_stress INTEGER,
            max_stress INTEGER,
            body_battery_charged INTEGER,
            body_battery_drained INTEGER,
            body_battery_highest INTEGER,
            body_battery_lowest INTEGER,
            body_battery_at_wake INTEGER,
            avg_respiration REAL,
            sleep_score INTEGER,
            sleep_time_seconds INTEGER,
            deep_sleep_seconds INTEGER,
            light_sleep_seconds INTEGER,
            rem_sleep_seconds INTEGER,
            awake_sleep_seconds INTEGER,
            body_battery_change INTEGER,
            vo2max REAL,
            training_load_weekly REAL,
            training_status INTEGER,
            intensity_minutes_moderate INTEGER,
            intensity_minutes_vigorous INTEGER,
            extracted INTEGER DEFAULT 0
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS timeseries_data (
            date TEXT,
            metric TEXT,
            timestamp INTEGER,
            value REAL,
            FOREIGN KEY (date) REFERENCES daily_summary(date),
            UNIQUE(date, metric, timestamp)
        )
    """)

    # Columns come from ACTIVITY_COLUMNS; raw_json keeps the full
    # API response so we can add a column later without calling Garmin again.
    activity_columns_sql = ",\n            ".join(f"{name} {sql_type}" for name, sql_type in ACTIVITY_COLUMNS)
    cursor.execute(f"""
        CREATE TABLE IF NOT EXISTS activities (
            {activity_columns_sql},
            raw_json TEXT,
            updated_at TEXT
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_activities_start_date ON activities(start_date)")

    connection.commit()
    connection.close()
    print(f"Schema ready in '{db_path}'")


def ensure_daily_row(db_path: Path, day_date: str) -> None:
    """Make sure a daily_summary row exists for this date, so timeseries
    inserts never violate the foreign key, even if some endpoint fails
    """
    connection = sqlite3.connect(db_path)
    cursor = connection.cursor()
    cursor.execute(
        "INSERT OR IGNORE INTO daily_summary (date) VALUES (?)", (day_date,)
    )
    connection.commit()
    connection.close()


def update_daily_summary(db_path: Path, day_date: str, fields: dict[str, Any]) -> None:
    """Update only the given columns (a dict of column_name: value) for one date"""
    if not fields:
        return
    connection = sqlite3.connect(db_path)
    cursor = connection.cursor()

    set_clause = ", ".join(f"{column} = ?" for column in fields)
    values = list(fields.values()) + [day_date]

    cursor.execute(f"UPDATE daily_summary SET {set_clause} WHERE date = ?", values)
    connection.commit()
    connection.close()


def insert_timeseries(db_path: Path, day_date: str, metric: str, points: list[dict[str, Any]], time_key: str, value_key: str) -> int:
    """Insert raw Garmin points as timeseries rows; rows already stored are ignored.

    Each point is a dict with the timestamp under time_key and the value under
    value_key. Return the number of points given (not the number actually inserted).
    """
    rows = [(day_date, metric, point[time_key], point[value_key]) for point in points]
    if not rows:
        return 0

    connection = sqlite3.connect(db_path)
    cursor = connection.cursor()
    cursor.executemany(
        "INSERT OR IGNORE INTO timeseries_data (date, metric, timestamp, value) VALUES (?, ?, ?, ?)",
        rows,
    )
    connection.commit()
    connection.close()
    return len(rows)


def is_day_already_extracted(db_path: Path, day_date: str) -> bool:
    """Return True if the day has a daily_summary row flagged as extracted."""
    connection = sqlite3.connect(db_path)
    cursor = connection.cursor()
    cursor.execute("SELECT extracted FROM daily_summary WHERE date = ?", (day_date,))
    result = cursor.fetchone()
    connection.close()
    return result is not None and result[0] == 1


def upsert_activities(db_path: Path, records: list[tuple[dict[str, Any], dict[str, Any]]]) -> int:
    """Insert or update activities. `records` is a list of (fields, raw_activity) pairs:
    - fields: dict {column_name: value}, keys must be in ACTIVITY_FIELDS (missing keys become NULL)
    - raw_activity: the untouched dict returned by Garmin, stored as JSON in raw_json
    The whole row is overwritten when the activity already exists, because Garmin may
    recompute fields (training load, VO2max) or the user may rename the activity.
    All rows are written in one transaction: either everything is saved or nothing is.
    Return the number of rows written.
    """
    rows = []
    for fields, raw_activity in records:
        unknown = set(fields) - set(ACTIVITY_FIELDS)
        if unknown:  # catches typos in the Garmin -> column mapping instead of silently dropping data
            raise ValueError(f"Unknown activity column(s): {sorted(unknown)}")
        rows.append([fields.get(name) for name in ACTIVITY_FIELDS] + [json.dumps(raw_activity)])
    if not rows:
        return 0

    connection = sqlite3.connect(db_path)
    try:
        connection.executemany(_UPSERT_ACTIVITY_SQL, rows)
        connection.commit()
    finally:
        connection.close()
    return len(rows)


def get_last_activity_date(db_path: Path) -> str | None:
    """Return the most recent start_date ('YYYY-MM-DD') in the activities table, or None if empty."""
    connection = sqlite3.connect(db_path)
    cursor = connection.cursor()
    cursor.execute("SELECT MAX(start_date) FROM activities")
    result = cursor.fetchone()
    connection.close()
    return result[0]


def count_activities(db_path: Path) -> int:
    """Return the number of rows in the activities table"""
    connection = sqlite3.connect(db_path)
    cursor = connection.cursor()
    cursor.execute("SELECT COUNT(*) FROM activities")
    result = cursor.fetchone()
    connection.close()
    return result[0]