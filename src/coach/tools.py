"""
tools.py -- functions the coach can call.

Goal: summarize the athlete's recent training and sleep as a small, JSON-friendly dictionary.

How: read the SQLite database, compute the metrics in pandas, return plain Python types.
"""

import sqlite3

import pandas as pd
from dotenv import load_dotenv
from google import genai

from src.coach.rag.search import search
from src.training.daily import build_daily_training

HARD_SESSION_QUANTILE = 0.80 # For "hard" sessions, we'll pick from the ones with the most training_load (80 percentile)
THRESHOLD_WINDOW_DAYS = 90
MAX_SESSIONS = 5
MAX_NIGHTS = 3


def _round(value, digits=1):
    """Convert a pandas/numpy number to a rounded float, or None if missing"""
    return None if pd.isna(value) else round(float(value), digits)


def _format_date(value):
    """Convert a Timestamp to 'Day YYYY-MM-DD', or None if missing"""
    return None if pd.isna(value) else value.strftime("%A %Y-%m-%d")


def get_recent_training(db_path, days=14):
    """Return a summary of recent training and sleep, as of the last available data."""
    con = sqlite3.connect(db_path)
    activities = pd.read_sql_query(
        "SELECT start_date, start_time_local, activity_type, duration_s, distance_m, training_load "
        "FROM activities",
        con, parse_dates=["start_date"],
    )
    summary = pd.read_sql_query(
        "SELECT date, sleep_score, sleep_time_seconds FROM daily_summary WHERE extracted = 1",
        con, parse_dates=["date"],
    )
    con.close()

    # Today's session can be stored before today's daily summary is extracted
    last_daily_date = summary["date"].max()
    as_of = pd.Series([last_daily_date, activities["start_date"].max()]).max()
    if pd.isna(as_of):
        raise ValueError("No data in the database")

    def window(n_days):
        """First day of an n-day window ending on as_of (both included)"""
        return as_of - pd.Timedelta(days=n_days - 1)

    daily_load = build_daily_training(db_path)["total_training_load"]
    load_7_days = daily_load.loc[window(7):as_of].sum()
    usual_weekly_load = daily_load.loc[window(28):as_of].sum() / 4
    if usual_weekly_load == 0:
        load_vs_usual_pct = None 
    else:
        load_vs_usual_pct = 100 * (load_7_days - usual_weekly_load) / usual_weekly_load # > 0 if higher than usual, < 0 if lower

    # Hard session: among the most demanding quarter of the recent sessions (last 90 days)
    reference = activities[activities["start_date"] >= window(THRESHOLD_WINDOW_DAYS)]
    threshold = reference["training_load"].quantile(HARD_SESSION_QUANTILE)
    hard_sessions = reference[reference["training_load"] >= threshold]

    recent = (
        activities[activities["start_date"] >= window(days)]
        .sort_values("start_time_local", ascending=False)
        .head(MAX_SESSIONS)
    )
    recent_sessions = [
        {
            "date": _format_date(row.start_date),
            "type": row.activity_type,
            "duration_min": _round(row.duration_s / 60),
            "distance_km": _round(row.distance_m / 1000, 2),
            "training_load": _round(row.training_load),
        }
        for row in recent.itertuples()
    ]

    nights = (
        summary.dropna(subset=["sleep_score"])
        .sort_values("date", ascending=False)
        .head(MAX_NIGHTS)
    )
    recent_sleep = [
        {
            "wake_up_date": _format_date(row.date),
            "sleep_score": _round(row.sleep_score, 0),
            "sleep_hours": _round(row.sleep_time_seconds / 3600),
        }
        for row in nights.itertuples()
    ]

    return {
        "as_of_date": _format_date(as_of),
        "last_daily_data_date": _format_date(last_daily_date),
        "load_last_7_days": _round(load_7_days),
        "usual_weekly_load": _round(usual_weekly_load),
        "load_vs_usual_pct": _round(load_vs_usual_pct),
        "hard_session_threshold": _round(threshold),
        "last_hard_session_date": _format_date(hard_sessions["start_date"].max()),
        "recent_sessions": recent_sessions,
        "recent_sleep": recent_sleep,
    }


def search_literature(client: genai.Client, query: str) -> list[dict]:
    """Return the passages the model needs to answer and cite them: source, pages, text."""
    return [
        {
            "source": result["source"],
            "pages": f"p.{result['page_start']}-{result['page_end']}",
            "text": result["text"],
        }
        for result in search(client, query, k=5)
    ]


if __name__ == "__main__":
    import json
    load_dotenv()
    client = genai.Client()

    print(json.dumps(search_literature(client, "Does polarized training improve VO2max?"), indent=2))