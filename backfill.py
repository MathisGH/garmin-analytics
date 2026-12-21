"""
backfill.py -- extract Garmin history into the local database.

Goal: walk every day from the watch's start date to yesterday and make sure
each one is extracted exactly once, resumable across runs.

How: loops over all dates, skips days already flagged 'extracted' in
daily_summary, calls extract_day() for the rest, with a small delay
between requests to stay under Garmin's rate limits.
"""

import time
from datetime import date, timedelta
from pathlib import Path

from garminconnect import Garmin

from src.auth import get_authenticated_client
from src.database import DB_PATH, create_schema, is_day_already_extracted
from src.extract import extract_day

START_DATE = date(2023, 10, 1)  # Approximately the date when I started to wear my Garmin watch (almost) everyday


def build_date_list(start: date, end: date) -> list[str]:
    """Return all dates from start (included) to end (excluded) as YYYY-MM-DD strings."""
    current_date = start
    all_dates = []

    while current_date < end:
        all_dates.append(current_date.isoformat())
        current_date = current_date + timedelta(days=1)

    return all_dates


def main(client: Garmin, path: Path, dates: list[str]) -> None:
    """Extract every date not yet extracted into the database at path, pausing between requests."""
    create_schema(path)

    success_count = 0
    skip_count = 0
    error_count = 0

    for day_date in dates:
        if is_day_already_extracted(path, day_date):
            skip_count += 1
            continue
        try:
            extract_day(client, path, day_date)
            success_count += 1
        except Exception as e:
            print(f"ERROR on {day_date}: {e}")
            error_count += 1
        time.sleep(0.5)

    # Failed days are not flagged as extracted, so the next run retries them.
    print(f"Done. Success: {success_count}, Skipped: {skip_count}, Errors: {error_count}")


if __name__ == "__main__":
    end_date = date.today()  # Excluding today (the day is not complete)
    dates = build_date_list(START_DATE, end_date)
    client = get_authenticated_client()
    main(client, DB_PATH, dates)