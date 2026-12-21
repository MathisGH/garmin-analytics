"""
update_activities.py -- fetch new Garmin activities into the local database.

Goal: keep the activities table up to date, with no manual date handling.

How: makes sure the schema exists, authenticates (cached tokens), then calls
extract_activities(), which re-fetches from a few days before the last stored
activity (or from the watch start date on an empty table) and upserts.
"""

from src.auth import get_authenticated_client
from src.database import DB_PATH, create_schema
from src.extract import extract_activities


def main() -> None:
    """Create the schema if needed, then fetch and store new activities"""
    create_schema(DB_PATH)  # no-op when the tables already exist
    client = get_authenticated_client()
    extract_activities(client, DB_PATH)


if __name__ == "__main__":
    main()