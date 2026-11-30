"""
precompute_training.py -- build the JSON file used by the training section of the web app.

Goal: Preparing the JSON file with aggregated features so the Lambda function can read this file
(more detailed activities will come later)

How: using the build_daily_training function to import the data and few processing functions
"""

import json
from datetime import datetime
from pathlib import Path

from src.training.daily import build_daily_training
from src.database import DB_PATH



OUTPUT_PATH = Path("data/training_precomputed.json")

def main():
    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    daily = build_daily_training(DB_PATH)
    daily = daily.round(2)
    daily = daily.astype(object).where(daily.notna(), None)  # JSON has no NaN: None becomes null
    daily.index = daily.index.strftime("%Y-%m-%d")           # Timestamp -> "YYYY-MM-DD" string

    output = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "days": daily.to_dict(orient="index"),
    }
    OUTPUT_PATH.write_text(json.dumps(output, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()