"""
precompute_training.py -- build the JSON file used by the training section of the web app.

Goal: write the daily training table to a JSON file the Lambda only has to read
(per-session details will come later).

How: build_daily_training() -> round -> NaN becomes null -> dates become 'YYYY-MM-DD' strings
-> data/training_precomputed.json (read by api.py).
"""

import json
from datetime import datetime
from pathlib import Path
from datetime import timezone

from src.database import DB_PATH
from src.training.daily import build_daily_training

OUTPUT_PATH = Path("data/training_precomputed.json")


def main() -> None:
    """Build the daily training table and write it to OUTPUT_PATH as JSON."""
    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    daily = build_daily_training(DB_PATH)
    daily = daily.round(2)
    daily = daily.astype(object).where(daily.notna(), None)  # JSON has no NaN: None becomes null
    daily.index = daily.index.strftime("%Y-%m-%d")           # Timestamp -> "YYYY-MM-DD" string

    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "days": daily.to_dict(orient="index"),
    }
    OUTPUT_PATH.write_text(json.dumps(output, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(daily)} days to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()