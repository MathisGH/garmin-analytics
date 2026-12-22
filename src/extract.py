"""
extract.py -- fetch and store Garmin data.

Goal: given an authenticated client, pull every metric we keep (daily summary,
sleep, training status, heart rate/stress/body battery/respiration timeseries,
workouts) and persist it via database.py.

How: extract_day() calls the relevant garminconnect endpoints for one day and
maps their JSON fields onto the SQLite schema. extract_activities() fetches the
workouts of a date range in one listing call, maps them with ACTIVITY_FIELD_MAP
and upserts them.
"""

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from garminconnect import Garmin

from src.database import (
    METRIC_BODY_BATTERY,
    METRIC_HEART_RATE,
    METRIC_RESPIRATION,
    METRIC_SLEEP_MOVEMENT,
    METRIC_SLEEP_STAGE,
    METRIC_STRESS,
    count_activities,
    ensure_daily_row,
    get_last_activity_date,
    insert_timeseries,
    update_daily_summary,
    upsert_activities,
)

# Activities of these Garmin types are not stored (not useful for training analysis)
EXCLUDED_ACTIVITY_TYPES = {"breathwork"}

FIRST_ACTIVITY_DATE = "2023-10-01"  # start of the very first full extraction
ACTIVITY_OVERLAP_DAYS = 7  # re-fetch the last days on each run to catch late syncs and recomputed fields

# Database column -> key in each dict returned by client.get_activities_by_date()
ACTIVITY_FIELD_MAP = {
    "activity_id": "activityId",
    "activity_name": "activityName",
    "distance_m": "distance",
    "duration_s": "duration",
    "elapsed_duration_s": "elapsedDuration",
    "calories": "calories",
    "elevation_gain_m": "elevationGain",
    "elevation_loss_m": "elevationLoss",
    "min_elevation_m": "minElevation",
    "max_elevation_m": "maxElevation",
    "avg_speed_mps": "averageSpeed",
    "max_speed_mps": "maxSpeed",
    "avg_hr": "averageHR",
    "max_hr": "maxHR",
    "hr_zone_1_s": "hrTimeInZone_1",
    "hr_zone_2_s": "hrTimeInZone_2",
    "hr_zone_3_s": "hrTimeInZone_3",
    "hr_zone_4_s": "hrTimeInZone_4",
    "hr_zone_5_s": "hrTimeInZone_5",
    "avg_run_cadence_spm": "averageRunningCadenceInStepsPerMinute",
    "max_run_cadence_spm": "maxDoubleCadence",
    "steps": "steps",
    "avg_stride_length_cm": "avgStrideLength",
    "training_load": "activityTrainingLoad",
    "aerobic_training_effect": "aerobicTrainingEffect",
    "anaerobic_training_effect": "anaerobicTrainingEffect",
    "training_effect_label": "trainingEffectLabel",
    "vo2max": "vO2MaxValue",
    "intensity_minutes_moderate": "moderateIntensityMinutes",
    "intensity_minutes_vigorous": "vigorousIntensityMinutes",
    "min_temperature_c": "minTemperature",
    "max_temperature_c": "maxTemperature",
    "avg_swim_cadence_spm": "averageSwimCadenceInStrokesPerMinute",
    "avg_swolf": "averageSwolf",
    "active_lengths": "activeLengths",
    "pool_length_cm": "poolLength",
    "strokes": "strokes",
    "avg_strokes": "avgStrokes",
}


def _to_epoch_ms(iso_str: str) -> int:
    """Convert an ISO timestamp string (GMT) to milliseconds since the Unix epoch."""
    return int(pd.Timestamp(iso_str).timestamp() * 1000)


def extract_day(client: Garmin, db_path: Path, day_date: str) -> None:
    """Fetch one day from Garmin and store it in the database.

    Writes the daily summary fields and the timeseries, then flags the day as
    extracted. day_date format: 'YYYY-MM-DD'.
    """
    ensure_daily_row(db_path, day_date)
    total_points = 0

    # Daily summary fields
    stats = client.get_stats_and_body(day_date)
    update_daily_summary(db_path, day_date, {
        "steps": stats.get("totalSteps"),
        "calories": stats.get("totalKilocalories"),
        "distance_meters": stats.get("totalDistanceMeters"),
        "resting_hr": stats.get("restingHeartRate"),
        "min_hr": stats.get("minHeartRate"),
        "max_hr": stats.get("maxHeartRate"),
        "avg_stress": stats.get("averageStressLevel"),
        "max_stress": stats.get("maxStressLevel"),
        "body_battery_charged": stats.get("bodyBatteryChargedValue"),
        "body_battery_drained": stats.get("bodyBatteryDrainedValue"),
        "body_battery_highest": stats.get("bodyBatteryHighestValue"),
        "body_battery_lowest": stats.get("bodyBatteryLowestValue"),
        "body_battery_at_wake": stats.get("bodyBatteryAtWakeTime"),
        "avg_respiration": stats.get("avgWakingRespirationValue"),
    })

    sleep_data = client.get_sleep_data(day_date)
    daily_sleep = sleep_data.get("dailySleepDTO")
    if daily_sleep and daily_sleep.get("sleepTimeSeconds"):
        update_daily_summary(db_path, day_date, {
            "sleep_score": daily_sleep.get("sleepScores", {}).get("overall", {}).get("value"),
            "sleep_time_seconds": daily_sleep.get("sleepTimeSeconds"),
            "deep_sleep_seconds": daily_sleep.get("deepSleepSeconds"),
            "light_sleep_seconds": daily_sleep.get("lightSleepSeconds"),
            "rem_sleep_seconds": daily_sleep.get("remSleepSeconds"),
            "awake_sleep_seconds": daily_sleep.get("awakeSleepSeconds"),
            "body_battery_change": sleep_data.get("bodyBatteryChange"),
        })

        total_points += insert_timeseries(
            db_path, day_date, METRIC_SLEEP_MOVEMENT,
            [{"t": _to_epoch_ms(p["startGMT"]), "v": p["activityLevel"]} for p in sleep_data.get("sleepMovement") or []],
            "t", "v",
        )
        total_points += insert_timeseries(
            db_path, day_date, METRIC_SLEEP_STAGE,
            [{"t": _to_epoch_ms(p["startGMT"]), "v": p["activityLevel"]} for p in sleep_data.get("sleepLevels") or []],
            "t", "v",
        )

    # Training status: nested under a dynamic device ID, so we grab the first device found
    training = client.get_training_status(day_date)
    vo2max_generic = (training.get("mostRecentVO2Max") or {}).get("generic") or {}
    vo2max = vo2max_generic.get("vo2MaxValue")
    load_map = (training.get("mostRecentTrainingLoadBalance") or {}).get("metricsTrainingLoadBalanceDTOMap") or {}
    status_map = (training.get("mostRecentTrainingStatus") or {}).get("latestTrainingStatusData") or {}
    first_load = next(iter(load_map.values()), {})
    first_status = next(iter(status_map.values()), {})
    update_daily_summary(db_path, day_date, {
        "vo2max": vo2max,
        "training_load_weekly": first_load.get("monthlyLoadAerobicLow"),
        "training_status": first_status.get("trainingStatus"),
    })

    intensity = client.get_intensity_minutes_data(day_date)
    update_daily_summary(db_path, day_date, {
        "intensity_minutes_moderate": intensity.get("moderateMinutes"),
        "intensity_minutes_vigorous": intensity.get("vigorousMinutes"),
    })

    # Timeseries
    hr_data = client.get_heart_rates(day_date)
    total_points += insert_timeseries(
        db_path, day_date, METRIC_HEART_RATE,
        [{"t": p[0], "v": p[1]} for p in hr_data.get("heartRateValues") or []],
        "t", "v",
    )

    stress_data = client.get_stress_data(day_date)
    total_points += insert_timeseries(
        db_path, day_date, METRIC_STRESS,
        [{"t": p[0], "v": p[1]} for p in stress_data.get("stressValuesArray") or [] if p[1] is not None and p[1] >= 0],
        "t", "v",
    )
    total_points += insert_timeseries(
        db_path, day_date, METRIC_BODY_BATTERY,
        [{"t": p[0], "v": p[2]} for p in stress_data.get("bodyBatteryValuesArray") or [] if p[2] is not None],
        "t", "v",
    )

    respiration_data = client.get_respiration_data(day_date)
    total_points += insert_timeseries(
        db_path, day_date, METRIC_RESPIRATION,
        [{"t": p[0], "v": p[1]} for p in respiration_data.get("respirationValuesArray") or [] if p[1] is not None and p[1] >= 0],
        "t", "v",
    )

    update_daily_summary(db_path, day_date, {"extracted": 1})  # flag the day as fully extracted (read by is_day_already_extracted)

    print(f"Extracted {day_date}: daily summary updated, {total_points} timeseries points")


def _map_activity(raw: dict[str, Any]) -> dict[str, Any]:
    """Turn one raw Garmin activity dict into a {column: value} dict for the activities table"""
    fields = {column: raw.get(garmin_key) for column, garmin_key in ACTIVITY_FIELD_MAP.items()}

    # The type is nested ({"activityType": {"typeKey": "running", ...}}); `or {}` protects against an explicit None
    fields["activity_type"] = (raw.get("activityType") or {}).get("typeKey")

    # Normalize 'YYYY-MM-DD HH:MM:SS' (or ISO 'YYYY-MM-DDTHH:MM:SS.0') so every row has the same format
    start_time = raw.get("startTimeLocal")
    if start_time:
        start_time = str(start_time).replace("T", " ")[:19]
    fields["start_time_local"] = start_time
    fields["start_date"] = start_time[:10] if start_time else None
    return fields


def extract_activities(client: Garmin, db_path: Path, start_date: str | None = None, end_date: str | None = None) -> int:
    """Fetch and store the activities between two dates (format: 'YYYY-MM-DD').
    By default: from a few days before the last stored activity (or from FIRST_ACTIVITY_DATE
    on an empty table) up to today. Safe to re-run: existing activities are updated, not duplicated.
    Returns the number of activities written.
    """
    if start_date is None:
        last_date = get_last_activity_date(db_path)
        if last_date is None:
            start_date = FIRST_ACTIVITY_DATE
        else:
            start_date = (date.fromisoformat(last_date) - timedelta(days=ACTIVITY_OVERLAP_DAYS)).isoformat()
    if end_date is None:
        end_date = date.today().isoformat()

    activities = client.get_activities_by_date(start_date, end_date)

    records = []
    for raw in activities:
        fields = _map_activity(raw)
        if fields["activity_type"] in EXCLUDED_ACTIVITY_TYPES or raw.get("manualActivity"):
            continue
        records.append((fields, raw))

    count_before = count_activities(db_path)
    written = upsert_activities(db_path, records)
    new_count = count_activities(db_path) - count_before
    print(
        f"Extracted activities {start_date} -> {end_date}: {written} upserted, "
        f"{new_count} new, {len(activities) - written} excluded"
    )
    return written