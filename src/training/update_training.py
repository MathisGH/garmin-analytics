"""
update_training.py -- refresh the training section of the web app with the latest data.

Goal: after new days have been extracted, rebuild the training JSON and
publish it so the website shows the new activities.

How: runs precompute_training, uploads training_precomputed.json to S3,
then updates a Lambda environment variable to force a cold start (the API only reads
the file at import time).

Full refresh workflow: update_activities.py -> update_training.py

Usage: python -m src.training.update_training [--dry-run]
       --dry-run rebuilds the JSON locally but uploads nothing.
"""

import argparse
import subprocess
import sys
import time

import boto3

from src.training.precompute_training import OUTPUT_PATH

S3_BUCKET = "garmin-anomaly-mathisdurand-2026" # The one in the eu-north-1 region (change region and name later)
S3_KEY = "training_precomputed.json"
LAMBDA_FUNCTION_NAME = "garmin-anomaly-api"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Refresh the training section of the web app.")
    parser.add_argument("--dry-run", action="store_true", help="rebuild locally, upload nothing")
    args = parser.parse_args()

    # check=True stops the script if a step fails, so nothing is uploaded from a broken build
    print("--- Running src.training.precompute_training")
    subprocess.run([sys.executable, "-m", "src.training.precompute_training"], check=True)

    if args.dry_run:
        print("Dry run: nothing uploaded.")
        sys.exit() # Stops before the upload if 'dry_run' as an argument

    boto3.client("s3").upload_file(OUTPUT_PATH, S3_BUCKET, S3_KEY)
    print(f"Uploaded to s3://{S3_BUCKET}/{S3_KEY}")

    lambda_client = boto3.client("lambda")
    # Lambda accepts one configuration change at a time: wait if update_scores.py or update_sleep.py just made one
    lambda_client.get_waiter("function_updated").wait(FunctionName=LAMBDA_FUNCTION_NAME)
    lambda_client.update_function_configuration(
        FunctionName=LAMBDA_FUNCTION_NAME,
        Environment={"Variables": {"LAST_REFRESH": str(int(time.time()))}},
    )
    print("Lambda cold start triggered")