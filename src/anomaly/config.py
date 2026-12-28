"""
config.py -- Which is the latest version of the anomaly models (IF/AE)

Goal: Says which model generation is current.

How: 
"""

from pathlib import Path

MODEL_VERSION = "v3"
DATASET_PATH = Path("data") / f"dataset_normalized_{MODEL_VERSION}.npz"