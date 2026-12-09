"""Shared paths and settings for the H1BCompass pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"            # put the DOL / Kaggle LCA files here
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"

# Only H-1B filings are kept (drops E-3, H-1B1 etc.)
VISA_CLASSES = {"H-1B"}

# Year handling
# The test year defaults to the latest year in the data (e.g. 2024).
# Everything before it is used for training, so the model never sees the future.
TEST_YEAR = None
MIN_HISTORY_YEARS = 1                      # a target year needs at least this many past years

# Employer must have at least this many total past filings to be scored
MIN_PAST_FILINGS = 1

RANDOM_STATE = 42

for d in (RAW_DIR, PROCESSED_DIR, OUTPUT_DIR):
    d.mkdir(parents=True, exist_ok=True)
