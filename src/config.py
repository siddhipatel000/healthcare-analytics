"""Shared paths and assumptions for the hospital analytics project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "health.db"
SQL_DIR = ROOT / "sql"
OUT = ROOT / "output"
CHARTS = OUT / "charts"
REPORTS = OUT / "reports"
SQL_RESULTS = OUT / "sql_results"

HISTORY_START, HISTORY_END = "2024-01-01", "2025-12-31"
FORECAST_START, FORECAST_END = "2026-01-01", "2026-03-31"
BACKTEST_CUTOFF = "2025-09-30"
ANALYSIS_YEAR = 2025

# Readmission model: train on earlier discharges, test on later ones (time-based split).
READMIT_TRAIN_END = "2025-05-31"
READMIT_TEST_END = "2025-11-30"   # later discharges don't have a full 30-day follow-up yet

# ER staffing standard: patients one nurse can handle per 12-hour shift, minimum nurses per shift
ED_PATIENTS_PER_NURSE_SHIFT = 12
ED_MIN_NURSES_PER_SHIFT = 4
TARGET_OCCUPANCY = 0.85

for p in (RAW, CHARTS, REPORTS, SQL_RESULTS):
    p.mkdir(parents=True, exist_ok=True)
