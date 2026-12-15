"""Make src/ importable and give tests access to the database and reports.

Run the pipeline first (python src/run_all.py); CI does this before pytest.
"""
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import DB_PATH, REPORTS, SQL_RESULTS  # noqa: E402


@pytest.fixture(scope="session")
def con():
    if not DB_PATH.exists():
        pytest.skip("database missing: run `python src/run_all.py` first")
    return sqlite3.connect(DB_PATH)


@pytest.fixture(scope="session")
def report():
    return lambda name: pd.read_csv(REPORTS / name)


@pytest.fixture(scope="session")
def sql_result():
    return lambda name: pd.read_csv(SQL_RESULTS / name)
