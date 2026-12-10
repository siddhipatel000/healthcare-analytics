"""Load the raw CSVs into SQLite and run every query in sql/kpi_queries.sql."""
import re
import sqlite3

import pandas as pd

from config import DB_PATH, HISTORY_END, HISTORY_START, RAW, SQL_DIR, SQL_RESULTS

TABLES = ["hospitals", "patients", "admissions", "ed_daily", "appointments"]


def build():
    con = sqlite3.connect(DB_PATH)
    con.executescript((SQL_DIR / "schema.sql").read_text())
    for t in TABLES:
        pd.read_csv(RAW / f"{t}.csv").to_sql(t, con, if_exists="append", index=False)
    d = pd.date_range(HISTORY_START, HISTORY_END)
    pd.DataFrame({"date": d.date, "year": d.year, "month": d.month, "weekday": d.dayofweek}).to_sql(
        "dim_date", con, if_exists="append", index=False)
    con.commit()
    return con


def run_queries(con):
    text = (SQL_DIR / "kpi_queries.sql").read_text()
    out = {}
    for name, body in re.findall(r"-- name: (\w+)\n(.*?)(?=-- name:|\Z)", text, flags=re.S):
        df = pd.read_sql(body.strip().rstrip(";"), con)
        df.to_csv(SQL_RESULTS / f"{name}.csv", index=False)
        out[name] = df
        print(f"{name}: {len(df)} rows")
    return out


if __name__ == "__main__":
    con = build()
    for t in TABLES:
        print(t, f"{con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]:,}")
    res = run_queries(con)
    print("\n", res["readmissions_30d"].to_string(index=False))
    print("\n", res["high_cost_patients"].to_string(index=False))
