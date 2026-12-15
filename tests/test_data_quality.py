"""Data-quality checks on the generated hospital data warehouse."""
import pandas as pd


def test_row_counts(con):
    count = lambda t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    assert count("hospitals") == 5
    assert count("patients") == 60_000
    assert count("appointments") == 90_000
    assert count("admissions") > 25_000


def test_unique_keys(con):
    for table, key in [("patients", "patient_id"), ("admissions", "admission_id"),
                       ("appointments", "appointment_id")]:
        dupes = con.execute(f"SELECT COUNT(*) - COUNT(DISTINCT {key}) FROM {table}").fetchone()[0]
        assert dupes == 0, table
    dupes = con.execute("SELECT COUNT(*) FROM (SELECT date, hospital_id FROM ed_daily "
                        "GROUP BY 1, 2 HAVING COUNT(*) > 1)").fetchone()[0]
    assert dupes == 0


def test_every_admission_links_to_a_patient_and_hospital(con):
    orphans = con.execute("""
        SELECT COUNT(*) FROM admissions a
        LEFT JOIN patients p USING (patient_id)
        LEFT JOIN hospitals h ON h.hospital_id = a.hospital_id
        WHERE p.patient_id IS NULL OR h.hospital_id IS NULL""").fetchone()[0]
    assert orphans == 0


def test_length_of_stay_matches_dates(con):
    a = pd.read_sql("SELECT admit_date, discharge_date, los_days FROM admissions", con,
                    parse_dates=["admit_date", "discharge_date"])
    assert (a.discharge_date >= a.admit_date).all()
    assert ((a.discharge_date - a.admit_date).dt.days == a.los_days).all()


def test_no_missing_or_negative_values(con):
    a = pd.read_sql("SELECT los_days, total_cost FROM admissions", con)
    e = pd.read_sql("SELECT arrivals, nurses_on_duty, avg_wait_minutes FROM ed_daily", con)
    for d in (a, e):
        assert not d.isna().any().any()
        assert (d >= 0).all().all()


def test_no_show_rate_is_realistic(con):
    rate = con.execute("SELECT AVG(no_show) FROM appointments").fetchone()[0]
    assert 0.10 < rate < 0.30
