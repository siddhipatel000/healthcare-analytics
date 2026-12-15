"""Checks that the analysis, models and plans are consistent and sensible."""
import numpy as np
import pandas as pd

from config import ED_MIN_NURSES_PER_SHIFT, READMIT_TEST_END
from ml_models import readmission_frame


def test_sql_and_python_readmissions_agree(con, sql_result):
    """The SQL LEAD() query and the pandas feature code must flag the same readmissions."""
    a = readmission_frame(con)
    a = a[a.discharge_date <= READMIT_TEST_END]
    py = a.groupby("hospital_id").readmitted_30d.agg(["size", "sum"])
    names = pd.read_sql("SELECT hospital_id, hospital_name FROM hospitals", con).set_index("hospital_id")
    py = py.join(names).set_index("hospital_name")
    sql = sql_result("readmissions_30d.csv").set_index("hospital_name")
    for hospital, row in sql.iterrows():
        assert row.discharges == py.loc[hospital, "size"], hospital
        assert row.readmissions == py.loc[hospital, "sum"], hospital


def test_models_beat_random(report):
    for name in ["readmission_model_comparison.csv", "noshow_model_comparison.csv"]:
        r = report(name)
        assert (r.AUC > 0.65).all(), name
        # the riskiest 10% should hold well over 10% of the events
        assert (r["Top-10% capture %"] > 20).all(), name


def test_no_show_model_is_calibrated_by_decile(report):
    d = report("noshow_by_risk_decile.csv")
    assert (d.no_show_rate - d.avg_predicted).abs().max() < 3
    assert d.no_show_rate.iloc[-1] > 3 * d.no_show_rate.iloc[0]


def test_fairness_check_covers_every_group(report):
    f = report("readmission_fairness.csv")
    assert set(f.group) == {"sex", "insurance", "age_band"}
    assert (f.AUC > 0.5).all()


def test_observed_to_expected_ratio_is_consistent(report):
    oe = report("readmission_observed_vs_expected.csv")
    assert np.allclose(oe.observed / oe.expected, oe.observed_to_expected, atol=0.01)


def test_worklist_is_december_and_ranked(report):
    w = report("followup_worklist_dec_2025.csv")
    assert len(w) > 0
    assert w.discharge_date.str.startswith("2025-12").all()
    assert w.readmission_risk_pct.is_monotonic_decreasing
    assert set(w.risk_tier) <= {"High", "Medium", "Low"}


def test_forecasts_beat_same_day_last_year(report):
    b = report("forecast_backtest.csv").groupby("series")[["model_WAPE_pct", "seasonal_naive_WAPE_pct"]].mean()
    assert (b.model_WAPE_pct < b.seasonal_naive_WAPE_pct).all()


def test_nurse_plan_never_below_minimum_crew(report):
    plan = report("er_nurse_plan_q1_2026.csv")
    assert (plan.recommended_nurse_shifts_per_day >= 2 * ED_MIN_NURSES_PER_SHIFT).all()
