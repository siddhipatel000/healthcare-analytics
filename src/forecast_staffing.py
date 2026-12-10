"""Forecast Q1 2026 ER arrivals and inpatient bed census per hospital, then turn the
ER forecast into a nurse schedule and the census forecast into a bed-capacity warning.

Model: per-hospital regression on log(demand) with trend, weekday and yearly seasonality
(Fourier terms), with an 80% prediction interval from back-test residuals. Back-tested on
Q4 2025 against a seasonal-naive baseline (same weekday last year).
"""
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from config import (BACKTEST_CUTOFF, CHARTS, DB_PATH, ED_MIN_NURSES_PER_SHIFT, ED_PATIENTS_PER_NURSE_SHIFT,
                    FORECAST_END, FORECAST_START, HISTORY_START, REPORTS, SQL_RESULTS, TARGET_OCCUPANCY)

plt.style.use("seaborn-v0_8-whitegrid")
PALETTE = ["#2563eb", "#f59e0b", "#10b981", "#dc2626", "#8b5cf6"]


def features(dates):
    d = pd.DatetimeIndex(dates)
    t = (d - pd.Timestamp(HISTORY_START)).days.to_numpy() / 365.25
    X = {"t": t}
    for k in range(1, 7):
        X[f"dow_{k}"] = (d.dayofweek == k).astype(float)
    for k in (1, 2, 3):
        X[f"sin{k}"], X[f"cos{k}"] = np.sin(2 * np.pi * k * t), np.cos(2 * np.pi * k * t)
    return pd.DataFrame(X)


def fit_predict(train_dates, y, future_dates):
    m = Ridge(alpha=0.3).fit(features(train_dates), np.log1p(y))
    return np.expm1(m.predict(features(future_dates))), np.log1p(y) - m.predict(features(train_dates))


def seasonal_naive(series, future_dates):
    return series.reindex(pd.DatetimeIndex(future_dates) - pd.Timedelta(days=364)).to_numpy()


def wape(a, f):
    return 100 * np.abs(a - f).sum() / a.sum()


def run(series_by_hosp, label):
    """series_by_hosp: DataFrame (date index, one column per hospital)."""
    rows, preds, test_res = [], [], []
    test_idx = series_by_hosp.index[series_by_hosp.index > BACKTEST_CUTOFF]
    train = series_by_hosp[series_by_hosp.index <= BACKTEST_CUTOFF]
    for h in series_by_hosp.columns:
        f, _ = fit_predict(train.index, train[h].to_numpy(), test_idx)
        actual = series_by_hosp.loc[test_idx, h].to_numpy()
        test_res.append(np.log1p(actual) - np.log1p(f))
        rows.append({"series": label, "hospital": h, "model_WAPE_pct": wape(actual, f),
                     "seasonal_naive_WAPE_pct": wape(actual, seasonal_naive(series_by_hosp[h], test_idx))})
    lo_q, hi_q = np.quantile(np.concatenate(test_res), [0.10, 0.90])   # 80% interval from back-test errors

    fut = pd.date_range(FORECAST_START, FORECAST_END)
    for h in series_by_hosp.columns:
        f, _ = fit_predict(series_by_hosp.index, series_by_hosp[h].to_numpy(), fut)
        preds.append(pd.DataFrame({"date": fut.date, "hospital": h, "forecast": f.round(1),
                                   "low_80": (np.expm1(np.log1p(f) + lo_q)).round(1),
                                   "high_80": (np.expm1(np.log1p(f) + hi_q)).round(1)}))
    return pd.DataFrame(rows).round(2), pd.concat(preds, ignore_index=True)


def nurse_plan(er_fc, ed_hist):
    # core staff covers expected demand; on-call staff covers the gap to the 80% upper bound (surge days)
    per_shift = np.maximum(np.ceil(er_fc.forecast / 2 / ED_PATIENTS_PER_NURSE_SHIFT), ED_MIN_NURSES_PER_SHIFT)
    surge = np.maximum(np.ceil(er_fc.high_80 / 2 / ED_PATIENTS_PER_NURSE_SHIFT), ED_MIN_NURSES_PER_SHIFT) - per_shift
    er_fc = er_fc.assign(nurses_per_shift=per_shift.astype(int), nurse_shifts_per_day=(2 * per_shift).astype(int),
                         on_call_nurses_per_shift=surge.astype(int))
    # compare with what was scheduled in the same weeks last year
    last = ed_hist[(ed_hist.date >= "2025-01-01") & (ed_hist.date <= "2025-03-31")].groupby(
        "hospital_name").nurses_on_duty.mean()
    plan = er_fc.groupby("hospital").agg(avg_daily_arrivals=("forecast", "mean"),
                                         peak_daily_arrivals_80=("high_80", "max"),
                                         recommended_nurse_shifts_per_day=("nurse_shifts_per_day", "mean"),
                                         on_call_nurses_per_shift=("on_call_nurses_per_shift", "mean"))
    plan["scheduled_q1_2025"] = last
    plan["change_pct"] = 100 * (plan.recommended_nurse_shifts_per_day / plan.scheduled_q1_2025 - 1)
    plan.round(1).to_csv(REPORTS / "er_nurse_plan_q1_2026.csv")
    er_fc.to_csv(REPORTS / "er_forecast_daily_q1_2026.csv", index=False)
    return plan.round(1), er_fc


def bed_warning(census_fc, beds):
    c = census_fc.assign(beds=census_fc.hospital.map(beds))
    c["occupancy_forecast"] = c.forecast / c.beds
    c["occupancy_high_80"] = c.high_80 / c.beds
    c.round(3).to_csv(REPORTS / "census_forecast_daily_q1_2026.csv", index=False)
    w = c.groupby("hospital").agg(avg_occupancy_pct=("occupancy_forecast", lambda x: 100 * x.mean()),
                                  days_likely_over_85=("occupancy_forecast", lambda x: int((x > TARGET_OCCUPANCY).sum())),
                                  days_possibly_over_100=("occupancy_high_80", lambda x: int((x > 1).sum())),
                                  extra_beds_needed_at_peak=("high_80", "max"))
    w["extra_beds_needed_at_peak"] = np.maximum(np.ceil(w.extra_beds_needed_at_peak / TARGET_OCCUPANCY)
                                                - w.index.map(beds), 0)
    w.round(1).to_csv(REPORTS / "bed_capacity_warning_q1_2026.csv")
    return w.round(1), c


def plot(er_hist, er_fc, census_hist, census_fc):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    for ax, hist, fc, title in [(axes[0], er_hist, er_fc, "ER arrivals per day (all hospitals)"),
                                (axes[1], census_hist, census_fc, "Inpatients in bed (all hospitals)")]:
        h = hist[hist.index >= "2025-07-01"].sum(axis=1)
        f = fc.groupby("date")[["forecast", "low_80", "high_80"]].sum()
        f.index = pd.to_datetime(f.index)
        ax.plot(h.index, h, color="#111827", lw=1, label="Actual")
        ax.plot(f.index, f.forecast, color=PALETTE[0], lw=1.4, label="Forecast")
        ax.fill_between(f.index, f.low_80, f.high_80, color=PALETTE[0], alpha=0.18, label="80% range")
        ax.set(title=title); ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout(); fig.savefig(CHARTS / "forecasts_q1_2026.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    con = sqlite3.connect(DB_PATH)
    ed = pd.read_sql("SELECT e.*, h.hospital_name FROM ed_daily e JOIN hospitals h USING (hospital_id)",
                     con, parse_dates=["date"])
    beds = pd.read_sql("SELECT hospital_name, beds FROM hospitals", con).set_index("hospital_name").beds
    er = ed.pivot(index="date", columns="hospital_name", values="arrivals")
    occ = pd.read_csv(SQL_RESULTS / "daily_occupancy.csv", parse_dates=["date"])
    census = occ[occ.date >= "2024-01-15"].pivot(index="date", columns="hospital_name", values="census")

    bt_er, er_fc = run(er, "ER arrivals")
    bt_cen, cen_fc = run(census, "Bed census")
    backtest = pd.concat([bt_er, bt_cen])
    backtest.to_csv(REPORTS / "forecast_backtest.csv", index=False)
    plan, er_fc = nurse_plan(er_fc, ed)
    warn, cen_fc = bed_warning(cen_fc, beds)
    plot(er, er_fc, census, cen_fc)

    pd.set_option("display.width", 200)
    print(backtest.groupby("series")[["model_WAPE_pct", "seasonal_naive_WAPE_pct"]].mean().round(1))
    print("\nER nurse plan Q1 2026:\n", plan)
    print("\nBed capacity warning Q1 2026:\n", warn)
