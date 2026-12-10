"""Hospital performance analysis: length of stay (risk-adjusted), cost, bed occupancy,
emergency department pressure and a hospital quality scorecard."""
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from config import ANALYSIS_YEAR, CHARTS, DB_PATH, REPORTS, SQL_RESULTS, TARGET_OCCUPANCY

plt.style.use("seaborn-v0_8-whitegrid")
BLUE, ORANGE, RED, GREY = "#2563eb", "#f59e0b", "#dc2626", "#9ca3af"
PALETTE = ["#2563eb", "#f59e0b", "#10b981", "#dc2626", "#8b5cf6"]


def load():
    con = sqlite3.connect(DB_PATH)
    adm = pd.read_sql("SELECT a.*, p.age, p.sex, p.insurance, p.chronic_conditions, h.hospital_name "
                      "FROM admissions a JOIN patients p USING (patient_id) JOIN hospitals h USING (hospital_id)",
                      con, parse_dates=["admit_date", "discharge_date"])
    ed = pd.read_sql("SELECT e.*, h.hospital_name FROM ed_daily e JOIN hospitals h USING (hospital_id)",
                     con, parse_dates=["date"])
    hospitals = pd.read_sql("SELECT * FROM hospitals", con)
    return adm, ed, hospitals


def short(name):
    return name.split()[0]


# ---------------------------------------------------------------- length of stay & cost
def los_analysis(adm):
    """Risk-adjusted LOS: compare each hospital's actual stays with what its patient mix predicts."""
    X = pd.get_dummies(adm[["department", "admission_type", "insurance"]], drop_first=True).astype(float)
    X["age"], X["chronic"] = adm.age, adm.chronic_conditions
    model = LinearRegression().fit(X, np.log(adm.los_days))
    adm = adm.assign(expected_los=np.exp(model.predict(X)) * np.exp(np.var(np.log(adm.los_days) - model.predict(X)) / 2))
    yr = adm[adm.admit_date.dt.year == ANALYSIS_YEAR]
    out = yr.groupby("hospital_name").agg(admissions=("admission_id", "count"), avg_los=("los_days", "mean"),
                                          expected_los=("expected_los", "mean"), avg_cost=("total_cost", "mean"))
    out["los_index"] = out.avg_los / out.expected_los          # >1 = longer than its patient mix explains
    out["excess_bed_days"] = (yr.los_days - yr.expected_los).groupby(yr.hospital_name).sum()
    avg_daily_cost = (yr.total_cost.sum() / yr.los_days.sum())
    out["excess_cost_estimate"] = out.excess_bed_days.clip(lower=0) * avg_daily_cost * 0.6  # marginal cost ~60%
    out = out.round(2).sort_values("los_index", ascending=False)
    out.to_csv(REPORTS / "los_risk_adjusted_by_hospital.csv")

    dept = pd.read_csv(SQL_RESULTS / "los_cost_by_department.csv").sort_values("total_cost_millions")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].barh(dept.department, dept.total_cost_millions, color=BLUE)
    axes[0].set(title=f"Inpatient cost by department, {ANALYSIS_YEAR}", xlabel="$ millions")
    o = out.sort_values("los_index")
    axes[1].barh([short(n) for n in o.index], o.los_index, color=[RED if v > 1.05 else BLUE for v in o.los_index])
    axes[1].axvline(1, color="black", lw=0.8)
    axes[1].set(title="Risk-adjusted length of stay (1.0 = expected)", xlabel="Actual ÷ expected LOS")
    fig.tight_layout(); fig.savefig(CHARTS / "los_and_cost.png", dpi=120); plt.close(fig)
    return out


# ---------------------------------------------------------------- bed occupancy
def occupancy_analysis():
    occ = pd.read_csv(SQL_RESULTS / "daily_occupancy.csv", parse_dates=["date"])
    occ = occ[occ.date >= "2024-01-15"]                      # skip warm-up (patients admitted before 2024)
    piv = occ.pivot(index="date", columns="hospital_name", values="occupancy")
    summary = pd.DataFrame({
        "avg_occupancy_pct": 100 * piv[piv.index.year == ANALYSIS_YEAR].mean(),
        "peak_occupancy_pct": 100 * piv[piv.index.year == ANALYSIS_YEAR].max(),
        "days_over_target": (piv[piv.index.year == ANALYSIS_YEAR] > TARGET_OCCUPANCY).sum(),
        "days_over_100pct": (piv[piv.index.year == ANALYSIS_YEAR] > 1.0).sum()}).round(1)
    summary.sort_values("days_over_target", ascending=False).to_csv(REPORTS / "occupancy_summary.csv")

    weekly = piv.resample("W").mean()
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for (name, s), c in zip(weekly.items(), PALETTE):
        ax.plot(s.index, 100 * s, label=short(name), color=c, lw=1.4)
    ax.axhline(100 * TARGET_OCCUPANCY, color=RED, ls="--", lw=1, label="85% target")
    ax.set(title="Weekly average bed occupancy", ylabel="Occupancy (%)")
    ax.legend(ncol=6, fontsize=9, loc="upper center")
    fig.tight_layout(); fig.savefig(CHARTS / "bed_occupancy.png", dpi=120); plt.close(fig)
    return summary


# ---------------------------------------------------------------- emergency department
def ed_analysis(ed):
    ed = ed.assign(load=ed.arrivals / (ed.nurses_on_duty * 12))
    yr = ed[ed.date.dt.year == ANALYSIS_YEAR]
    summary = yr.groupby("hospital_name").agg(arrivals_per_day=("arrivals", "mean"),
                                              avg_wait_minutes=("avg_wait_minutes", "mean"),
                                              lwbs_pct=("left_without_being_seen_pct", "mean"),
                                              pct_days_overloaded=("load", lambda x: 100 * (x > 1.1).mean())).round(1)
    summary.to_csv(REPORTS / "ed_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    m = ed.groupby(ed.date.dt.to_period("M")).agg(arrivals=("arrivals", "sum"), wait=("avg_wait_minutes", "mean"))
    axes[0].bar(m.index.astype(str), m.arrivals / 1000, color=BLUE)
    ax2 = axes[0].twinx(); ax2.plot(m.index.astype(str), m.wait, color=RED, marker="o", ms=3)
    axes[0].set(title="ER arrivals (bars) and average wait (line)", ylabel="Arrivals (thousands)")
    ax2.set_ylabel("Wait (min)", color=RED); ax2.grid(False)
    axes[0].tick_params(axis="x", rotation=90, labelsize=7)
    axes[1].scatter(ed.load, ed.avg_wait_minutes, s=4, alpha=0.3, color=BLUE)
    axes[1].axvline(1, color="black", lw=0.8)
    axes[1].set(title="Wait time vs. nurse workload (each dot = 1 ER-day)",
                xlabel="Patients per nurse-shift ÷ 12 (1.0 = at standard)", ylabel="Avg wait (min)")
    fig.tight_layout(); fig.savefig(CHARTS / "ed_pressure.png", dpi=120); plt.close(fig)
    return summary


# ---------------------------------------------------------------- quality scorecard
def scorecard(adm, los, occ, ed):
    readm = pd.read_csv(SQL_RESULTS / "readmissions_30d.csv").set_index("hospital_name")
    sat = adm[adm.admit_date.dt.year == ANALYSIS_YEAR].groupby("hospital_name").patient_satisfaction.mean()
    s = pd.DataFrame({"readmission_rate_pct": readm.readmission_rate_pct, "los_index": los.los_index,
                      "patient_satisfaction": sat.round(2), "er_wait_minutes": ed.avg_wait_minutes,
                      "er_left_without_seen_pct": ed.lwbs_pct, "days_over_85pct_beds": occ.days_over_target})
    better_high = {"patient_satisfaction"}
    z = s.apply(lambda c: (c - c.mean()) / c.std() * (1 if c.name in better_high else -1))
    s["quality_score"] = (50 + 10 * z.mean(axis=1)).round(0)
    labels = {"readmission_rate_pct": "high readmissions", "los_index": "long stays",
              "patient_satisfaction": "low satisfaction", "er_wait_minutes": "long ER waits",
              "er_left_without_seen_pct": "ER walk-outs", "days_over_85pct_beds": "bed crowding"}
    s["focus_areas"] = z.apply(lambda r: ", ".join(labels[c] for c in labels if r[c] < -0.8), axis=1)
    s = s.sort_values("quality_score")
    s["focus_areas"] = s.focus_areas.replace("", "none")
    s.to_csv(REPORTS / "hospital_scorecard.csv")
    return s


if __name__ == "__main__":
    adm, ed, hospitals = load()
    los = los_analysis(adm)
    occ = occupancy_analysis()
    eds = ed_analysis(ed)
    card = scorecard(adm, los, occ, eds)
    pd.set_option("display.width", 200)
    print("Risk-adjusted LOS:\n", los[["avg_los", "expected_los", "los_index", "excess_bed_days"]])
    print("\nOccupancy 2025:\n", occ)
    print("\nER 2025:\n", eds)
    print("\nScorecard:\n", card)
