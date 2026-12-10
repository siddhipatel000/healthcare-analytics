"""Predictive models:
  1. 30-day readmission risk at discharge  -> who should get a follow-up call / home visit
  2. Appointment no-show risk at booking   -> who should get an extra reminder / where to overbook

Both use a time-based split (train on the past, test on the most recent months), compare
logistic regression with gradient boosting, check calibration and fairness across patient
groups, and translate the model into a business case.
"""
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import CHARTS, DB_PATH, READMIT_TEST_END, READMIT_TRAIN_END, REPORTS

plt.style.use("seaborn-v0_8-whitegrid")
BLUE, ORANGE, RED = "#2563eb", "#f59e0b", "#dc2626"

# Business assumptions for the readmission program
FOLLOWUP_COST = 350          # nurse call + home visit per patient
FOLLOWUP_EFFECT = 0.25       # share of readmissions prevented among those contacted
TARGET_SHARE = 0.20          # contact the riskiest 20% of discharges


# ---------------------------------------------------------------- feature building
def readmission_frame(con):
    a = pd.read_sql("SELECT a.*, p.age, p.sex, p.insurance, p.diabetes, p.chf, p.copd, p.ckd, p.hypertension, "
                    "p.chronic_conditions, p.distance_km FROM admissions a JOIN patients p USING (patient_id)",
                    con, parse_dates=["admit_date", "discharge_date"])
    a = a.sort_values(["patient_id", "admit_date", "admission_id"]).reset_index(drop=True)
    nxt = a.groupby("patient_id").admit_date.shift(-1)
    a["readmitted_30d"] = ((nxt - a.discharge_date).dt.days.between(0, 30)).astype(int)
    # number of admissions for the same patient in the 365 days before this one
    prior = []
    for _, g in a.groupby("patient_id", sort=False):
        d = g.admit_date.to_numpy()
        prior.extend(((d[None, :] < d[:, None]) & (d[None, :] >= d[:, None] - np.timedelta64(365, "D"))).sum(1))
    a["prior_admissions_12m"] = prior
    a["weekend_discharge"] = (a.discharge_date.dt.dayofweek >= 5).astype(int)
    a["age_band"] = pd.cut(a.age, [0, 44, 64, 79, 120], labels=["18-44", "45-64", "65-79", "80+"]).astype(str)
    return a[a.department != "Obstetrics"].reset_index(drop=True)


READMIT_NUM = ["age", "diabetes", "chf", "copd", "ckd", "hypertension", "chronic_conditions", "los_days",
               "prior_admissions_12m", "weekend_discharge", "distance_km"]
READMIT_CAT = ["sex", "insurance", "department", "admission_type", "discharge_disposition"]

NOSHOW_NUM = ["lead_time_days", "sms_reminder", "prior_no_shows_12m", "age", "distance_km", "appointment_hour"]
NOSHOW_CAT = ["insurance", "specialty", "weekday", "sex"]


def models(num, cat):
    pre = ColumnTransformer([("num", StandardScaler(), num),       # drop first level -> readable odds ratios
                             ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat)])
    pre_tree = ColumnTransformer([("num", "passthrough", num),
                                  ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
    return {"Logistic regression": make_pipeline(pre, LogisticRegression(max_iter=2000, C=0.5)),
            "Gradient boosting": make_pipeline(pre_tree, HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0))}


def evaluate(y, p):
    top = np.argsort(-p)[: int(len(p) * 0.1)]
    return {"AUC": roc_auc_score(y, p), "Avg precision": average_precision_score(y, p),
            "Brier": brier_score_loss(y, p), "Base rate %": 100 * y.mean(),
            "Top-10% precision %": 100 * y[top].mean(),
            "Top-10% capture %": 100 * y[top].sum() / y.sum()}


def fit_compare(train, test, num, cat, target, tag):
    rows, fitted = [], {}
    for name, m in models(num, cat).items():
        m.fit(train[num + cat], train[target])
        p = m.predict_proba(test[num + cat])[:, 1]
        fitted[name] = (m, p)
        rows.append({"model": name, **evaluate(test[target].to_numpy(), p)})
    res = pd.DataFrame(rows).round(3).sort_values("AUC", ascending=False)
    res.to_csv(REPORTS / f"{tag}_model_comparison.csv", index=False)
    best = res.iloc[0].model
    return res, best, fitted


def fairness(test, p, target, groups, tag):
    rows = []
    for g in groups:
        for val, idx in test.groupby(g).groups.items():
            y = test.loc[idx, target].to_numpy()
            if y.sum() < 20 or y.sum() == len(y):
                continue
            rows.append({"group": g, "value": val, "n": len(y), "actual_rate_pct": 100 * y.mean(),
                         "predicted_rate_pct": 100 * p[test.index.get_indexer(idx)].mean(),
                         "AUC": roc_auc_score(y, p[test.index.get_indexer(idx)])})
    f = pd.DataFrame(rows).round(3)
    f.to_csv(REPORTS / f"{tag}_fairness.csv", index=False)
    return f


def logistic_reasons(model, X, num, cat, k=3):
    """Top-k features pushing each patient's risk up (coefficient x standardized value)."""
    pre, lr = model[0], model[-1]
    Z = pre.transform(X)
    Z = Z.toarray() if hasattr(Z, "toarray") else Z
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    contrib = Z * lr.coef_[0]
    reasons = []
    for row in contrib:
        top = np.argsort(-row)[:k]
        reasons.append(", ".join(names[i].replace("_", " ") for i in top if row[i] > 0))
    return reasons


def coef_table(model, tag):
    pre, lr = model[0], model[-1]
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    t = pd.DataFrame({"feature": names, "coefficient": lr.coef_[0], "odds_ratio": np.exp(lr.coef_[0])})
    t = t.sort_values("coefficient", ascending=False).round(3)   # biggest risk increase first
    t.to_csv(REPORTS / f"{tag}_risk_factors.csv", index=False)
    return t


def plot_model(y, p, coefs, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    frac, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
    axes[0].plot([0, max(mean.max(), frac.max())], [0, max(mean.max(), frac.max())], ls="--", color="grey", lw=1)
    axes[0].plot(mean, frac, marker="o", color=BLUE)
    axes[0].set(title=f"{title}: calibration (test set)", xlabel="Predicted risk", ylabel="Actual rate")
    c = pd.concat([coefs.head(7), coefs.tail(3)]).iloc[::-1]
    axes[1].barh(c.feature.str.replace("_", " "), c.odds_ratio, color=[RED if v > 1 else BLUE for v in c.odds_ratio])
    axes[1].axvline(1, color="black", lw=0.8)
    axes[1].set(title="Strongest risk factors (odds ratio per std / vs. reference)", xlabel="Odds ratio")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


# ---------------------------------------------------------------- 1. readmissions
def readmission_model(con):
    a = readmission_frame(con)
    train = a[a.discharge_date <= READMIT_TRAIN_END].reset_index(drop=True)
    test = a[(a.discharge_date > READMIT_TRAIN_END) & (a.discharge_date <= READMIT_TEST_END)].reset_index(drop=True)
    res, best, fitted = fit_compare(train, test, READMIT_NUM, READMIT_CAT, "readmitted_30d", "readmission")
    p = fitted[best][1]
    fair = fairness(test, p, "readmitted_30d", ["sex", "insurance", "age_band"], "readmission")

    lr = fitted["Logistic regression"][0]
    coefs = coef_table(lr, "readmission")
    plot_model(test.readmitted_30d.to_numpy(), p, coefs, "Readmission model", CHARTS / "readmission_model.png")

    # Risk-adjusted readmission ratio per hospital: observed / expected (model has no hospital feature)
    test = test.assign(risk=p)
    oe = test.groupby("hospital_id").agg(discharges=("risk", "size"), observed=("readmitted_30d", "sum"),
                                         expected=("risk", "sum"))
    oe["observed_to_expected"] = (oe.observed / oe.expected).round(2)
    names = pd.read_sql("SELECT hospital_id, hospital_name FROM hospitals", con).set_index("hospital_id")
    oe = names.join(oe).sort_values("observed_to_expected", ascending=False)
    oe.round(2).to_csv(REPORTS / "readmission_observed_vs_expected.csv", index=False)

    # Business case: contact the riskiest 20% of discharges
    readmit_cost = a[a.readmitted_30d.shift(1, fill_value=0) == 1].total_cost.mean()  # avg cost of a readmission stay
    k = int(len(test) * TARGET_SHARE)
    top = test.nlargest(k, "risk")
    prevented = top.readmitted_30d.sum() * FOLLOWUP_EFFECT
    months = (pd.Timestamp(READMIT_TEST_END) - pd.Timestamp(READMIT_TRAIN_END)).days / 30.4
    case = {"test_period_months": round(months, 1), "patients_contacted": k,
            "readmissions_among_contacted": int(top.readmitted_30d.sum()),
            "share_of_all_readmissions_pct": round(100 * top.readmitted_30d.sum() / test.readmitted_30d.sum(), 1),
            "readmissions_prevented": round(float(prevented)), "program_cost": k * FOLLOWUP_COST,
            "avg_readmission_cost": round(float(readmit_cost)),
            "avoided_cost": round(float(prevented * readmit_cost))}
    case["net_saving"] = case["avoided_cost"] - case["program_cost"]
    case["net_saving_per_year"] = round(case["net_saving"] * 12 / months, 0)
    case["random_targeting_saving"] = round(float(k * test.readmitted_30d.mean() * FOLLOWUP_EFFECT * readmit_cost
                                                  - k * FOLLOWUP_COST))
    case["share_of_all_readmissions_pct"] = float(case["share_of_all_readmissions_pct"])
    pd.Series(case).to_csv(REPORTS / "readmission_business_case.csv", header=["value"])

    # Score the latest discharges (Dec 2025): no outcome yet -> this is the actionable worklist
    final = models(READMIT_NUM, READMIT_CAT)["Logistic regression" if best == "Logistic regression" else "Gradient boosting"]
    hist = a[a.discharge_date <= READMIT_TEST_END]
    final.fit(hist[READMIT_NUM + READMIT_CAT], hist.readmitted_30d)
    lr_full = models(READMIT_NUM, READMIT_CAT)["Logistic regression"].fit(
        hist[READMIT_NUM + READMIT_CAT], hist.readmitted_30d)
    new = a[(a.discharge_date > READMIT_TEST_END) & (a.discharge_date <= "2025-12-31")]
    new = new.sort_values("discharge_date").groupby("patient_id").tail(1).copy()   # latest stay per patient
    new["readmission_risk_pct"] = (100 * final.predict_proba(new[READMIT_NUM + READMIT_CAT])[:, 1]).round(1)
    new["top_risk_factors"] = logistic_reasons(lr_full, new[READMIT_NUM + READMIT_CAT], READMIT_NUM, READMIT_CAT)
    new["risk_tier"] = pd.cut(new.readmission_risk_pct, [0, 10, 25, 100], labels=["Low", "Medium", "High"])
    work = new.sort_values("readmission_risk_pct", ascending=False)[
        ["patient_id", "hospital_id", "discharge_date", "department", "age", "readmission_risk_pct",
         "risk_tier", "top_risk_factors"]]
    work.to_csv(REPORTS / "followup_worklist_dec_2025.csv", index=False)
    return res, best, fair, oe, case, coefs, work


# ---------------------------------------------------------------- 2. no-shows
def noshow_model(con):
    ap = pd.read_sql("SELECT a.*, p.age, p.sex, p.insurance, p.distance_km FROM appointments a "
                     "JOIN patients p USING (patient_id)", con, parse_dates=["appointment_date"])
    ap["weekday"] = ap.appointment_date.dt.day_name()
    ap["age_band"] = pd.cut(ap.age, [0, 44, 64, 79, 120], labels=["18-44", "45-64", "65-79", "80+"]).astype(str)
    train = ap[ap.appointment_date < "2025-07-01"].reset_index(drop=True)
    test = ap[ap.appointment_date >= "2025-07-01"].reset_index(drop=True)
    res, best, fitted = fit_compare(train, test, NOSHOW_NUM, NOSHOW_CAT, "no_show", "noshow")
    p = fitted[best][1]
    fairness(test, p, "no_show", ["sex", "insurance", "age_band"], "noshow")
    coefs = coef_table(fitted["Logistic regression"][0], "noshow")
    plot_model(test.no_show.to_numpy(), p, coefs, "No-show model", CHARTS / "noshow_model.png")

    test = test.assign(risk=p)
    test["risk_decile"] = pd.qcut(test.risk.rank(method="first"), 10, labels=range(1, 11)).astype(int)
    dec = test.groupby("risk_decile").agg(appointments=("no_show", "size"), no_show_rate=("no_show", "mean"),
                                          avg_predicted=("risk", "mean"))
    dec[["no_show_rate", "avg_predicted"]] = (100 * dec[["no_show_rate", "avg_predicted"]]).round(1)
    dec.to_csv(REPORTS / "noshow_by_risk_decile.csv")
    # Action: overbook slots whose predicted no-show risk is >= 50%
    hi = test[test.risk >= 0.5]
    action = {"test_appointments": len(test), "high_risk_appointments": len(hi),
              "expected_empty_slots_in_high_risk": int(hi.no_show.sum()),
              "share_of_all_no_shows_pct": round(float(100 * hi.no_show.sum() / test.no_show.sum()), 1)}
    pd.Series(action).to_csv(REPORTS / "noshow_action_summary.csv", header=["value"])
    return res, best, dec, action


if __name__ == "__main__":
    con = sqlite3.connect(DB_PATH)
    pd.set_option("display.width", 200)
    res, best, fair, oe, case, coefs, work = readmission_model(con)
    print("READMISSION model comparison (test = Jun-Nov 2025):\n", res.to_string(index=False))
    print("\nFairness check:\n", fair.to_string(index=False))
    print("\nObserved vs expected readmissions:\n", oe.to_string(index=False))
    print("\nBusiness case:", case)
    print("\nTop risk factors:\n", coefs.head(8).to_string(index=False))
    print(f"\nWorklist: {len(work)} Dec-2025 discharges, {int((work.risk_tier == 'High').sum())} high risk")
    print(work.head(3).to_string(index=False))

    res2, best2, dec, action = noshow_model(con)
    print("\nNO-SHOW model comparison (test = Jul-Dec 2025):\n", res2.to_string(index=False))
    print(dec.to_string()); print(action)
