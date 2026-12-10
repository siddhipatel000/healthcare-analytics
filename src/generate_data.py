"""Generate a synthetic (100% fake) dataset for a 5-hospital health system, 2024-2025.

Outputs (data/raw/):
  hospitals.csv       5 hospitals (beds, type, city)
  patients.csv        patient demographics, insurance and chronic conditions
  admissions.csv      inpatient stays: department, length of stay, cost, discharge disposition
  ed_daily.csv        emergency department: daily arrivals, nurses on duty, waits, walk-outs
  appointments.csv    outpatient appointments with no-show outcome

Readmissions are generated as real follow-up admissions, so the 30-day readmission
flag is *derived* from the data (in SQL and Python), exactly as a hospital would do it.
No real patient information is used anywhere.
"""
import numpy as np
import pandas as pd

from config import HISTORY_END, HISTORY_START, RAW

rng = np.random.default_rng(42)
DAYS = pd.date_range(HISTORY_START, HISTORY_END, freq="D")
N_PATIENTS = 60000

HOSPITALS = pd.DataFrame([
    # id, name, city, type, beds, LOS factor, readmission effect, ED base arrivals/day, satisfaction effect
    (1, "Riverside Medical Center", "Riverton", "Teaching", 62, 1.00, 0.00, 210, 0.10),
    (2, "Lakeview Community Hospital", "Lakeview", "Community", 32, 0.95, 0.00, 95, 0.20),
    (3, "Summit Regional Hospital", "Summit City", "Community", 46, 1.22, 0.10, 120, -0.25),
    (4, "Eastgate General Hospital", "Eastgate", "Community", 42, 1.02, 0.45, 110, -0.15),
    (5, "Harbor University Hospital", "Port Harbor", "Teaching", 58, 1.05, -0.10, 180, 0.05),
], columns=["hospital_id", "hospital_name", "city", "hospital_type", "beds",
            "h_los", "h_readmit", "h_ed_base", "h_sat"])

DEPTS = {  # mean LOS, daily cost, fixed procedure cost
    "Cardiology": (4.4, 3200, 6000), "Pulmonology": (5.0, 2600, 1500), "General Medicine": (4.0, 2200, 800),
    "Orthopedics": (3.4, 2900, 14000), "General Surgery": (4.8, 3100, 11000), "Oncology": (6.0, 3400, 5000),
    "Neurology": (4.9, 2900, 2500), "Obstetrics": (2.4, 2000, 3500)}


def season_weight(dates, winter=0.30):
    """Higher in winter (flu / respiratory season)."""
    doy = pd.DatetimeIndex(dates).dayofyear.to_numpy()
    return 1 + winter * np.cos(2 * np.pi * (doy - 15) / 365.25)


def make_patients():
    age = np.clip(np.concatenate([rng.normal(35, 14, int(N_PATIENTS * 0.45)),
                                  rng.normal(70, 11, N_PATIENTS - int(N_PATIENTS * 0.45))]), 18, 98).round()
    rng.shuffle(age)
    sex = rng.choice(["F", "M"], N_PATIENTS, p=[0.53, 0.47])
    insurance = np.where(age >= 65, rng.choice(["Medicare", "Private"], N_PATIENTS, p=[0.88, 0.12]),
                         rng.choice(["Private", "Medicaid", "Uninsured"], N_PATIENTS, p=[0.62, 0.28, 0.10]))
    a = (age - 50) / 15
    p = lambda base: 1 / (1 + np.exp(-(base + 0.9 * a)))
    df = pd.DataFrame({
        "patient_id": np.arange(100001, 100001 + N_PATIENTS), "age": age.astype(int), "sex": sex,
        "insurance": insurance,
        "diabetes": rng.random(N_PATIENTS) < p(-1.6), "chf": rng.random(N_PATIENTS) < p(-3.4),
        "copd": rng.random(N_PATIENTS) < p(-3.0), "ckd": rng.random(N_PATIENTS) < p(-3.2),
        "hypertension": rng.random(N_PATIENTS) < p(-0.8),
        "home_hospital_id": rng.choice(HOSPITALS.hospital_id, N_PATIENTS, p=HOSPITALS.beds / HOSPITALS.beds.sum()),
        "distance_km": np.round(rng.gamma(2.0, 6.0, N_PATIENTS), 1),
    })
    for c in ["diabetes", "chf", "copd", "ckd", "hypertension"]:
        df[c] = df[c].astype(int)
    df["chronic_conditions"] = df[["diabetes", "chf", "copd", "ckd", "hypertension"]].sum(axis=1)
    df["h_noshow"] = rng.normal(0, 0.6, N_PATIENTS)  # hidden personal tendency to miss appointments
    return df


def pick_department(pt, elective):
    if elective:
        return rng.choice(["Orthopedics", "General Surgery", "Cardiology", "Oncology"], p=[0.45, 0.3, 0.15, 0.1])
    w = {"Cardiology": 1 + 4 * pt.chf + 0.5 * pt.hypertension, "Pulmonology": 0.6 + 4 * pt.copd,
         "General Medicine": 2.2 + 0.8 * pt.diabetes + 0.8 * pt.ckd, "Orthopedics": 0.5 + 0.01 * pt.age,
         "General Surgery": 0.9, "Oncology": 0.2 + 0.012 * pt.age, "Neurology": 0.5 + 0.008 * pt.age,
         "Obstetrics": 3.0 if (pt.sex == "F" and pt.age <= 44) else 0.0}
    names, weights = list(w), np.array(list(w.values()), dtype=float)
    return rng.choice(names, p=weights / weights.sum())


def readmit_prob(pt, adm, hosp):
    z = (-3.45 + 0.018 * (pt.age - 65) + 0.75 * pt.chf + 0.5 * pt.copd + 0.45 * pt.ckd + 0.2 * pt.diabetes
         + 0.04 * min(adm["los_days"], 15) + 0.5 * (adm["discharge_disposition"] == "Skilled Nursing Facility")
         - 0.35 * (adm["discharge_disposition"] == "Home Health")   # follow-up visits at home help
         + 0.3 * (pt.insurance == "Medicaid") + 0.3 * (pt.insurance == "Uninsured")
         + 0.3 * (adm["admission_type"] == "Emergency") - 0.5 * (adm["admission_type"] == "Elective")
         + 0.2 * (pd.Timestamp(adm["discharge_date"]).dayofweek >= 5) + 0.35 * adm["chain"]
         + hosp.h_readmit)
    return 1 / (1 + np.exp(-z))


def make_stay(pt, admit_date, adm_type, dept, hospital_id):
    hosp = HOSPITALS.loc[hospital_id - 1]
    mean_los, daily, fixed = DEPTS[dept]
    los = mean_los * hosp.h_los * (1 + 0.006 * (pt.age - 60)) * (1 + 0.08 * pt.chronic_conditions)
    los = max(1, int(np.ceil(rng.lognormal(np.log(los) - 0.40, 0.50))))
    disc = admit_date + pd.Timedelta(days=los)
    p_snf = 1 / (1 + np.exp(-(-4.5 + 0.06 * (pt.age - 50) + 0.12 * los)))
    p_hh = 0.18 if pt.age >= 60 else 0.06
    r = rng.random()
    disposition = ("Skilled Nursing Facility" if r < p_snf else "Home Health" if r < p_snf + p_hh else
                   "Rehab" if (dept in ("Orthopedics", "Neurology") and rng.random() < 0.25) else "Home")
    cost = (daily * los + fixed) * rng.lognormal(0, 0.15) * (1.08 if hosp.hospital_type == "Teaching" else 1)
    sat = np.clip(rng.normal(4.0 + hosp.h_sat - 0.03 * max(los - 5, 0), 0.6), 1, 5)
    return dict(patient_id=pt.patient_id, hospital_id=hospital_id, admit_date=admit_date.date(),
                discharge_date=disc.date(), department=dept, admission_type=adm_type, los_days=los,
                total_cost=round(cost, 2), discharge_disposition=disposition,
                patient_satisfaction=round(sat, 1))


def make_admissions(patients):
    day_w = season_weight(DAYS) * np.where(DAYS.dayofweek >= 5, 0.8, 1.05)
    day_p = day_w / day_w.sum()
    rows = []
    rate = np.exp(-1.75 + 0.018 * (patients.age - 50) + 0.45 * patients.chronic_conditions
                  + 0.9 * ((patients.sex == "F") & (patients.age <= 44)))  # births
    n_primary = rng.poisson(rate)
    for pt, n in zip(patients.itertuples(), n_primary):
        for _ in range(n):
            elective = rng.random() < 0.22
            adm_type = "Elective" if elective else rng.choice(["Emergency", "Urgent"], p=[0.8, 0.2])
            dept = pick_department(pt, elective)
            if dept == "Obstetrics":
                adm_type = "Urgent"
            hospital = pt.home_hospital_id if rng.random() < 0.9 else int(rng.integers(1, 6))
            date = pd.Timestamp(rng.choice(DAYS, p=day_p))
            stay, chain = make_stay(pt, date, adm_type, dept, hospital), 0
            while True:
                stay["chain"] = chain
                rows.append(stay)
                hosp = HOSPITALS.loc[stay["hospital_id"] - 1]
                if dept == "Obstetrics" or rng.random() >= readmit_prob(pt, stay, hosp):
                    break
                gap = int(np.clip(rng.exponential(9), 1, 30))
                nxt = pd.Timestamp(stay["discharge_date"]) + pd.Timedelta(days=gap)
                if nxt > DAYS[-1]:
                    break
                dept = dept if rng.random() < 0.6 else pick_department(pt, False)
                stay, chain = make_stay(pt, nxt, "Emergency", dept, stay["hospital_id"]), chain + 1
    adm = pd.DataFrame(rows).drop(columns="chain").sort_values(["admit_date", "patient_id"])
    adm.insert(0, "admission_id", np.arange(500001, 500001 + len(adm)))
    return adm


def make_ed():
    rows = []
    dow = np.array([1.12, 1.05, 1.00, 0.98, 0.97, 0.93, 0.95])[DAYS.dayofweek]
    t = (DAYS - DAYS[0]).days.to_numpy() / 365
    flu = season_weight(DAYS, 0.16)
    for h in HOSPITALS.itertuples():
        expected = h.h_ed_base * dow * flu * 1.035 ** t
        arrivals = rng.poisson(expected * rng.lognormal(0, 0.06, len(DAYS)))
        # nurses are scheduled from the yearly weekday average -> winter surges are under-covered
        planned = np.ceil(h.h_ed_base * dow * 1.035 ** t / 12 / 2 * rng.normal(1.0, 0.05, len(DAYS)))
        nurses = np.maximum(planned, 4) * 2      # nurse-shifts per day (two 12-hour shifts)
        load = arrivals / (nurses * 12)          # 1.0 = every nurse-shift handling exactly 12 patients
        wait = 28 * np.exp(1.6 * (load - 1)) * rng.lognormal(0, 0.12, len(DAYS)) * (1.15 if h.hospital_id == 3 else 1)
        lwbs = np.clip(0.5 + 0.045 * (wait - 25) + rng.normal(0, 0.4, len(DAYS)), 0.1, None)
        rows.append(pd.DataFrame({"date": DAYS.date, "hospital_id": h.hospital_id, "arrivals": arrivals,
                                  "nurses_on_duty": nurses.astype(int), "avg_wait_minutes": wait.round(1),
                                  "left_without_being_seen_pct": lwbs.round(2)}))
    return pd.concat(rows, ignore_index=True)


def make_appointments(patients, n=90000):
    specialties = ["Primary Care", "Cardiology", "Endocrinology", "Orthopedics", "Dermatology",
                   "Behavioral Health", "Pulmonology", "Physical Therapy"]
    pts = patients.sample(n, replace=True, random_state=7).reset_index(drop=True)
    appt_date = pd.to_datetime(rng.choice(DAYS[DAYS.dayofweek < 5], n))
    lead = np.clip(rng.gamma(1.4, 11, n), 0, 120).round().astype(int)
    hour = rng.choice(np.arange(8, 17), n)
    sms = rng.random(n) < 0.68
    prior = rng.poisson(np.exp(-1.0 + pts.h_noshow.to_numpy()))
    spec = rng.choice(specialties, n, p=[0.32, 0.1, 0.08, 0.1, 0.08, 0.12, 0.08, 0.12])
    z = (-2.0 + 0.022 * np.minimum(lead, 60) - 0.65 * sms + 0.45 * np.minimum(prior, 4)
         + 0.35 * (pts.insurance == "Medicaid") + 0.6 * (pts.insurance == "Uninsured")
         - 0.013 * (pts.age - 45) + 0.015 * pts.distance_km + 0.25 * (appt_date.dayofweek == 0)
         + 0.25 * (hour == 8) + 0.45 * (spec == "Behavioral Health") - 0.3 * (spec == "Physical Therapy")
         + pts.h_noshow.to_numpy())
    no_show = rng.random(n) < 1 / (1 + np.exp(-z))
    df = pd.DataFrame({
        "appointment_id": np.arange(700001, 700001 + n), "patient_id": pts.patient_id,
        "hospital_id": pts.home_hospital_id, "specialty": spec,
        "booked_date": (appt_date - pd.to_timedelta(lead, unit="D")).date, "appointment_date": appt_date.date,
        "appointment_hour": hour, "lead_time_days": lead, "sms_reminder": sms.astype(int),
        "prior_no_shows_12m": prior, "no_show": no_show.astype(int)})
    return df.sort_values(["appointment_date", "appointment_hour"]).reset_index(drop=True)


if __name__ == "__main__":
    patients = make_patients()
    admissions = make_admissions(patients)
    ed = make_ed()
    appts = make_appointments(patients)

    HOSPITALS.loc[:, ~HOSPITALS.columns.str.startswith("h_")].to_csv(RAW / "hospitals.csv", index=False)
    patients.loc[:, ~patients.columns.str.startswith("h_")].to_csv(RAW / "patients.csv", index=False)
    admissions.to_csv(RAW / "admissions.csv", index=False)
    ed.to_csv(RAW / "ed_daily.csv", index=False)
    appts.to_csv(RAW / "appointments.csv", index=False)
    print(f"patients={len(patients):,} admissions={len(admissions):,} ed_rows={len(ed):,} "
          f"appointments={len(appts):,} no_show_rate={appts.no_show.mean():.1%}")
