-- Star schema for the hospital data warehouse.
DROP TABLE IF EXISTS hospitals;
DROP TABLE IF EXISTS patients;
DROP TABLE IF EXISTS admissions;
DROP TABLE IF EXISTS ed_daily;
DROP TABLE IF EXISTS appointments;
DROP TABLE IF EXISTS dim_date;

CREATE TABLE hospitals (
    hospital_id   INTEGER PRIMARY KEY,
    hospital_name TEXT NOT NULL,
    city          TEXT,
    hospital_type TEXT CHECK (hospital_type IN ('Teaching', 'Community')),
    beds          INTEGER
);

CREATE TABLE patients (
    patient_id         INTEGER PRIMARY KEY,
    age                INTEGER,
    sex                TEXT,
    insurance          TEXT,
    diabetes           INTEGER,
    chf                INTEGER,      -- congestive heart failure
    copd               INTEGER,      -- chronic obstructive pulmonary disease
    ckd                INTEGER,      -- chronic kidney disease
    hypertension       INTEGER,
    home_hospital_id   INTEGER REFERENCES hospitals(hospital_id),
    distance_km        REAL,
    chronic_conditions INTEGER
);

CREATE TABLE admissions (
    admission_id          INTEGER PRIMARY KEY,
    patient_id            INTEGER NOT NULL REFERENCES patients(patient_id),
    hospital_id           INTEGER NOT NULL REFERENCES hospitals(hospital_id),
    admit_date            DATE NOT NULL,
    discharge_date        DATE NOT NULL,
    department            TEXT,
    admission_type        TEXT,
    los_days              INTEGER,
    total_cost            REAL,
    discharge_disposition TEXT,
    patient_satisfaction  REAL
);

CREATE TABLE ed_daily (
    date                        DATE NOT NULL,
    hospital_id                 INTEGER NOT NULL REFERENCES hospitals(hospital_id),
    arrivals                    INTEGER,
    nurses_on_duty              INTEGER,      -- nurse-shifts (two 12-hour shifts per day)
    avg_wait_minutes            REAL,
    left_without_being_seen_pct REAL,
    PRIMARY KEY (date, hospital_id)
);

CREATE TABLE appointments (
    appointment_id     INTEGER PRIMARY KEY,
    patient_id         INTEGER REFERENCES patients(patient_id),
    hospital_id        INTEGER REFERENCES hospitals(hospital_id),
    specialty          TEXT,
    booked_date        DATE,
    appointment_date   DATE,
    appointment_hour   INTEGER,
    lead_time_days     INTEGER,
    sms_reminder       INTEGER,
    prior_no_shows_12m INTEGER,
    no_show            INTEGER
);

CREATE TABLE dim_date (date DATE PRIMARY KEY, year INTEGER, month INTEGER, weekday INTEGER);

CREATE INDEX idx_adm_patient ON admissions(patient_id, admit_date);
CREATE INDEX idx_adm_hosp_dates ON admissions(hospital_id, admit_date, discharge_date);
