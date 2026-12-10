-- name: readmissions_30d
-- Q1. 30-day readmission rate per hospital. A readmission = the same patient's NEXT admission
-- starting within 30 days of discharge (window function LEAD). Excludes discharges after
-- 2025-11-30, which don't have a full 30-day follow-up window yet.
WITH ordered AS (
    SELECT a.*,
           LEAD(admit_date) OVER (PARTITION BY patient_id ORDER BY admit_date, admission_id) AS next_admit
    FROM admissions a
), flagged AS (
    SELECT *, CASE WHEN next_admit IS NOT NULL
                    AND julianday(next_admit) - julianday(discharge_date) BETWEEN 0 AND 30
                   THEN 1 ELSE 0 END AS readmitted_30d
    FROM ordered
    WHERE discharge_date <= '2025-11-30' AND department <> 'Obstetrics'
)
SELECT h.hospital_name,
       COUNT(*)                              AS discharges,
       SUM(readmitted_30d)                   AS readmissions,
       ROUND(100.0 * AVG(readmitted_30d), 1) AS readmission_rate_pct
FROM flagged f JOIN hospitals h USING (hospital_id)
GROUP BY h.hospital_id
ORDER BY readmission_rate_pct DESC;

-- name: los_cost_by_department
-- Q2. Length of stay and cost by department (2025).
SELECT department,
       COUNT(*)                         AS admissions,
       ROUND(AVG(los_days), 2)          AS avg_los_days,
       ROUND(AVG(total_cost), 0)        AS avg_cost,
       ROUND(SUM(total_cost) / 1e6, 2)  AS total_cost_millions,
       ROUND(100.0 * AVG(los_days > 7), 1) AS pct_long_stays
FROM admissions
WHERE admit_date >= '2025-01-01'
GROUP BY department
ORDER BY total_cost_millions DESC;

-- name: los_by_hospital_department
-- Q2b. Same department, different hospitals: who keeps patients longer than peers?
SELECT h.hospital_name, a.department,
       ROUND(AVG(a.los_days), 2) AS avg_los_days,
       ROUND(AVG(a.los_days) - AVG(AVG(a.los_days)) OVER (PARTITION BY a.department), 2) AS vs_system_avg
FROM admissions a JOIN hospitals h USING (hospital_id)
WHERE a.admit_date >= '2025-01-01'
GROUP BY h.hospital_id, a.department
ORDER BY vs_system_avg DESC;

-- name: daily_occupancy
-- Q3. Daily bed census: patients in a bed on each date (admitted on/before, discharged after).
SELECT d.date, h.hospital_name, h.beds,
       COUNT(a.admission_id)                         AS census,
       ROUND(1.0 * COUNT(a.admission_id) / h.beds, 3) AS occupancy
FROM dim_date d
CROSS JOIN hospitals h
LEFT JOIN admissions a
       ON a.hospital_id = h.hospital_id
      AND a.admit_date <= d.date AND a.discharge_date > d.date
GROUP BY d.date, h.hospital_id
ORDER BY d.date, h.hospital_id;

-- name: ed_monthly
-- Q4. Emergency department pressure by month.
SELECT strftime('%Y-%m', e.date) AS month,
       SUM(e.arrivals)                                   AS arrivals,
       ROUND(AVG(e.avg_wait_minutes), 1)                 AS avg_wait_minutes,
       ROUND(1.0 * SUM(e.arrivals) / SUM(e.nurses_on_duty), 1) AS patients_per_nurse_shift
FROM ed_daily e
GROUP BY month
ORDER BY month;

-- name: no_show_drivers
-- Q5. No-show rate by booking lead time and SMS reminder.
SELECT CASE WHEN lead_time_days <= 3  THEN '1) 0-3 days'
            WHEN lead_time_days <= 14 THEN '2) 4-14 days'
            WHEN lead_time_days <= 30 THEN '3) 15-30 days'
            ELSE '4) 31+ days' END                   AS lead_time,
       SUM(CASE WHEN sms_reminder = 1 THEN 1 ELSE 0 END) AS appts_with_sms,
       ROUND(100.0 * AVG(CASE WHEN sms_reminder = 1 THEN no_show END), 1) AS no_show_pct_with_sms,
       ROUND(100.0 * AVG(CASE WHEN sms_reminder = 0 THEN no_show END), 1) AS no_show_pct_without_sms
FROM appointments
GROUP BY lead_time
ORDER BY lead_time;

-- name: high_cost_patients
-- Q6. "Super-utilizers": what share of total inpatient cost comes from the top 5% of patients?
WITH per_patient AS (
    SELECT patient_id, SUM(total_cost) AS cost, COUNT(*) AS stays
    FROM admissions GROUP BY patient_id
), ranked AS (
    SELECT *, NTILE(20) OVER (ORDER BY cost DESC) AS ventile FROM per_patient
)
SELECT CASE WHEN ventile = 1 THEN 'Top 5% of patients' ELSE 'Other 95%' END AS patient_group,
       COUNT(*)                                                      AS patients,
       ROUND(AVG(stays), 2)                                          AS avg_stays,
       ROUND(SUM(cost) / 1e6, 1)                                     AS cost_millions,
       ROUND(100.0 * SUM(cost) / (SELECT SUM(cost) FROM per_patient), 1) AS share_of_cost_pct
FROM ranked
GROUP BY patient_group;
