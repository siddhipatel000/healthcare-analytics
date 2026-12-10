"""Build one self-contained interactive HTML dashboard (Plotly) from the reports."""
import html
import sqlite3

import pandas as pd
import plotly.graph_objects as go

from config import ANALYSIS_YEAR, DB_PATH, OUT, REPORTS, SQL_RESULTS, TARGET_OCCUPANCY

BLUE, ORANGE, RED, GREEN, GREY = "#2563eb", "#f59e0b", "#dc2626", "#10b981", "#9ca3af"
PALETTE = [BLUE, ORANGE, GREEN, RED, "#8b5cf6"]
LAYOUT = dict(template="plotly_white", margin=dict(l=50, r=20, t=50, b=40), height=400,
              font=dict(family="Inter, -apple-system, Segoe UI, sans-serif", size=12))


def rep(name, **kw):
    return pd.read_csv(REPORTS / name, **kw)


def short(n):
    return str(n).split()[0]


def fmt(v, col):
    if isinstance(v, float):
        if "cost" in col or "saving" in col:
            return f"${v:,.0f}"
        return f"{v:,.2f}" if abs(v) < 10 else f"{v:,.1f}"
    return html.escape(str(v))


def table(df):
    head = "".join(f"<th>{html.escape(str(c)).replace('_', ' ')}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{fmt(v, c)}</td>" for c, v in r.items()) + "</tr>"
                   for _, r in df.iterrows())
    return f"<div class='tbl'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


FIRST = [True]


def fig_html(fig, height=None):
    fig.update_layout(**LAYOUT)
    if height:
        fig.update_layout(height=height)
    out = fig.to_html(full_html=False, include_plotlyjs=FIRST[0], config={"displaylogo": False, "responsive": True})
    FIRST[0] = False
    return out


def forecast_dropdown(hist, fc, title, ytitle, beds=None):
    """hist: date-indexed DataFrame per hospital; fc: long forecast table. Dropdown = system or one hospital."""
    fig, opts = go.Figure(), ["All hospitals"] + list(hist.columns)
    fc = fc.assign(date=pd.to_datetime(fc.date))
    hist = hist[hist.index >= "2025-07-01"]
    per = 4
    for k, o in enumerate(opts):
        h = hist.sum(axis=1) if k == 0 else hist[o]
        f = fc.groupby("date")[["forecast", "low_80", "high_80"]].sum() if k == 0 else fc[fc.hospital == o].set_index("date")
        vis = k == 0
        fig.add_trace(go.Scatter(x=f.index, y=f.high_80, line=dict(width=0), showlegend=False, hoverinfo="skip", visible=vis))
        fig.add_trace(go.Scatter(x=f.index, y=f.low_80, fill="tonexty", fillcolor="rgba(37,99,235,0.15)",
                                 line=dict(width=0), name="80% range", visible=vis))
        fig.add_trace(go.Scatter(x=h.index, y=h.values, name="Actual", line=dict(color="#111827", width=1.2), visible=vis))
        fig.add_trace(go.Scatter(x=f.index, y=f.forecast, name="Forecast", line=dict(color=BLUE, width=1.8), visible=vis))
    buttons = [dict(label=o, method="update", args=[{"visible": [j // per == k for j in range(per * len(opts))]},
                                                    {"title": f"{title}: {o}"}]) for k, o in enumerate(opts)]
    fig.update_layout(title=f"{title}: All hospitals", yaxis_title=ytitle,
                      updatemenus=[dict(buttons=buttons, x=1, xanchor="right", y=1.17, yanchor="top")])
    return fig


def build():
    con = sqlite3.connect(DB_PATH)
    adm = pd.read_sql("SELECT * FROM admissions", con, parse_dates=["admit_date"])
    ed = pd.read_sql("SELECT e.*, h.hospital_name FROM ed_daily e JOIN hospitals h USING (hospital_id)",
                     con, parse_dates=["date"])
    card = rep("hospital_scorecard.csv").fillna("none")
    oe = rep("readmission_observed_vs_expected.csv")
    los = rep("los_risk_adjusted_by_hospital.csv")
    dept = pd.read_csv(SQL_RESULTS / "los_cost_by_department.csv")
    occ = pd.read_csv(SQL_RESULTS / "daily_occupancy.csv", parse_dates=["date"])
    occ = occ[occ.date >= "2024-01-15"]
    cmp_r = rep("readmission_model_comparison.csv")
    cmp_n = rep("noshow_model_comparison.csv")
    factors = rep("readmission_risk_factors.csv")
    fair = rep("readmission_fairness.csv")
    case = rep("readmission_business_case.csv", index_col=0)["value"]
    work = rep("followup_worklist_dec_2025.csv")
    nplan = rep("er_nurse_plan_q1_2026.csv")
    beds_w = rep("bed_capacity_warning_q1_2026.csv")
    bt = rep("forecast_backtest.csv")
    deciles = rep("noshow_by_risk_decile.csv")
    drivers = pd.read_csv(SQL_RESULTS / "no_show_drivers.csv")
    er_fc = rep("er_forecast_daily_q1_2026.csv")
    cen_fc = rep("census_forecast_daily_q1_2026.csv")

    yr = adm[adm.admit_date.dt.year == ANALYSIS_YEAR]
    readm = pd.read_csv(SQL_RESULTS / "readmissions_30d.csv")
    kpis = [(f"Admissions {ANALYSIS_YEAR}", f"{len(yr):,}"),
            ("30-day readmission rate", f"{100 * readm.readmissions.sum() / readm.discharges.sum():.1f}%"),
            ("Average length of stay", f"{yr.los_days.mean():.1f} days"),
            ("ER visits per day", f"{ed[ed.date.dt.year == ANALYSIS_YEAR].groupby('date').arrivals.sum().mean():,.0f}"),
            ("Readmission model AUC", f"{cmp_r.AUC.max():.2f}"),
            ("Est. yearly saving", f"${case['net_saving_per_year'] / 1e6:,.1f}M")]
    kpi_html = "".join(f"<div class='kpi'><div class='v'>{v}</div><div class='l'>{l}</div></div>" for l, v in kpis)

    # 1. scorecard
    f_oe = go.Figure(go.Bar(x=[short(n) for n in oe.hospital_name], y=oe.observed_to_expected,
                            marker_color=[RED if v > 1.05 else BLUE for v in oe.observed_to_expected],
                            hovertemplate="%{x}: %{y:.2f}× expected<extra></extra>"))
    f_oe.add_hline(y=1, line_color="black", line_width=1)
    f_oe.update_layout(title="Readmissions: observed ÷ expected for patient mix", yaxis_title="O/E ratio")

    # 2. LOS & cost
    d = dept.sort_values("total_cost_millions")
    f_dept = go.Figure(go.Bar(y=d.department, x=d.total_cost_millions, orientation="h", marker_color=BLUE,
                              customdata=d[["avg_los_days", "avg_cost"]],
                              hovertemplate="%{y}<br>$%{x:.1f}M total<br>Avg stay %{customdata[0]:.1f} days"
                                            "<br>Avg cost $%{customdata[1]:,.0f}<extra></extra>"))
    f_dept.update_layout(title=f"Inpatient cost by department, {ANALYSIS_YEAR} ($M)")
    l = los.sort_values("los_index")
    f_los = go.Figure(go.Bar(y=[short(n) for n in l.hospital_name], x=l.los_index, orientation="h",
                             marker_color=[RED if v > 1.05 else BLUE for v in l.los_index]))
    f_los.add_vline(x=1, line_color="black", line_width=1)
    f_los.update_layout(title="Risk-adjusted length of stay (1.0 = expected)")

    # 3. beds
    piv = occ.pivot(index="date", columns="hospital_name", values="occupancy").resample("W").mean()
    f_occ = go.Figure([go.Scatter(x=piv.index, y=100 * piv[c], name=short(c), line=dict(color=col, width=1.5))
                       for c, col in zip(piv.columns, PALETTE)])
    f_occ.add_hline(y=100 * TARGET_OCCUPANCY, line_dash="dash", line_color=RED, annotation_text="85% target")
    f_occ.update_layout(title="Weekly bed occupancy (%)")
    census = occ.pivot(index="date", columns="hospital_name", values="census")
    f_cen = forecast_dropdown(census, cen_fc, "Inpatients in bed, forecast Q1 2026", "Patients")

    # 4. ER
    er = ed.pivot(index="date", columns="hospital_name", values="arrivals")
    f_er = forecast_dropdown(er, er_fc, "ER arrivals per day, forecast Q1 2026", "Arrivals")
    btp = bt.groupby("series")[["model_WAPE_pct", "seasonal_naive_WAPE_pct"]].mean().round(1).reset_index()

    # 5. readmission model
    fac = pd.concat([factors.head(8), factors.tail(4)]).iloc[::-1]
    f_fac = go.Figure(go.Bar(y=fac.feature.str.replace("_", " "), x=fac.odds_ratio, orientation="h",
                             marker_color=[RED if v > 1 else GREEN for v in fac.odds_ratio]))
    f_fac.add_vline(x=1, line_color="black", line_width=1)
    f_fac.update_layout(title="What drives readmission risk (odds ratio)", height=440)
    case_html = "".join(f"<div class='kpi'><div class='v'>{v}</div><div class='l'>{lbl}</div></div>" for lbl, v in [
        ("Patients contacted (top 20% risk, 6 months)", f"{int(case['patients_contacted']):,}"),
        ("Share of all readmissions in that group", f"{case['share_of_all_readmissions_pct']:.0f}%"),
        ("Readmissions prevented (25% effect)", f"{int(case['readmissions_prevented'])}"),
        ("Net saving per year", f"${case['net_saving_per_year'] / 1e6:,.1f}M"),
        ("Same budget, random patients", f"${case['random_targeting_saving'] * 2 / 1e6:,.1f}M / yr")])
    fair_t = fair[["group", "value", "n", "actual_rate_pct", "predicted_rate_pct", "AUC"]]
    work_t = work.head(12)

    # 6. no-shows
    f_ns = go.Figure([go.Bar(x=deciles.risk_decile, y=deciles.no_show_rate, name="Actual no-show %", marker_color=BLUE),
                      go.Scatter(x=deciles.risk_decile, y=deciles.avg_predicted, name="Predicted", mode="lines+markers",
                                 line=dict(color=RED))])
    f_ns.update_layout(title="No-show rate by predicted risk decile (test: Jul-Dec 2025)",
                       xaxis_title="Risk decile (10 = highest risk)", yaxis_title="%")

    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Hospital Analytics Dashboard</title>
<style>
body{{margin:0;font-family:Inter,-apple-system,"Segoe UI",sans-serif;background:#f5f6f8;color:#111827}}
header{{background:#0f3d3e;color:#fff;padding:28px 40px}} header h1{{margin:0;font-size:24px}} header p{{margin:6px 0 0;color:#cde7e4}}
nav{{position:sticky;top:0;background:#fff;border-bottom:1px solid #e5e7eb;padding:10px 40px;z-index:10}}
nav a{{margin-right:18px;color:#0f766e;text-decoration:none;font-weight:600;font-size:14px}}
main{{max-width:1200px;margin:0 auto;padding:24px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:12px 0 20px}}
.kpi{{background:#fff;border-radius:10px;padding:16px;box-shadow:0 1px 2px rgba(0,0,0,.06);border:1px solid #eef0f3}}
.kpi .v{{font-size:22px;font-weight:700}} .kpi .l{{color:#6b7280;font-size:13px;margin-top:4px}}
section{{background:#fff;border-radius:12px;padding:20px 24px;margin-bottom:24px;box-shadow:0 1px 2px rgba(0,0,0,.06)}}
section h2{{margin:0 0 4px;font-size:20px}} .q{{color:#6b7280;margin:0 0 12px}} h3{{font-size:15px;margin:18px 0 8px}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:20px}} @media(max-width:900px){{.grid2{{grid-template-columns:1fr}}}}
.tbl{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:13px}}
th{{text-align:left;background:#f9fafb;color:#374151;padding:8px;border-bottom:1px solid #e5e7eb;text-transform:capitalize}}
td{{padding:7px 8px;border-bottom:1px solid #f1f5f9;vertical-align:top}}
.note{{background:#fffbeb;border:1px solid #fde68a;border-radius:8px;padding:10px 14px;font-size:13px;color:#92400e}}
footer{{text-align:center;color:#9ca3af;font-size:12px;padding:20px}}
</style></head><body>
<header><h1>Hospital Operations & Patient Outcomes Analytics</h1>
<p>5-hospital health system · {len(adm):,} admissions · 2024–2025 history · forecasts for Q1 2026 · synthetic data</p></header>
<nav><a href="#quality">Quality</a><a href="#los">Stays & cost</a><a href="#beds">Beds</a><a href="#er">ER & nurses</a>
<a href="#readmit">Readmission AI</a><a href="#noshow">No-shows</a></nav>
<main><div class="kpis">{kpi_html}</div>

<section id="quality"><h2>1. Which hospitals perform worst on quality?</h2>
<p class="q">Score combines readmissions, risk-adjusted stay length, satisfaction, ER waits, ER walk-outs and bed crowding (50 = system average).
Readmissions are compared with what the patient mix predicts, so a hospital with sicker patients is not unfairly penalised.</p>
{table(card)}<div class="grid2"><div>{fig_html(f_oe)}</div><div>{fig_html(f_los)}</div></div></section>

<section id="los"><h2>2. Where do long stays and costs come from?</h2>
<p class="q">Hover the bars for average stay and cost per admission.</p>
<div class="grid2"><div>{fig_html(f_dept)}</div><div><h3>Stay length vs. patient mix</h3>{table(los[["hospital_name", "avg_los", "expected_los", "los_index", "excess_bed_days"]])}</div></div></section>

<section id="beds"><h2>3. Will we run out of beds?</h2>
<p class="q">Winter respiratory season pushes some hospitals past 100% (patients waiting in corridors / the ER). Pick a hospital in the menu.</p>
{fig_html(f_occ)}{fig_html(f_cen)}<h3>Q1 2026 bed capacity warning</h3>{table(beds_w)}</section>

<section id="er"><h2>4. How many ER nurses do we need?</h2>
<p class="q">Core staff is set to expected demand (12 patients per nurse per 12-hour shift); on-call nurses cover busy days up to the 80% upper forecast.</p>
{fig_html(f_er)}<div class="grid2"><div><h3>Q1 2026 nurse plan (nurse-shifts per day)</h3>{table(nplan)}</div>
<div><h3>Forecast accuracy, back-test Q4 2025 (error %, lower is better)</h3>{table(btp)}</div></div></section>

<section id="readmit"><h2>5. Which patients are likely to come back within 30 days?</h2>
<p class="q">Trained on discharges to May 2025, tested on Jun–Nov 2025. Contacting the riskiest 20% at discharge (nurse call + home visit, $350 each) is far more valuable than contacting patients at random.</p>
<div class="kpis">{case_html}</div>
<div class="grid2"><div>{fig_html(f_fac, 440)}</div><div><h3>Model comparison (test set)</h3>{table(cmp_r)}
<h3>Fairness check: does it work equally across groups?</h3>{table(fair_t)}</div></div>
<p class="note">The model is less accurate for younger and Medicaid patients (lower AUC) because they have fewer readmissions to learn from; care teams should not rely on the score alone for those groups.</p>
<h3>Follow-up worklist: highest-risk December 2025 discharges (fake patient IDs)</h3>{table(work_t)}</section>

<section id="noshow"><h2>6. Which appointments will be missed?</h2>
<p class="q">About 1 in 5 outpatient appointments is a no-show. The model ranks bookings by risk so clinics can send extra reminders or overbook.</p>
<div class="grid2"><div>{fig_html(f_ns)}</div><div><h3>Model comparison</h3>{table(cmp_n)}
<h3>Booking lead time & SMS reminders</h3>{table(drivers)}</div></div></section>
</main><footer>All data is synthetic, no real patients · built with Python, SQL (SQLite), scikit-learn and Plotly</footer></body></html>"""
    (OUT / "dashboard.html").write_text(page, encoding="utf-8")
    print(f"Wrote {OUT / 'dashboard.html'} ({(OUT / 'dashboard.html').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    build()
