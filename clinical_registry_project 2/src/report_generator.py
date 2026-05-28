"""
report_generator.py
--------------------
Step 4: Generate a self-contained HTML report from all pipeline outputs.
The report embeds all PNG figures as base64 and includes the key CSV tables.
"""

import pandas as pd
import base64
import os
from pathlib import Path
from datetime import datetime

FIGURES = [
    ("fig1_centre_completeness.png",  "Figure 1 — Data Completeness by Centre"),
    ("fig2_demographics.png",         "Figure 2 — Patient Demographics"),
    ("fig3_lab_distributions.png",    "Figure 3 — Lab Value Distributions"),
    ("fig4_longitudinal_ALT.png",     "Figure 4 — Longitudinal ALT Trend"),
    ("fig5_fib4_score.png",           "Figure 5 — FIB-4 Fibrosis Risk Score"),
    ("fig6_correlation_matrix.png",   "Figure 6 — Lab Value Correlations"),
    ("fig7_logistic_regression.png",  "Figure 7 — Cirrhosis Prediction Model"),
    ("fig8_visit_retention.png",      "Figure 8 — Visit Retention"),
    ("fig9_quality_heatmap.png",      "Figure 9 — Quality Heatmap"),
]

TABLES = [
    ("table1_summary_statistics.csv",  "Table 1 — Summary Statistics by Diagnosis"),
    ("patient_quality_report.csv",     "Table 2 — Patient Data Quality Report"),
    ("lab_quality_report.csv",         "Table 3 — Lab Data Quality Report"),
    ("normality_tests.csv",            "Table 4 — Normality Tests"),
    ("kruskal_wallis_results.csv",     "Table 5 — Kruskal-Wallis: Lab ~ Diagnosis"),
    ("logistic_regression_cirrhosis.csv", "Table 6 — Logistic Regression: Cirrhosis"),
    ("visit_retention.csv",            "Table 7 — Visit Retention"),
]

CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: 'Segoe UI', Arial, sans-serif; background: #f4f7fb; color: #222; }
header { background: #1B3A6B; color: white; padding: 2rem 3rem; }
header h1 { font-size: 2rem; font-weight: 700; }
header p  { font-size: 1rem; color: #BDD4F0; margin-top: .4rem; }
nav { background: #2E75B6; padding: .6rem 3rem; display: flex; gap: 1.5rem; flex-wrap: wrap; }
nav a { color: #EBF2FA; text-decoration: none; font-size: .9rem; font-weight: 500; }
nav a:hover { text-decoration: underline; }
main { max-width: 1200px; margin: 0 auto; padding: 2rem; }
section { margin-bottom: 3rem; }
h2 { color: #1B3A6B; font-size: 1.25rem; border-bottom: 3px solid #2E75B6;
     padding-bottom: .4rem; margin-bottom: 1.2rem; }
.card { background: white; border-radius: 8px; box-shadow: 0 2px 8px #0001;
        padding: 1.5rem; margin-bottom: 1.5rem; }
.card h3 { color: #2E75B6; font-size: 1rem; margin-bottom: 1rem; }
.card img { width: 100%; border-radius: 4px; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; }
.grid3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.5rem; }
table { width: 100%; border-collapse: collapse; font-size: .88rem; }
thead tr { background: #1B3A6B; color: white; }
th, td { padding: .55rem .8rem; text-align: left; border-bottom: 1px solid #e2e8f0; }
tbody tr:nth-child(even) { background: #EBF2FA; }
tbody tr:hover { background: #d0e4f7; }
.badge { display: inline-block; padding: .2rem .6rem; border-radius: 4px;
         font-size: .78rem; font-weight: 600; }
.badge-ok  { background: #d4edda; color: #155724; }
.badge-bad { background: #f8d7da; color: #721c24; }
.stats-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-bottom: 2rem; }
.stat-card { background: white; border-radius: 8px; box-shadow: 0 2px 8px #0001;
             padding: 1.2rem; text-align: center; border-top: 4px solid #2E75B6; }
.stat-card .num { font-size: 2rem; font-weight: 700; color: #1B3A6B; }
.stat-card .lbl { font-size: .85rem; color: #666; margin-top: .3rem; }
footer { background: #1B3A6B; color: #BDD4F0; text-align: center; padding: 1.2rem; font-size: .85rem; }
@media (max-width: 768px) { .grid2, .grid3, .stats-grid { grid-template-columns: 1fr; } }
"""


def img_to_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def df_to_html_table(df):
    rows = ""
    for _, row in df.iterrows():
        cells = ""
        for val in row:
            s = str(val)
            if s in ("Yes", "True"):
                s = f'<span class="badge badge-ok">{s}</span>'
            elif s in ("No", "False"):
                s = f'<span class="badge badge-bad">{s}</span>'
            cells += f"<td>{s}</td>"
        rows += f"<tr>{cells}</tr>"
    headers = "".join(f"<th>{c}</th>" for c in df.columns)
    return f"<table><thead><tr>{headers}</tr></thead><tbody>{rows}</tbody></table>"


def build_report():
    os.makedirs("reports", exist_ok=True)

    # Load key stats for summary cards
    try:
        patients = pd.read_csv("data/patients_clean.csv")
        labs     = pd.read_csv("data/labs_clean.csv")
        n_patients  = len(patients)
        n_centres   = patients["centre_id"].nunique()
        n_diagnoses = patients["diagnosis"].nunique()
        n_visits    = len(labs)
    except Exception:
        n_patients = n_centres = n_diagnoses = n_visits = "N/A"

    # Build figure cards HTML
    all_figs_html = ""
    for fname, caption in FIGURES:
        fpath = f"reports/{fname}"
        if not os.path.exists(fpath):
            continue
        b64 = img_to_b64(fpath)
        all_figs_html += f"""
        <div class="card">
          <h3>{caption}</h3>
          <img src="data:image/png;base64,{b64}" alt="{caption}" />
        </div>"""

    # Build tables HTML
    all_tables_html = ""
    for fname, caption in TABLES:
        fpath = f"reports/{fname}"
        if not os.path.exists(fpath):
            continue
        try:
            df = pd.read_csv(fpath)
            all_tables_html += f"""
        <div class="card">
          <h3>{caption}</h3>
          {df_to_html_table(df)}
        </div>"""
        except Exception:
            pass

    now = datetime.now().strftime("%d %B %Y, %H:%M")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>R-LIVER Registry — Analysis Report</title>
  <style>{CSS}</style>
</head>
<body>
<header>
  <h1>R-LIVER Clinical Registry — Analysis Report</h1>
  <p>Multi-Centre Rare Liver Disease Data · Synthetic Demo · Generated {now}</p>
</header>
<nav>
  <a href="#overview">Overview</a>
  <a href="#figures">Figures</a>
  <a href="#tables">Tables</a>
</nav>
<main>

  <section id="overview">
    <h2>Registry Overview</h2>
    <div class="stats-grid">
      <div class="stat-card"><div class="num">{n_patients}</div><div class="lbl">Patients (cleaned)</div></div>
      <div class="stat-card"><div class="num">{n_centres}</div><div class="lbl">International Centres</div></div>
      <div class="stat-card"><div class="num">{n_diagnoses}</div><div class="lbl">Rare Liver Diseases</div></div>
      <div class="stat-card"><div class="num">{n_visits}</div><div class="lbl">Lab Visit Records</div></div>
    </div>
    <div class="card">
      <h3>About This Project</h3>
      <p style="line-height:1.7;color:#444;">
        This pipeline simulates the data lifecycle of the <strong>ERN RARE-LIVER / R-LIVER</strong> clinical registry.
        It generates synthetic patient and laboratory data from 8 international centres,
        intentionally introducing realistic data quality issues (inconsistent coding, date format variation,
        implausible values, duplicates). The harmonisation step detects and resolves all issues.
        The analysis step produces clinical summary statistics, longitudinal lab trends, fibrosis risk scoring,
        and a logistic regression model for cirrhosis prediction.
      </p>
      <p style="margin-top:1rem;line-height:1.7;color:#444;">
        <strong>Tools used:</strong> Python · pandas · NumPy · SciPy · scikit-learn · matplotlib
      </p>
    </div>
  </section>

  <section id="figures">
    <h2>Analysis Figures</h2>
    {all_figs_html}
  </section>

  <section id="tables">
    <h2>Data Tables</h2>
    {all_tables_html}
  </section>

</main>
<footer>
  R-LIVER Registry Pipeline · Imtiyaz Ansari · University of Hamburg ·
  imtiyazansari.d08@gmail.com
</footer>
</body>
</html>"""

    out_path = "reports/RLIVER_Report.html"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  ✓ RLIVER_Report.html  ({round(os.path.getsize(out_path)/1024)}KB)")


if __name__ == "__main__":
    print("\n── Generating HTML report ────────────────────────────────")
    build_report()
    print("  Open reports/RLIVER_Report.html in any browser.")
