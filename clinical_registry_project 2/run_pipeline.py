"""
run_pipeline.py
---------------
Master script — runs the full R-LIVER-style pipeline end to end:

  Step 0: Generate synthetic multi-centre clinical registry data
  Step 1: Harmonise + quality-check data
  Step 2: Analyse + visualise
  Step 3: Advanced statistical analysis
  Step 4: Generate self-contained HTML report

Usage:
    python run_pipeline.py

All outputs are written to data/ and reports/
"""

import os, sys
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
from src.generate_data    import generate_patients, generate_lab_results
from src.harmonise        import harmonise_patients, harmonise_labs
from src.analyse          import (
    plot_centre_completeness, plot_demographics,
    plot_lab_distributions, plot_longitudinal_trend,
    plot_fib4, generate_summary_table,
)
from src.stats_analysis   import (
    test_normality, test_lab_by_diagnosis, test_sex_by_diagnosis,
    plot_correlation_matrix, logistic_regression_cirrhosis,
    plot_visit_retention, plot_quality_heatmap,
)
from src.report_generator import build_report

os.makedirs("data",    exist_ok=True)
os.makedirs("reports", exist_ok=True)


def main():
    print("=" * 60)
    print("  R-LIVER Clinical Registry Pipeline")
    print("  Rare Liver Disease Data — Synthetic Demo")
    print("=" * 60)

    # ── Step 0 ────────────────────────────────────────────────
    print("\n[Step 0] Generating synthetic registry data...")
    patients_raw = generate_patients(400)
    labs_raw     = generate_lab_results(patients_raw)
    patients_raw.to_csv("data/patients_raw.csv",     index=False)
    labs_raw.to_csv("data/lab_results_raw.csv",      index=False)
    print(f"  Patients (raw):    {len(patients_raw)} rows")
    print(f"  Lab records (raw): {len(labs_raw)} rows")

    # ── Step 1 ────────────────────────────────────────────────
    print("\n[Step 1] Harmonising and quality-checking data...")
    patients_clean, pat_qc = harmonise_patients(patients_raw)
    labs_clean,     lab_qc = harmonise_labs(labs_raw, patients_clean)
    patients_clean.to_csv("data/patients_clean.csv", index=False)
    labs_clean.to_csv("data/labs_clean.csv",         index=False)
    pat_qc.to_csv("reports/patient_quality_report.csv", index=False)
    lab_qc.to_csv("reports/lab_quality_report.csv",     index=False)
    print("\n  Patient QC report:")
    if len(pat_qc):
        print(pat_qc[["check","affected","action"]].to_string(index=False))

    # ── Step 2 ────────────────────────────────────────────────
    print("\n[Step 2] Analysis & visualisation...")
    plot_centre_completeness(patients_clean)
    plot_demographics(patients_clean)
    plot_lab_distributions(labs_clean)
    plot_longitudinal_trend(labs_clean)
    plot_fib4(labs_clean)
    summary = generate_summary_table(patients_clean, labs_clean)
    print("\n  Summary statistics:")
    print(summary.to_string())

    # ── Step 3 ────────────────────────────────────────────────
    print("\n[Step 3] Statistical analysis...")
    test_normality(labs_clean)
    test_lab_by_diagnosis(labs_clean)
    test_sex_by_diagnosis(patients_clean)
    plot_correlation_matrix(labs_clean)
    logistic_regression_cirrhosis(patients_clean, labs_clean)
    plot_visit_retention(labs_clean)
    plot_quality_heatmap(patients_clean, labs_clean)

    # ── Step 4 ────────────────────────────────────────────────
    print("\n[Step 4] Generating HTML report...")
    build_report()

    # ── Summary ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Pipeline complete. Outputs:")
    for f in sorted(os.listdir("reports")):
        size = os.path.getsize(f"reports/{f}")
        print(f"    reports/{f:<45} {size//1024:>4} KB")
    print("=" * 60)
    print("\n  ➜  Open reports/RLIVER_Report.html in your browser.")


if __name__ == "__main__":
    main()
