"""
harmonise.py
------------
Step 1 of the R-LIVER-style pipeline:
  - Standardise sex coding
  - Parse and unify date formats from multiple centres
  - Normalise fibrosis staging (F0-F4 strings → integers)
  - Flag and remove duplicate patient records
  - Validate and flag implausible values (BMI, lab results)
  - Compute derived fields (age at diagnosis, age at visit)
  - Produce a cleaned master dataset + a quality report
"""

import pandas as pd
import numpy as np
from dateutil import parser as dateparser
import warnings
import os

warnings.filterwarnings("ignore")

# ── Constants ─────────────────────────────────────────────────────────────────

SEX_MAP = {
    "m": "M", "male": "M", "1": "M",
    "f": "F", "female": "F", "2": "F",
}

PLAUSIBILITY_RULES = {
    "bmi":          (10.0, 80.0),
    "ALT_UL":       (1.0, 5000.0),
    "AST_UL":       (1.0, 5000.0),
    "bilirubin_mgdL": (0.0, 60.0),
    "GGT_UL":       (1.0, 5000.0),
    "albumin_gdL":  (0.5, 6.0),
    "age_at_diagnosis": (0, 100),
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def safe_parse_date(val):
    """Try to parse a date string regardless of format."""
    if pd.isna(val):
        return pd.NaT
    try:
        return dateparser.parse(str(val), dayfirst=False)
    except Exception:
        return pd.NaT


def normalise_sex(val):
    if pd.isna(val):
        return np.nan
    return SEX_MAP.get(str(val).strip().lower(), np.nan)


def normalise_fibrosis(val):
    """Convert 'F0'-'F4' strings or integers to int 0-4."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip().upper()
    if s.startswith("F"):
        try:
            return int(s[1:])
        except ValueError:
            return np.nan
    try:
        v = int(float(s))
        return v if 0 <= v <= 4 else np.nan
    except (ValueError, TypeError):
        return np.nan


def flag_implausible(df, col, lo, hi):
    """Return boolean series: True where value is out of plausible range."""
    numeric = pd.to_numeric(df[col], errors="coerce")
    return (numeric < lo) | (numeric > hi)


# ── Main harmonisation pipeline ───────────────────────────────────────────────

def harmonise_patients(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Clean and harmonise patient-level data.
    Returns (cleaned_df, quality_report_df).
    """
    issues = []
    df = raw.copy()
    n_raw = len(df)

    # 1. Duplicates
    dupe_mask = df.duplicated()
    n_dupes = dupe_mask.sum()
    if n_dupes:
        issues.append({"check": "Duplicate rows", "affected": n_dupes, "action": "Removed"})
    df = df[~dupe_mask].reset_index(drop=True)

    # 2. Sex normalisation
    df["sex_raw"] = df["sex"]
    df["sex"] = df["sex"].apply(normalise_sex)
    n_sex_unknown = df["sex"].isna().sum()
    if n_sex_unknown:
        issues.append({"check": "Unrecognised sex codes", "affected": n_sex_unknown, "action": "Set to NaN"})

    # 3. Date parsing — date_of_birth & diagnosis_date
    for col in ["date_of_birth", "diagnosis_date"]:
        df[col] = df[col].apply(safe_parse_date)
        n_failed = df[col].isna().sum()
        if n_failed:
            issues.append({"check": f"Unparseable {col}", "affected": n_failed, "action": "Set to NaT"})

    # 4. Fibrosis normalisation
    df["fibrosis_stage_raw"] = df["fibrosis_stage"]
    df["fibrosis_stage"] = df["fibrosis_stage"].apply(normalise_fibrosis).astype("Int64")

    # 5. Recompute age_at_diagnosis from parsed dates (more reliable)
    df["age_at_diagnosis"] = ((df["diagnosis_date"] - df["date_of_birth"])
                               .dt.days / 365.25).round(1)

    # 6. Plausibility flags
    flag_cols = []
    for col, (lo, hi) in PLAUSIBILITY_RULES.items():
        if col in df.columns:
            flag_col = f"flag_{col}"
            df[flag_col] = flag_implausible(df, col, lo, hi)
            flag_cols.append(flag_col)
            n_flagged = df[flag_col].sum()
            if n_flagged:
                issues.append({"check": f"Implausible {col} (<{lo} or >{hi})", "affected": int(n_flagged), "action": "Flagged (not removed)"})
            # Zero out implausible values
            df.loc[df[flag_col], col] = np.nan

    # 7. Missing value summary
    for col in ["sex", "date_of_birth", "diagnosis_date", "bmi", "fibrosis_stage"]:
        n_missing = df[col].isna().sum()
        if n_missing:
            issues.append({"check": f"Missing: {col}", "affected": int(n_missing), "action": "Retained as NaN"})

    quality_report = pd.DataFrame(issues)
    quality_report.insert(0, "step", range(1, len(quality_report) + 1))

    print(f"  Patients raw:     {n_raw}")
    print(f"  After dedup:      {len(df)}")
    print(f"  Quality issues:   {len(quality_report)}")

    return df, quality_report


def harmonise_labs(raw: pd.DataFrame, patients_clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Clean and harmonise lab results.
    Returns (cleaned_df, quality_report_df).
    """
    issues = []
    df = raw.copy()

    # Only keep labs for patients that survived dedup
    valid_ids = set(patients_clean["patient_id"])
    n_orphan = (~df["patient_id"].isin(valid_ids)).sum()
    if n_orphan:
        issues.append({"check": "Orphaned lab records (removed patient)", "affected": int(n_orphan), "action": "Removed"})
    df = df[df["patient_id"].isin(valid_ids)].reset_index(drop=True)

    # Parse visit dates
    df["visit_date"] = df["visit_date"].apply(safe_parse_date)
    n_bad_dates = df["visit_date"].isna().sum()
    if n_bad_dates:
        issues.append({"check": "Unparseable visit_date", "affected": int(n_bad_dates), "action": "Set to NaT"})

    # Plausibility checks on lab values
    lab_cols = ["ALT_UL", "AST_UL", "bilirubin_mgdL", "GGT_UL", "albumin_gdL"]
    for col in lab_cols:
        lo, hi = PLAUSIBILITY_RULES[col]
        flag_col = f"flag_{col}"
        df[flag_col] = flag_implausible(df, col, lo, hi)
        n_flagged = df[flag_col].sum()
        if n_flagged:
            issues.append({"check": f"Implausible {col}", "affected": int(n_flagged), "action": "Flagged + set NaN"})
        df.loc[df[flag_col], col] = np.nan

    # Merge patient info (sex, diagnosis, dob) for downstream analysis
    df = df.merge(
        patients_clean[["patient_id", "sex", "diagnosis", "date_of_birth", "age_at_diagnosis"]],
        on="patient_id", how="left"
    )

    # Age at visit
    df["age_at_visit"] = ((df["visit_date"] - df["date_of_birth"]).dt.days / 365.25).round(1)

    quality_report = pd.DataFrame(issues)
    if len(quality_report):
        quality_report.insert(0, "step", range(1, len(quality_report) + 1))

    print(f"  Lab results kept: {len(df)}")
    print(f"  Quality issues:   {len(quality_report)}")

    return df, quality_report


if __name__ == "__main__":
    print("\n── Harmonising patient data ──────────────────────────────")
    patients_raw = pd.read_csv("data/patients.csv")
    patients_clean, pat_report = harmonise_patients(patients_raw)

    print("\n── Harmonising lab results ───────────────────────────────")
    labs_raw = pd.read_csv("data/lab_results.csv")
    labs_clean, lab_report = harmonise_labs(labs_raw, patients_clean)

    os.makedirs("data", exist_ok=True)
    patients_clean.to_csv("data/patients_clean.csv", index=False)
    labs_clean.to_csv("data/labs_clean.csv", index=False)
    pat_report.to_csv("reports/patient_quality_report.csv", index=False)
    lab_report.to_csv("reports/lab_quality_report.csv", index=False)

    print("\n── Quality Report: Patients ──────────────────────────────")
    print(pat_report.to_string(index=False))
    print("\n── Quality Report: Labs ──────────────────────────────────")
    print(lab_report.to_string(index=False))
    print("\nAll cleaned files saved to data/ and reports/")
