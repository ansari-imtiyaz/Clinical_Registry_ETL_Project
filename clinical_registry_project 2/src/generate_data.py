"""
generate_data.py
----------------
Generates synthetic multi-centre clinical registry data simulating a
rare liver disease registry (inspired by ERN RARE-LIVER / R-LIVER).

Produces two CSV files:
  - data/patients.csv       : one row per patient per centre
  - data/lab_results.csv    : longitudinal lab measurements per patient

Intentionally introduces realistic data quality issues:
  - Missing values
  - Inconsistent coding (e.g. M/F vs Male/Female)
  - Out-of-range / implausible values
  - Duplicate entries
  - Date format inconsistencies across "centres"
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

random.seed(42)
np.random.seed(42)

CENTRES = {
    "DE_HH":  "Hamburg, Germany",
    "DE_MU":  "Munich, Germany",
    "GB_LON": "London, UK",
    "NL_AMS": "Amsterdam, Netherlands",
    "FR_PAR": "Paris, France",
    "IT_MIL": "Milan, Italy",
    "SE_STO": "Stockholm, Sweden",
    "PL_WAR": "Warsaw, Poland",
}

DIAGNOSES = ["PSC", "PBC", "AIH", "NASH", "WD", "A1ATD", "CF-liver"]
DIAGNOSIS_CODES = {d: i+1 for i, d in enumerate(DIAGNOSES)}

SEX_VARIANTS = {
    "M": ["M", "Male", "male", "m", "1"],
    "F": ["F", "Female", "female", "f", "2"],
}

DATE_FORMATS = ["%Y-%m-%d", "%d.%m.%Y", "%m/%d/%Y", "%d-%b-%Y"]


def random_date(start_year=2005, end_year=2023):
    start = datetime(start_year, 1, 1)
    end = datetime(end_year, 12, 31)
    return start + timedelta(days=random.randint(0, (end - start).days))


def format_date(dt, fmt):
    return dt.strftime(fmt)


def generate_patients(n=400):
    rows = []
    patient_id = 1000

    for _ in range(n):
        centre = random.choice(list(CENTRES.keys()))
        date_fmt = random.choice(DATE_FORMATS)  # centre-specific format inconsistency

        sex_key = random.choice(["M", "F"])
        # Introduce inconsistent sex coding
        sex_val = random.choice(SEX_VARIANTS[sex_key])

        dob = random_date(1940, 2005)
        diagnosis_date = random_date(2005, 2023)
        diagnosis = random.choice(DIAGNOSES)

        # Age at diagnosis
        age_at_dx = (diagnosis_date - dob).days // 365

        # BMI — intentionally introduce some out-of-range values
        bmi = round(np.random.normal(25.5, 4.5), 1)
        if random.random() < 0.04:
            bmi = random.choice([999, -1, 0.5])  # implausible values

        # Fibrosis stage (0–4), some centres use F0-F4 string, others integer
        fibrosis_raw = random.randint(0, 4)
        if centre in ["GB_LON", "FR_PAR"]:
            fibrosis = f"F{fibrosis_raw}"
        else:
            fibrosis = fibrosis_raw

        # Missing values
        bmi = np.nan if random.random() < 0.08 else bmi
        fibrosis = np.nan if random.random() < 0.12 else fibrosis
        age_at_dx = np.nan if random.random() < 0.05 else age_at_dx

        rows.append({
            "patient_id":       f"PAT{patient_id}",
            "centre_id":        centre,
            "sex":              sex_val,
            "date_of_birth":    format_date(dob, date_fmt),
            "diagnosis":        diagnosis,
            "diagnosis_date":   format_date(diagnosis_date, date_fmt),
            "age_at_diagnosis": age_at_dx,
            "bmi":              bmi,
            "fibrosis_stage":   fibrosis,
            "cirrhosis":        random.choice([0, 1, np.nan]) if random.random() > 0.1 else np.nan,
        })
        patient_id += 1

    df = pd.DataFrame(rows)

    # Inject ~15 duplicate rows
    dupes = df.sample(15, random_state=7).copy()
    df = pd.concat([df, dupes], ignore_index=True)

    return df


def generate_lab_results(patients_df):
    rows = []
    patient_ids = patients_df["patient_id"].unique()

    for pid in patient_ids:
        n_visits = random.randint(1, 6)
        base_date = random_date(2010, 2022)

        for v in range(n_visits):
            visit_date = base_date + timedelta(days=v * random.randint(90, 365))
            centre = patients_df.loc[patients_df["patient_id"] == pid, "centre_id"].iloc[0]
            date_fmt = random.choice(DATE_FORMATS)

            # ALT (normal: 7-56 U/L) — some implausible values
            alt = round(np.random.lognormal(3.5, 0.7), 1)
            if random.random() < 0.03:
                alt = random.choice([-5, 9999])

            # AST
            ast = round(np.random.lognormal(3.3, 0.6), 1)

            # Bilirubin (normal: 0.1-1.2 mg/dL)
            bilirubin = round(abs(np.random.normal(1.0, 0.8)), 2)

            # GGT
            ggt = round(np.random.lognormal(3.8, 0.9), 1)

            # Albumin (normal: 3.5-5.0 g/dL)
            albumin = round(np.random.normal(4.0, 0.5), 2)

            # Introduce missings
            alt       = np.nan if random.random() < 0.07 else alt
            bilirubin = np.nan if random.random() < 0.09 else bilirubin
            albumin   = np.nan if random.random() < 0.06 else albumin

            rows.append({
                "patient_id":  pid,
                "centre_id":   centre,
                "visit_date":  format_date(visit_date, date_fmt),
                "visit_num":   v + 1,
                "ALT_UL":      alt,
                "AST_UL":      ast,
                "bilirubin_mgdL": bilirubin,
                "GGT_UL":      ggt,
                "albumin_gdL": albumin,
            })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    print("Generating synthetic patient registry data...")
    patients = generate_patients(400)
    labs = generate_lab_results(patients)

    patients.to_csv("data/patients.csv", index=False)
    labs.to_csv("data/lab_results.csv", index=False)

    print(f"  patients.csv    : {len(patients)} rows  ({patients.duplicated().sum()} duplicates injected)")
    print(f"  lab_results.csv : {len(labs)} rows")
    print("Done.")
