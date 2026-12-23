# R-LIVER Clinical Registry Pipeline
### Multi-Centre Rare Liver Disease Data — Analysis & Quality Control

> A portfolio project simulating the data engineering and analysis workflow of a clinical patient registry, inspired by the **ERN RARE-LIVER / R-LIVER** registry structure. Built as part of a job application to the UKE Hamburg data management team.

---

## What This Project Does

Clinical registries like R-LIVER collect data from **50+ international centres**. Each centre may encode data differently (date formats, sex codes, staging scales). This pipeline:

1. **Generates** realistic synthetic multi-centre patient and lab data — with intentional quality issues (duplicates, inconsistent coding, out-of-range values, missing fields)
2. **Harmonises** all data into a single clean, validated master dataset
3. **Analyses and visualises** the registry: demographics, lab distributions, longitudinal trends, fibrosis risk scoring, and centre-level completeness

---

## Project Structure

```
clinical_registry_project/
├── run_pipeline.py          ← Run this to execute everything
├── requirements.txt
├── src/
│   ├── generate_data.py     ← Synthetic data generator (8 centres, 400 patients, ~1400 lab visits)
│   ├── harmonise.py         ← Data cleaning, QC, harmonisation
│   └── analyse.py           ← Analysis, statistics, visualisations
├── data/                    ← Generated on run
│   ├── patients_raw.csv
│   ├── lab_results_raw.csv
│   ├── patients_clean.csv
│   └── labs_clean.csv
└── reports/                 ← Generated on run
    ├── patient_quality_report.csv
    ├── lab_quality_report.csv
    ├── centre_completeness.csv
    ├── table1_summary_statistics.csv
    ├── fib4_by_diagnosis.csv
    ├── fig1_centre_completeness.png
    ├── fig2_demographics.png
    ├── fig3_lab_distributions.png
    ├── fig4_longitudinal_ALT.png
    └── fig5_fib4_score.png
```

---

## Diseases Covered

| Code   | Disease |
|--------|---------|
| PSC    | Primary Sclerosing Cholangitis |
| PBC    | Primary Biliary Cholangitis |
| AIH    | Autoimmune Hepatitis |
| NASH   | Non-Alcoholic Steatohepatitis |
| WD     | Wilson's Disease |
| A1ATD  | Alpha-1 Antitrypsin Deficiency |
| CF-liver | Cystic Fibrosis-related liver disease |

---

## Data Quality Issues Handled

| Issue | Method |
|-------|--------|
| Inconsistent sex coding (`M`, `Male`, `male`, `1`, `m`) | Normalised to `M`/`F` |
| Mixed date formats (`%Y-%m-%d`, `%d.%m.%Y`, `%m/%d/%Y`, `%d-%b-%Y`) | `dateutil.parser` |
| Fibrosis staging (`F0`–`F4` strings vs integers) | Stripped prefix, cast to `Int64` |
| Duplicate patient rows | Detected with `df.duplicated()`, removed |
| Implausible lab values (e.g. ALT = 9999, BMI = -1) | Flagged + set to `NaN` |
| Missing values across centres | Counted per field, retained with flags |
| Orphaned lab records (patients removed by dedup) | Dropped on merge |

---

## Analysis Outputs

| Figure | Description |
|--------|-------------|
| `fig1_centre_completeness.png` | Bar chart: % completeness per field per centre |
| `fig2_demographics.png` | Diagnosis counts, age-at-diagnosis boxplots, sex distribution |
| `fig3_lab_distributions.png` | Histograms: ALT, AST, bilirubin, GGT, albumin |
| `fig4_longitudinal_ALT.png` | Median ALT ± IQR across visits, by diagnosis |
| `fig5_fib4_score.png` | FIB-4 proxy score distribution and by-diagnosis boxplots |

---

## Setup & Run

```bash
# 1. Clone / download the project
# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline
python run_pipeline.py

# 4. Start the interactive Streamlit dashboard
streamlit run dashboard.py
```

Outputs are written to `data/` and `reports/`.

---

## Skills Demonstrated

- **pandas**: data cleaning, merging, groupby, reshaping, date parsing, type casting
- **Data harmonisation**: multi-source standardisation, plausibility validation, quality reporting
- **Statistical analysis**: descriptive statistics, distributional analysis, longitudinal trends
- **matplotlib**: multi-panel figures, boxplots, histograms, bar charts, publication-ready styling
- **Clinical data concepts**: FIB-4 fibrosis scoring, liver enzyme interpretation, registry structure
- **Modular Python**: reusable functions, pipeline architecture, separation of concerns
- **Documentation**: structured README, inline docstrings, reproducible outputs

---

## Author

**Imtiyaz Ansari**  
MSc Industrial Mathematics, University of Hamburg  
imtiyazansari.d08@gmail.com | [LinkedIn](https://linkedin.com/in/imtiyaz-ansari-3332bb190)
