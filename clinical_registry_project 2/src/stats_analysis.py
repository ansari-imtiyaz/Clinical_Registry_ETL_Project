"""
stats_analysis.py
-----------------
Step 3: Advanced statistical analysis of the cleaned registry data.

Covers:
  - Normality testing (Shapiro-Wilk)
  - Group comparisons: Mann-Whitney U, Kruskal-Wallis, Chi-squared
  - Correlation matrix of lab values
  - Logistic regression: predictors of cirrhosis
  - Kaplan-Meier-style visit retention curve
  - All results saved to reports/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve
import warnings
import os

warnings.filterwarnings("ignore")
os.makedirs("reports", exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 120,
})

PALETTE = {
    "PSC": "#2E75B6", "PBC": "#ED7D31", "AIH": "#A9D18E",
    "NASH": "#FFC000", "WD": "#9E48A0", "A1ATD": "#C00000", "CF-liver": "#4BACC6",
}


# ── 1. Normality tests ────────────────────────────────────────────────────────

def test_normality(labs: pd.DataFrame) -> pd.DataFrame:
    lab_cols = ["ALT_UL", "AST_UL", "bilirubin_mgdL", "GGT_UL", "albumin_gdL"]
    results = []
    for col in lab_cols:
        data = labs[col].dropna()
        if len(data) > 5000:
            data = data.sample(5000, random_state=42)
        stat, p = stats.shapiro(data)
        results.append({
            "Variable": col,
            "n": len(data),
            "Shapiro-Wilk W": round(stat, 4),
            "p-value": round(p, 6),
            "Normal (p>0.05)": "Yes" if p > 0.05 else "No"
        })
    df = pd.DataFrame(results)
    df.to_csv("reports/normality_tests.csv", index=False)
    print("  ✓ normality_tests.csv")
    return df


# ── 2. Kruskal-Wallis: lab values differ by diagnosis? ────────────────────────

def test_lab_by_diagnosis(labs: pd.DataFrame) -> pd.DataFrame:
    lab_cols = ["ALT_UL", "AST_UL", "bilirubin_mgdL", "GGT_UL", "albumin_gdL"]
    results = []
    diagnoses = labs["diagnosis"].dropna().unique()

    for col in lab_cols:
        groups = [labs.loc[labs["diagnosis"] == d, col].dropna().values for d in diagnoses]
        groups = [g for g in groups if len(g) >= 5]
        if len(groups) < 2:
            continue
        stat, p = stats.kruskal(*groups)
        results.append({
            "Lab variable": col,
            "Kruskal-Wallis H": round(stat, 3),
            "p-value": round(p, 6),
            "Significant (p<0.05)": "Yes" if p < 0.05 else "No"
        })

    df = pd.DataFrame(results)
    df.to_csv("reports/kruskal_wallis_results.csv", index=False)
    print("  ✓ kruskal_wallis_results.csv")
    return df


# ── 3. Chi-squared: sex distribution differs by diagnosis? ───────────────────

def test_sex_by_diagnosis(patients: pd.DataFrame) -> dict:
    ct = pd.crosstab(patients["diagnosis"], patients["sex"])
    chi2, p, dof, expected = stats.chi2_contingency(ct)
    result = {
        "test": "Chi-squared",
        "chi2": round(chi2, 3),
        "p_value": round(p, 6),
        "dof": dof,
        "significant": p < 0.05,
    }
    pd.DataFrame([result]).to_csv("reports/chi2_sex_by_diagnosis.csv", index=False)
    print("  ✓ chi2_sex_by_diagnosis.csv")
    return result


# ── 4. Correlation matrix of lab values ──────────────────────────────────────

def plot_correlation_matrix(labs: pd.DataFrame):
    lab_cols = ["ALT_UL", "AST_UL", "bilirubin_mgdL", "GGT_UL", "albumin_gdL"]
    corr = labs[lab_cols].corr(method="spearman")
    corr.to_csv("reports/lab_correlation_matrix.csv")

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, label="Spearman ρ")
    ax.set_xticks(range(len(lab_cols)))
    ax.set_yticks(range(len(lab_cols)))
    labels = ["ALT", "AST", "Bilirubin", "GGT", "Albumin"]
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    for i in range(len(lab_cols)):
        for j in range(len(lab_cols)):
            val = corr.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=9, color="white" if abs(val) > 0.5 else "black")
    ax.set_title("Spearman Correlation — Lab Values", fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig("reports/fig6_correlation_matrix.png", bbox_inches="tight")
    plt.close()
    print("  ✓ fig6_correlation_matrix.png")


# ── 5. Logistic regression: predictors of cirrhosis ─────────────────────────

def logistic_regression_cirrhosis(patients: pd.DataFrame, labs: pd.DataFrame):
    # Merge first-visit labs into patient data
    first_visit = (
        labs.sort_values("visit_num")
            .groupby("patient_id")
            .first()
            .reset_index()[["patient_id", "ALT_UL", "AST_UL", "bilirubin_mgdL", "albumin_gdL", "GGT_UL"]]
    )
    df = patients.merge(first_visit, on="patient_id", how="left")
    df = df.dropna(subset=["cirrhosis", "age_at_diagnosis", "bmi",
                            "ALT_UL", "AST_UL", "bilirubin_mgdL", "albumin_gdL"])
    df["sex_num"] = (df["sex"] == "F").astype(int)

    features = ["age_at_diagnosis", "sex_num", "bmi", "ALT_UL", "AST_UL",
                "bilirubin_mgdL", "albumin_gdL", "GGT_UL"]
    df = df.dropna(subset=features + ["cirrhosis"])
    y = df["cirrhosis"].astype(int)

    if y.nunique() < 2 or len(df) < 30:
        print("  ! Skipping logistic regression — insufficient data")
        return

    X = df[features].fillna(df[features].median())
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(max_iter=500, random_state=42)
    model.fit(X_scaled, y)

    y_prob = model.predict_proba(X_scaled)[:, 1]
    auc = roc_auc_score(y, y_prob)

    # Coefficients table
    coef_df = pd.DataFrame({
        "Feature": features,
        "Coefficient": model.coef_[0].round(4),
        "Odds Ratio": np.exp(model.coef_[0]).round(4),
    }).sort_values("Odds Ratio", ascending=False)
    coef_df.to_csv("reports/logistic_regression_cirrhosis.csv", index=False)

    # ROC curve
    fpr, tpr, _ = roc_curve(y, y_prob)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ROC
    axes[0].plot(fpr, tpr, color="#2E75B6", linewidth=2, label=f"AUC = {auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve — Cirrhosis Prediction", fontweight="bold")
    axes[0].legend(fontsize=10)

    # Feature importance (odds ratios)
    colors = ["#C00000" if v > 1 else "#2E75B6" for v in coef_df["Odds Ratio"]]
    axes[1].barh(coef_df["Feature"], coef_df["Odds Ratio"], color=colors, alpha=0.85)
    axes[1].axvline(1.0, color="black", linewidth=1, linestyle="--", alpha=0.6)
    axes[1].set_xlabel("Odds Ratio")
    axes[1].set_title("Logistic Regression — Odds Ratios\n(Outcome: Cirrhosis)", fontweight="bold")

    plt.tight_layout()
    plt.savefig("reports/fig7_logistic_regression.png", bbox_inches="tight")
    plt.close()
    print(f"  ✓ fig7_logistic_regression.png  (AUC={auc:.3f})")
    return coef_df


# ── 6. Visit retention curve ─────────────────────────────────────────────────

def plot_visit_retention(labs: pd.DataFrame):
    """How many patients return for each successive visit?"""
    retention = labs.groupby("visit_num")["patient_id"].nunique().reset_index()
    retention.columns = ["visit_num", "n_patients"]
    retention["retention_pct"] = (retention["n_patients"] / retention["n_patients"].iloc[0] * 100).round(1)
    retention.to_csv("reports/visit_retention.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(retention["visit_num"], retention["retention_pct"],
           color="#2E75B6", alpha=0.85, edgecolor="white")
    for _, row in retention.iterrows():
        ax.text(row["visit_num"], row["retention_pct"] + 0.8,
                f'{row["n_patients"]}\n({row["retention_pct"]}%)',
                ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("Visit Number")
    ax.set_ylabel("% Patients with Data")
    ax.set_ylim(0, 115)
    ax.set_title("Registry Visit Retention — Patients with Data per Visit", fontweight="bold")
    plt.tight_layout()
    plt.savefig("reports/fig8_visit_retention.png", bbox_inches="tight")
    plt.close()
    print("  ✓ fig8_visit_retention.png")


# ── 7. Per-centre data quality heatmap ──────────────────────────────────────

def plot_quality_heatmap(patients: pd.DataFrame, labs: pd.DataFrame):
    CENTRES_SHORT = {
        "DE_HH": "Hamburg", "DE_MU": "Munich", "GB_LON": "London",
        "NL_AMS": "Amsterdam", "FR_PAR": "Paris",
        "IT_MIL": "Milan", "SE_STO": "Stockholm", "PL_WAR": "Warsaw",
    }
    pat_cols = ["sex", "date_of_birth", "bmi", "fibrosis_stage", "cirrhosis"]
    lab_cols = ["ALT_UL", "AST_UL", "bilirubin_mgdL", "albumin_gdL"]

    rows = []
    for centre, grp in patients.groupby("centre_id"):
        lab_grp = labs[labs["centre_id"] == centre]
        row = {"Centre": CENTRES_SHORT.get(centre, centre)}
        for col in pat_cols:
            row[col] = round(grp[col].notna().mean() * 100, 1)
        for col in lab_cols:
            row[col] = round(lab_grp[col].notna().mean() * 100, 1)
        rows.append(row)

    df = pd.DataFrame(rows).set_index("Centre")
    df.to_csv("reports/centre_quality_heatmap.csv")

    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.imshow(df.values.astype(float), cmap="RdYlGn", vmin=60, vmax=100, aspect="auto")
    plt.colorbar(im, ax=ax, label="Completeness (%)")
    ax.set_xticks(range(len(df.columns)))
    ax.set_xticklabels(df.columns, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(len(df.index)))
    ax.set_yticklabels(df.index, fontsize=9)
    for i in range(len(df.index)):
        for j in range(len(df.columns)):
            ax.text(j, i, f"{df.values[i, j]:.0f}%", ha="center", va="center", fontsize=8)
    ax.set_title("Data Completeness Heatmap — All Centres & Fields", fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig("reports/fig9_quality_heatmap.png", bbox_inches="tight")
    plt.close()
    print("  ✓ fig9_quality_heatmap.png")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    patients = pd.read_csv("data/patients_clean.csv", parse_dates=["date_of_birth", "diagnosis_date"])
    labs     = pd.read_csv("data/labs_clean.csv",     parse_dates=["visit_date", "date_of_birth"])

    print("\n── Running statistical analysis ──────────────────────────")
    norm_df  = test_normality(labs)
    kw_df    = test_lab_by_diagnosis(labs)
    chi_res  = test_sex_by_diagnosis(patients)
    plot_correlation_matrix(labs)
    coef_df  = logistic_regression_cirrhosis(patients, labs)
    plot_visit_retention(labs)
    plot_quality_heatmap(patients, labs)

    print("\n── Normality Tests ───────────────────────────────────────")
    print(norm_df.to_string(index=False))
    print("\n── Kruskal-Wallis (lab ~ diagnosis) ──────────────────────")
    print(kw_df.to_string(index=False))
    print(f"\n── Chi-squared (sex ~ diagnosis): χ²={chi_res['chi2']}, p={chi_res['p_value']}")
    if coef_df is not None:
        print("\n── Logistic Regression Coefficients ─────────────────────")
        print(coef_df.to_string(index=False))
    print("\nAll statistical outputs saved to reports/")
