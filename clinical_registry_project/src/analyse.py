"""
analyse.py
----------
Step 2 of the R-LIVER-style pipeline:
  - Centre-level completeness & data quality summary
  - Patient demographics by diagnosis
  - Lab value distributions and longitudinal trends
  - Disease progression indicator (simplified FIB-4 score)
  - All outputs saved as publication-ready PNG figures + CSV tables
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator
import os
import warnings

warnings.filterwarnings("ignore")

# ── Style ──────────────────────────────────────────────────────────────────────
PALETTE = {
    "PSC":   "#2E75B6",
    "PBC":   "#ED7D31",
    "AIH":   "#A9D18E",
    "NASH":  "#FFC000",
    "WD":    "#9E48A0",
    "A1ATD": "#C00000",
    "CF-liver": "#4BACC6",
}
CENTRES_SHORT = {
    "DE_HH": "Hamburg", "DE_MU": "Munich", "GB_LON": "London",
    "NL_AMS": "Amsterdam", "FR_PAR": "Paris",
    "IT_MIL": "Milan", "SE_STO": "Stockholm", "PL_WAR": "Warsaw",
}
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 120,
})

os.makedirs("reports", exist_ok=True)


# ── 1. Centre completeness dashboard ─────────────────────────────────────────

def plot_centre_completeness(patients: pd.DataFrame):
    key_cols = ["sex", "date_of_birth", "diagnosis_date", "bmi", "fibrosis_stage", "cirrhosis"]
    completeness = {}
    for centre, grp in patients.groupby("centre_id"):
        completeness[CENTRES_SHORT.get(centre, centre)] = {
            col: round(grp[col].notna().mean() * 100, 1) for col in key_cols
        }
    comp_df = pd.DataFrame(completeness).T.sort_index()
    comp_df.to_csv("reports/centre_completeness.csv")

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(comp_df))
    width = 0.13
    colors = ["#1B3A6B", "#2E75B6", "#4BACC6", "#A9D18E", "#FFC000", "#ED7D31"]
    for i, col in enumerate(key_cols):
        ax.bar(x + i * width, comp_df[col], width, label=col, color=colors[i], alpha=0.88)

    ax.set_xticks(x + width * 2.5)
    ax.set_xticklabels(comp_df.index, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Completeness (%)")
    ax.set_ylim(0, 110)
    ax.axhline(90, color="red", linestyle="--", linewidth=0.8, alpha=0.6, label="90% threshold")
    ax.set_title("Data Completeness by Centre and Field", fontsize=13, fontweight="bold", pad=12)
    ax.legend(fontsize=8, ncol=3, loc="lower right")
    plt.tight_layout()
    plt.savefig("reports/fig1_centre_completeness.png", bbox_inches="tight")
    plt.close()
    print("  ✓ fig1_centre_completeness.png")
    return comp_df


# ── 2. Patient demographics ───────────────────────────────────────────────────

def plot_demographics(patients: pd.DataFrame):
    fig = plt.figure(figsize=(14, 5))
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

    # 2a. Diagnosis distribution
    ax1 = fig.add_subplot(gs[0])
    diag_counts = patients["diagnosis"].value_counts()
    colors = [PALETTE.get(d, "#888") for d in diag_counts.index]
    bars = ax1.barh(diag_counts.index, diag_counts.values, color=colors, alpha=0.9)
    ax1.set_xlabel("Number of Patients")
    ax1.set_title("Patients by Diagnosis", fontweight="bold")
    for bar, val in zip(bars, diag_counts.values):
        ax1.text(val + 1, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=8)

    # 2b. Age at diagnosis by diagnosis (box plot)
    ax2 = fig.add_subplot(gs[1])
    diag_order = diag_counts.index.tolist()
    data_by_diag = [patients.loc[patients["diagnosis"] == d, "age_at_diagnosis"].dropna() for d in diag_order]
    bp = ax2.boxplot(data_by_diag, vert=True, patch_artist=True,
                     medianprops={"color": "white", "linewidth": 2})
    for patch, diag in zip(bp["boxes"], diag_order):
        patch.set_facecolor(PALETTE.get(diag, "#888"))
        patch.set_alpha(0.85)
    ax2.set_xticklabels(diag_order, rotation=30, ha="right", fontsize=8)
    ax2.set_ylabel("Age at Diagnosis (years)")
    ax2.set_title("Age at Diagnosis by Disease", fontweight="bold")

    # 2c. Sex distribution by diagnosis
    ax3 = fig.add_subplot(gs[2])
    sex_diag = patients.groupby(["diagnosis", "sex"]).size().unstack(fill_value=0)
    sex_diag = sex_diag.reindex(diag_order)
    bottom = np.zeros(len(sex_diag))
    sex_colors = {"M": "#2E75B6", "F": "#ED7D31"}
    for sex_val, color in sex_colors.items():
        if sex_val in sex_diag.columns:
            ax3.bar(sex_diag.index, sex_diag[sex_val], bottom=bottom,
                    label=sex_val, color=color, alpha=0.85)
            bottom += sex_diag[sex_val].values
    ax3.set_xticklabels(sex_diag.index, rotation=30, ha="right", fontsize=8)
    ax3.set_ylabel("Number of Patients")
    ax3.set_title("Sex Distribution by Disease", fontweight="bold")
    ax3.legend(title="Sex", fontsize=8)

    fig.suptitle("Patient Demographics — R-LIVER Registry (Synthetic)", fontsize=14, fontweight="bold", y=1.02)
    plt.savefig("reports/fig2_demographics.png", bbox_inches="tight")
    plt.close()
    print("  ✓ fig2_demographics.png")


# ── 3. Lab value distributions ────────────────────────────────────────────────

def plot_lab_distributions(labs: pd.DataFrame):
    lab_meta = {
        "ALT_UL":         ("ALT (U/L)",        0,  500,  "#2E75B6"),
        "AST_UL":         ("AST (U/L)",        0,  500,  "#ED7D31"),
        "bilirubin_mgdL": ("Bilirubin (mg/dL)",0,  20,   "#A9D18E"),
        "GGT_UL":         ("GGT (U/L)",        0, 1000,  "#FFC000"),
        "albumin_gdL":    ("Albumin (g/dL)",   1,   6,   "#9E48A0"),
    }
    fig, axes = plt.subplots(1, 5, figsize=(16, 4))
    for ax, (col, (label, lo, hi, color)) in zip(axes, lab_meta.items()):
        data = labs[col].dropna()
        data_clipped = data.clip(lo, hi)
        ax.hist(data_clipped, bins=40, color=color, alpha=0.8, edgecolor="white", linewidth=0.3)
        ax.set_xlabel(label, fontsize=8)
        ax.set_ylabel("Count" if ax == axes[0] else "")
        ax.set_title(label.split(" ")[0], fontweight="bold", fontsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(4))

    fig.suptitle("Lab Value Distributions — All Centres", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("reports/fig3_lab_distributions.png", bbox_inches="tight")
    plt.close()
    print("  ✓ fig3_lab_distributions.png")


# ── 4. Longitudinal ALT trend by diagnosis ────────────────────────────────────

def plot_longitudinal_trend(labs: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 5))

    top_diagnoses = labs["diagnosis"].value_counts().head(5).index.tolist()
    for diag in top_diagnoses:
        subset = labs[labs["diagnosis"] == diag].copy()
        subset = subset.dropna(subset=["visit_num", "ALT_UL"])
        grouped = subset.groupby("visit_num")["ALT_UL"].agg(["median", "quantile"])

        visit_medians = subset.groupby("visit_num")["ALT_UL"].median()
        visit_q25     = subset.groupby("visit_num")["ALT_UL"].quantile(0.25)
        visit_q75     = subset.groupby("visit_num")["ALT_UL"].quantile(0.75)

        visits = visit_medians.index
        ax.plot(visits, visit_medians.values, marker="o", linewidth=2,
                label=diag, color=PALETTE.get(diag, "#888"))
        ax.fill_between(visits, visit_q25.values, visit_q75.values,
                        alpha=0.15, color=PALETTE.get(diag, "#888"))

    ax.axhline(56, color="red", linestyle="--", linewidth=1, alpha=0.7, label="ULN ALT (56 U/L)")
    ax.set_xlabel("Visit Number")
    ax.set_ylabel("ALT (U/L) — Median ± IQR")
    ax.set_title("Longitudinal ALT Trend by Diagnosis", fontweight="bold", fontsize=12)
    ax.legend(fontsize=9)
    ax.set_xticks(range(1, 7))
    plt.tight_layout()
    plt.savefig("reports/fig4_longitudinal_ALT.png", bbox_inches="tight")
    plt.close()
    print("  ✓ fig4_longitudinal_ALT.png")


# ── 5. FIB-4 score (simplified fibrosis indicator) ───────────────────────────
# FIB-4 = (Age × AST) / (Platelets × √ALT)
# We approximate without platelets: FIB-4_proxy = (age_at_visit × AST) / √ALT

def compute_fib4_proxy(labs: pd.DataFrame) -> pd.DataFrame:
    df = labs.dropna(subset=["age_at_visit", "AST_UL", "ALT_UL"]).copy()
    df = df[(df["ALT_UL"] > 0) & (df["AST_UL"] > 0)]
    df["FIB4_proxy"] = (df["age_at_visit"] * df["AST_UL"]) / np.sqrt(df["ALT_UL"])
    return df


def plot_fib4(labs: pd.DataFrame):
    df = compute_fib4_proxy(labs)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Distribution
    axes[0].hist(df["FIB4_proxy"].clip(0, 50), bins=50, color="#2E75B6", alpha=0.8, edgecolor="white")
    axes[0].axvline(1.45, color="green",  linestyle="--", linewidth=1.2, label="Low risk (<1.45)")
    axes[0].axvline(3.25, color="orange", linestyle="--", linewidth=1.2, label="High risk (>3.25)")
    axes[0].set_xlabel("FIB-4 Proxy Score")
    axes[0].set_ylabel("Count")
    axes[0].set_title("FIB-4 Proxy Distribution", fontweight="bold")
    axes[0].legend(fontsize=8)

    # By diagnosis
    top_diag = df["diagnosis"].value_counts().head(6).index
    data_list = [df.loc[df["diagnosis"] == d, "FIB4_proxy"].clip(0, 30) for d in top_diag]
    bp = axes[1].boxplot(data_list, patch_artist=True,
                         medianprops={"color": "white", "linewidth": 2})
    for patch, diag in zip(bp["boxes"], top_diag):
        patch.set_facecolor(PALETTE.get(diag, "#888"))
        patch.set_alpha(0.85)
    axes[1].set_xticklabels(top_diag, rotation=25, ha="right", fontsize=9)
    axes[1].set_ylabel("FIB-4 Proxy Score")
    axes[1].set_title("FIB-4 Proxy by Diagnosis", fontweight="bold")
    axes[1].axhline(3.25, color="orange", linestyle="--", linewidth=1, alpha=0.7)

    fig.suptitle("FIB-4 Proxy — Fibrosis Risk Indicator", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("reports/fig5_fib4_score.png", bbox_inches="tight")
    plt.close()
    print("  ✓ fig5_fib4_score.png")

    # Save summary table
    summary = df.groupby("diagnosis")["FIB4_proxy"].describe().round(2)
    summary.to_csv("reports/fib4_by_diagnosis.csv")
    return df


# ── 6. Summary statistics table ───────────────────────────────────────────────

def generate_summary_table(patients: pd.DataFrame, labs: pd.DataFrame):
    rows = []
    for diag, grp in patients.groupby("diagnosis"):
        lab_grp = labs[labs["diagnosis"] == diag]
        rows.append({
            "Diagnosis":          diag,
            "N patients":         len(grp),
            "% Female":           round(grp["sex"].eq("F").mean() * 100, 1),
            "Median age dx":      round(grp["age_at_diagnosis"].median(), 1),
            "% Cirrhosis":        round(grp["cirrhosis"].eq(1).mean() * 100, 1),
            "Median ALT (U/L)":   round(lab_grp["ALT_UL"].median(), 1),
            "Median Bili (mg/dL)":round(lab_grp["bilirubin_mgdL"].median(), 2),
            "Median Albumin":     round(lab_grp["albumin_gdL"].median(), 2),
        })
    summary = pd.DataFrame(rows).set_index("Diagnosis")
    summary.to_csv("reports/table1_summary_statistics.csv")
    print("  ✓ table1_summary_statistics.csv")
    return summary


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    patients = pd.read_csv("data/patients_clean.csv", parse_dates=["date_of_birth", "diagnosis_date"])
    labs     = pd.read_csv("data/labs_clean.csv",     parse_dates=["visit_date", "date_of_birth"])

    print("\n── Generating analysis outputs ───────────────────────────")
    plot_centre_completeness(patients)
    plot_demographics(patients)
    plot_lab_distributions(labs)
    plot_longitudinal_trend(labs)
    plot_fib4(labs)
    generate_summary_table(patients, labs)

    print("\nAll figures saved to reports/")
