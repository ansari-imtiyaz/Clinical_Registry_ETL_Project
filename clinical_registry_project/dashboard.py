from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"


@st.cache_data
def load_data():
    patients = pd.read_csv(DATA_DIR / "patients_clean.csv")
    labs = pd.read_csv(DATA_DIR / "labs_clean.csv")
    return patients, labs


@st.cache_data
def load_optional_csv(filename):
    path = REPORTS_DIR / filename
    return pd.read_csv(path) if path.exists() else None


st.set_page_config(
    page_title="R-LIVER Clinical Registry",
    page_icon=None,
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #FFF9F5 0%, #F7F1FB 50%, #EEF7F6 100%);
    }
    [data-testid="stSidebar"] {
        background: #F1F7F5;
        border-right: 1px solid #DDEBE7;
    }
    [data-testid="stHeader"] {
        background: rgba(255, 249, 245, 0.92);
    }
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E5E9F0;
        border-radius: 14px;
        padding: 16px;
        box-shadow: 0 4px 14px rgba(123, 159, 206, 0.08);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background: #FFFFFF;
        border: 1px solid #E5E9F0;
        border-radius: 10px 10px 0 0;
        padding: 8px 16px;
    }
    .stTabs [aria-selected="true"] {
        background: #EAF3FA;
        border-bottom: 3px solid #9BB8D3;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("R-LIVER Clinical Registry Dashboard")
st.caption("Multi-centre rare liver disease data: harmonised, analysed and quality checked")

try:
    patients, labs = load_data()
except FileNotFoundError:
    st.error("Pipeline data not found. Run python run_pipeline.py before starting the dashboard.")
    st.stop()

with st.sidebar:
    st.header("Filters")
    centres = sorted(patients["centre_id"].dropna().unique())
    diagnoses = sorted(patients["diagnosis"].dropna().unique())

    selected_centres = st.multiselect("Centre", centres, default=centres)
    selected_diagnoses = st.multiselect("Diagnosis", diagnoses, default=diagnoses)

filtered_patients = patients[
    patients["centre_id"].isin(selected_centres)
    & patients["diagnosis"].isin(selected_diagnoses)
]
patient_ids = set(filtered_patients["patient_id"])
filtered_labs = labs[
    labs["patient_id"].isin(patient_ids)
    & labs["centre_id"].isin(selected_centres)
    & labs["diagnosis"].isin(selected_diagnoses)
]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Patients", f"{len(filtered_patients):,}")
col2.metric("Centres", f"{filtered_patients['centre_id'].nunique():,}")
col3.metric("Diagnoses", f"{filtered_patients['diagnosis'].nunique():,}")
col4.metric("Lab visits", f"{len(filtered_labs):,}")

if filtered_patients.empty:
    st.info("No records match these filters. Select at least one centre and diagnosis to view the dashboard.")
    st.stop()

overview_tab, lab_tab, quality_tab, data_tab = st.tabs(
    ["Overview", "Laboratory Analysis", "Data Quality", "Data Tables"]
)

with overview_tab:
    left, right = st.columns(2)

    with left:
        st.subheader("Patients by diagnosis")
        counts = filtered_patients["diagnosis"].value_counts().sort_values()
        fig, ax = plt.subplots(figsize=(8, 5))
        counts.plot(kind="barh", ax=ax, color="#2E75B6")
        ax.set_xlabel("Patient count")
        ax.set_ylabel("")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Sex distribution")
        sex_counts = filtered_patients["sex"].value_counts()
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.pie(
            sex_counts.values,
            labels=sex_counts.index,
            autopct="%1.1f%%",
            colors=["#5B9BD5", "#A5A5A5", "#70AD47"],
            startangle=90,
        )
        ax.axis("equal")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    left, right = st.columns(2)
    with left:
        st.subheader("Age at diagnosis")
        fig, ax = plt.subplots(figsize=(8, 5))
        diagnoses_present = sorted(filtered_patients["diagnosis"].dropna().unique())
        values = [
            filtered_patients.loc[
                filtered_patients["diagnosis"] == diagnosis,
                "age_at_diagnosis",
            ].dropna()
            for diagnosis in diagnoses_present
        ]
        ax.boxplot(values, tick_labels=diagnoses_present, showfliers=False)
        ax.set_ylabel("Age at diagnosis")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Cirrhosis status")
        cirrhosis = filtered_patients["cirrhosis"].dropna()
        cirrhosis_counts = cirrhosis.map({0: "No", 1: "Yes"}).value_counts()
        fig, ax = plt.subplots(figsize=(8, 5))
        cirrhosis_counts.plot(kind="bar", ax=ax, color=["#70AD47", "#C55A11"])
        ax.set_xlabel("")
        ax.set_ylabel("Patient count")
        ax.tick_params(axis="x", rotation=0)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

with lab_tab:
    lab_columns = {
        "ALT (U/L)": "ALT_UL",
        "AST (U/L)": "AST_UL",
        "Bilirubin (mg/dL)": "bilirubin_mgdL",
        "GGT (U/L)": "GGT_UL",
        "Albumin (g/dL)": "albumin_gdL",
    }
    selected_lab = st.selectbox("Laboratory marker", list(lab_columns))
    lab_column = lab_columns[selected_lab]

    left, right = st.columns(2)
    with left:
        st.subheader(f"{selected_lab} distribution")
        values = filtered_labs[lab_column].dropna()
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(values, bins=30, color="#2E75B6", edgecolor="white")
        ax.set_xlabel(selected_lab)
        ax.set_ylabel("Visit count")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader(f"Median {selected_lab} by diagnosis")
        median_labs = (
            filtered_labs.groupby("diagnosis")[lab_column]
            .median()
            .sort_values()
        )
        fig, ax = plt.subplots(figsize=(8, 5))
        median_labs.plot(kind="barh", ax=ax, color="#5B9BD5")
        ax.set_xlabel("Median value")
        ax.set_ylabel("")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader(f"Longitudinal median {selected_lab}")
    trend = (
        filtered_labs.dropna(subset=[lab_column])
        .groupby(["diagnosis", "visit_num"], as_index=False)[lab_column]
        .median()
    )
    fig, ax = plt.subplots(figsize=(12, 5))
    for diagnosis, group in trend.groupby("diagnosis"):
        ax.plot(
            group["visit_num"],
            group[lab_column],
            marker="o",
            linewidth=1.5,
            label=diagnosis,
        )
    ax.set_xlabel("Visit number")
    ax.set_ylabel(selected_lab)
    ax.legend(title="Diagnosis", ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with quality_tab:
    left, right = st.columns(2)

    with left:
        st.subheader("Patient quality report")
        patient_qc = load_optional_csv("patient_quality_report.csv")
        if patient_qc is not None:
            st.dataframe(patient_qc, width="stretch", hide_index=True)
        else:
            st.info("Patient quality report is not available.")

    with right:
        st.subheader("Lab quality report")
        lab_qc = load_optional_csv("lab_quality_report.csv")
        if lab_qc is not None:
            st.dataframe(lab_qc, width="stretch", hide_index=True)
        else:
            st.info("Lab quality report is not available.")

    st.subheader("Centre completeness")
    completeness = load_optional_csv("centre_completeness.csv")
    if completeness is not None:
        completeness_plot = completeness.copy()
        first_column = completeness_plot.columns[0]
        completeness_plot = completeness_plot.set_index(first_column).apply(
            pd.to_numeric,
            errors="coerce",
        )
        fig, ax = plt.subplots(figsize=(12, 6))
        completeness_plot.plot(
            kind="bar",
            ax=ax,
            color=["#AFCBE3", "#C9B6E4", "#A9D6C5", "#F2C6B4", "#E8DDAF", "#B8D5D0"],
        )
        ax.set_ylabel("Completeness (%)")
        ax.set_xlabel("Centre")
        ax.set_ylim(0, 100)
        ax.tick_params(axis="x", rotation=30)
        ax.legend(title="Field", bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(completeness, width="stretch", hide_index=True)
    else:
        st.info("Centre completeness report is not available.")

with data_tab:
    st.subheader("Clean patient data")
    st.dataframe(filtered_patients, width="stretch", hide_index=True)

    st.subheader("Clean laboratory data")
    st.dataframe(filtered_labs, width="stretch", hide_index=True)
