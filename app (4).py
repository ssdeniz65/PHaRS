

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from fpdf import FPDF
from datetime import datetime
import os

st.set_page_config(
    page_title="PHaRS Clinical Platform",
    page_icon="🫁",
    layout="wide"
)

# =====================================================
# SIMPLE LOGIN
# =====================================================

USERS = {
    "admin": "phars2026",
    "clinician": "1234"
}

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    st.title("🔐 PHaRS Clinical Platform Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username in USERS and USERS[username] == password:
            st.session_state.logged_in = True
            st.success("Login successful")
            st.rerun()
        else:
            st.error("Invalid username or password")

    st.stop()

# =====================================================
# HEADER
# =====================================================

st.title("🫁 PHaRS Clinical Decision-Support Platform")
st.markdown(
'''
**Pediatric Hydatid Respiratory Score**

This platform calculates PHaRS and PHaRS-A scores, supports Excel upload,
generates patient-level risk reports, performs ROC analysis, and stores
multicenter registry data.
'''
)

st.divider()

# =====================================================
# FUNCTIONS
# =====================================================

def classify(score):
    if score <= 2:
        return "Low risk", "12.2%"
    elif score <= 4:
        return "Moderate risk", "48.1%"
    else:
        return "High risk", "71.9%"

def calculate_scores(df):

    df = df.copy()

    df["C"] = df["CRP_High"].fillna(0).astype(int)
    df["P"] = df["Perforation"].fillna(0).astype(int)
    df["W"] = df["WBC_High"].fillna(0).astype(int)
    df["A"] = df["High_Anatomical_Burden"].fillna(0).astype(int)

    df["PHaRS"] = 3*df["C"] + 2*df["P"] + df["W"]
    df["PHaRS_A"] = df["PHaRS"] + 2*df["A"]

    df["PHaRS_Risk_Group"] = df["PHaRS"].apply(lambda x: classify(x)[0])
    df["Observed_Complication_Rate"] = df["PHaRS"].apply(lambda x: classify(x)[1])

    return df

def create_pdf(row, filename="PHaRS_Report.pdf"):

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)

    pdf.cell(0, 10, "PHaRS Patient Risk Report", ln=True)

    pdf.set_font("Arial", "", 12)
    pdf.ln(5)

    for key, value in row.items():
        pdf.cell(0, 8, f"{key}: {value}", ln=True)

    pdf.ln(5)
    pdf.multi_cell(
        0,
        8,
        "Note: PHaRS is an exploratory clinical decision-support score. "
        "It should not replace clinical judgment and requires prospective external validation."
    )

    pdf.output(filename)
    return filename

def standardize_uploaded_excel(df):

    rename_map = {
        "preop_perforation_bin": "Perforation",
        "Kist preop perfore mi?": "Perforation",
        "crp_high_gt_0_8": "CRP_High",
        "wbc_high_gt_11_3": "WBC_High",
        "high_anatomical_risk_auto": "High_Anatomical_Burden",
        "pulmonary_complication_bin": "Pulmonary_Complication",
        "Akciğer Komplikasyonu var mı?": "Pulmonary_Complication"
    }

    df = df.rename(columns={k:v for k,v in rename_map.items() if k in df.columns})

    required = [
        "Perforation",
        "CRP_High",
        "WBC_High",
        "High_Anatomical_Burden"
    ]

    for col in required:
        if col not in df.columns:
            df[col] = 0

    if "Pulmonary_Complication" not in df.columns:
        df["Pulmonary_Complication"] = np.nan

    for col in [
        "Perforation",
        "CRP_High",
        "WBC_High",
        "High_Anatomical_Burden",
        "Pulmonary_Complication"
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    return df

# =====================================================
# TABS
# =====================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Single Patient Calculator",
    "Excel Upload",
    "Dashboard",
    "ROC Analysis",
    "Multicenter Registry"
])

# =====================================================
# TAB 1 — SINGLE PATIENT
# =====================================================

with tab1:

    st.header("Single Patient PHaRS Calculator")

    col1, col2 = st.columns(2)

    with col1:
        crp = st.checkbox("Elevated CRP >0.8 mg/dL")
        perforation = st.checkbox("Preoperative perforation")
        wbc = st.checkbox("Elevated WBC >11.3 ×10³/µL")
        anatomy = st.checkbox("High anatomical–mechanical burden")

    patient = pd.DataFrame([{
        "CRP_High": int(crp),
        "Perforation": int(perforation),
        "WBC_High": int(wbc),
        "High_Anatomical_Burden": int(anatomy)
    }])

    patient = calculate_scores(patient)

    with col2:
        st.metric("PHaRS", int(patient.loc[0, "PHaRS"]))
        st.metric("PHaRS-A", int(patient.loc[0, "PHaRS_A"]))
        st.success(f"Risk Group: {patient.loc[0, 'PHaRS_Risk_Group']}")
        st.info(f"Observed complication rate: {patient.loc[0, 'Observed_Complication_Rate']}")

    if st.button("Generate Patient PDF Report"):
        pdf_file = create_pdf(patient.loc[0].to_dict())
        with open(pdf_file, "rb") as f:
            st.download_button(
                "Download PDF Report",
                f,
                file_name="PHaRS_Patient_Report.pdf"
            )

# =====================================================
# TAB 2 — EXCEL UPLOAD
# =====================================================

with tab2:

    st.header("Excel Upload and Automatic Scoring")

    uploaded_file = st.file_uploader(
        "Upload Excel file",
        type=["xlsx", "xls"]
    )

    if uploaded_file is not None:

        df = pd.read_excel(uploaded_file)
        df = standardize_uploaded_excel(df)
        scored_df = calculate_scores(df)

        st.success("Scoring completed")
        st.dataframe(scored_df, use_container_width=True)

        st.download_button(
            "Download Scored Excel",
            scored_df.to_csv(index=False).encode("utf-8"),
            file_name="PHaRS_scored_dataset.csv"
        )

        st.session_state["scored_df"] = scored_df

# =====================================================
# TAB 3 — DASHBOARD
# =====================================================

with tab3:

    st.header("Live Patient Dashboard")

    if "scored_df" not in st.session_state:
        st.warning("Please upload and score an Excel file first.")
    else:
        df_dash = st.session_state["scored_df"]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Patients", len(df_dash))
        col2.metric("Mean PHaRS", round(df_dash["PHaRS"].mean(), 2))
        col3.metric("High Risk Patients", int((df_dash["PHaRS_Risk_Group"] == "High risk").sum()))

        if "Pulmonary_Complication" in df_dash.columns:
            col4.metric("Observed Complications", int(df_dash["Pulmonary_Complication"].sum()))

        st.subheader("Risk Group Distribution")
        risk_counts = df_dash["PHaRS_Risk_Group"].value_counts()
        st.bar_chart(risk_counts)

        st.subheader("Patient-Level Table")
        st.dataframe(df_dash, use_container_width=True)

# =====================================================
# TAB 4 — ROC ANALYSIS
# =====================================================

with tab4:

    st.header("ROC Analysis")

    if "scored_df" not in st.session_state:
        st.warning("Upload scored dataset first.")
    else:
        df_roc = st.session_state["scored_df"].copy()

        if df_roc["Pulmonary_Complication"].nunique() < 2:
            st.error("ROC analysis requires both complication=0 and complication=1 cases.")
        else:
            y = df_roc["Pulmonary_Complication"]
            score = df_roc["PHaRS"]
            score_a = df_roc["PHaRS_A"]

            fpr, tpr, _ = roc_curve(y, score)
            auc_phars = auc(fpr, tpr)

            fpr_a, tpr_a, _ = roc_curve(y, score_a)
            auc_phars_a = auc(fpr_a, tpr_a)

            fig, ax = plt.subplots(figsize=(6, 6))
            ax.plot(fpr, tpr, label=f"PHaRS AUC={auc_phars:.3f}")
            ax.plot(fpr_a, tpr_a, label=f"PHaRS-A AUC={auc_phars_a:.3f}")
            ax.plot([0, 1], [0, 1], "--")
            ax.set_xlabel("1 - Specificity")
            ax.set_ylabel("Sensitivity")
            ax.set_title("ROC Curve")
            ax.legend()

            st.pyplot(fig)

# =====================================================
# TAB 5 — MULTICENTER REGISTRY
# =====================================================

with tab5:

    st.header("Multicenter Data Registry")

    center = st.text_input("Center name")
    patient_code = st.text_input("Anonymous patient code")

    crp_r = st.checkbox("Registry: CRP high")
    perf_r = st.checkbox("Registry: Perforation")
    wbc_r = st.checkbox("Registry: WBC high")
    anatomy_r = st.checkbox("Registry: High anatomical burden")
    outcome_r = st.checkbox("Registry: Pulmonary complication")

    if st.button("Save Registry Record"):

        record = pd.DataFrame([{
            "timestamp": datetime.now().isoformat(),
            "center": center,
            "patient_code": patient_code,
            "CRP_High": int(crp_r),
            "Perforation": int(perf_r),
            "WBC_High": int(wbc_r),
            "High_Anatomical_Burden": int(anatomy_r),
            "Pulmonary_Complication": int(outcome_r)
        }])

        record = calculate_scores(record)

        registry_file = "multicenter_phars_registry.csv"

        if os.path.exists(registry_file):
            existing = pd.read_csv(registry_file)
            registry = pd.concat([existing, record], ignore_index=True)
        else:
            registry = record

        registry.to_csv(registry_file, index=False)

        st.success("Record saved.")

    if os.path.exists("multicenter_phars_registry.csv"):
        registry = pd.read_csv("multicenter_phars_registry.csv")
        st.subheader("Registry Data")
        st.dataframe(registry, use_container_width=True)

        st.download_button(
            "Download Registry CSV",
            registry.to_csv(index=False).encode("utf-8"),
            file_name="multicenter_phars_registry.csv"
        )

# =====================================================
# FOOTER
# =====================================================

st.divider()
st.caption(
    "PHaRS and PHaRS-A are exploratory clinical decision-support tools and require prospective external validation before routine clinical use."
)

