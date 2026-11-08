import pickle
import sqlite3
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st

st.set_page_config(page_title="Clinical Readmission & Claims Platform", layout="wide")

DB_PATH = "data/clinical_warehouse.db"

MODEL_PATH = "models/readmission_xgb.pkl"

@st.cache_data
def load_warehouse():
    conn = sqlite3.connect(DB_PATH)
    gold = pd.read_sql("SELECT * FROM gold_readmission_features", conn)
    quarantine = pd.read_sql("SELECT * FROM quarantine_audit_log", conn)
    conn.close()
    return gold, quarantine

@st.cache_resource
def load_artifact():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

df, quarantine_df = load_warehouse()
artifact = load_artifact()

st.title("🏥 Clinical Claims ETL & 30-Day Readmission Intelligence")

st.caption("Medallion Data Warehouse • Automated Duplicate Claims Quarantine • XGBoost + SHAP Risk Scoring")

tab1, tab2, tab3 = st.tabs([
    "🩺 Clinical Risk & SHAP Explainability",
    "🛡️ ETL Data Quality & Claims Audit",
    "📈 Threshold & Recall Trade-Off",
])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Validated Encounters (Gold)", f"{len(df):,}")
    c2.metric("30-Day Readmission Rate", f"{df['readmitted_30d'].mean() * 100:.1f}%")
    c3.metric("Model Test ROC-AUC", f"{artifact['roc_auc']:.3f}")
    c4.metric("Quarantined Bad Claims", f"{len(quarantine_df):,}")

    st.subheader("Pre-Discharge Patient Risk Simulator")
    threshold = st.slider("Clinical Alert Threshold (Lower = Higher Recall)", 0.20, 0.70, 0.35, 0.05)

    with st.form("patient_form"):
        col1, col2, col3 = st.columns(3)
        age = col1.number_input("Age", 18, 100, 71)
        gender = col2.selectbox("Gender", ["Male", "Female"])
        dept = col3.selectbox("Department", sorted(df["department"].unique()))

        icd = col1.selectbox("Primary ICD-10 Code", sorted(df["primary_icd10"].unique()))
        los = col2.number_input("Length of Stay (Days)", 1, 30, 7)
        prior_visits = col3.number_input("Prior Inpatient Visits (Past Year)", 0, 15, 3)

        hba1c = col1.number_input("HbA1c Level (%)", 4.0, 16.0, 8.9)
        claim_amt = col2.number_input("Claim Amount (INR)", 5000.0, 500000.0, 92000.0, step=1000.0)
        disp = col3.selectbox("Discharge Disposition", sorted(df["discharge_disposition"].unique()))

        labs = col1.number_input("Lab Procedures", 1, 100, 45)
        meds = col2.number_input("Active Medications", 1, 40, 15)

        submitted = st.form_submit_button("Calculate 30-Day Readmission Risk")

    if submitted:
        icd_avg = df.loc[df["primary_icd10"] == icd, "claim_amount_inr"].mean()
        sample = pd.DataFrame([{
            "age": age,
            "gender": gender,
            "department": dept,
            "primary_icd10": icd,
            "length_of_stay": los,
            "num_lab_procedures": labs,
            "num_medications": meds,
            "prior_inpatient_visits": prior_visits,
            "hba1c_level": hba1c,
            "claim_amount_inr": claim_amt,
            "discharge_disposition": disp,
            "total_patient_encounters": prior_visits + 1,
            "high_cost_claim_anomaly": int(claim_amt > 1.8 * icd_avg),
            "high_glycemic_risk": int(hba1c >= 8.0),
            "frequent_flyer_flag": int(prior_visits >= 2),
        }])

        preprocessor = artifact["preprocessor"]
        model = artifact["model"]
        X_proc = preprocessor.transform(sample[artifact["features"]])
        prob = float(model.predict_proba(X_proc))

        if prob >= threshold:
            st.error(f"🚨 High Readmission Risk: **{prob * 100:.1f}%** (Threshold: {threshold:.0%}) — Trigger 48-hour nurse tele-follow-up.")
        else:
            st.success(f"✅ Low-to-Moderate Risk: **{prob * 100:.1f}%** (Threshold: {threshold:.0%}) — Standard discharge pathway.")

        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_proc)
        feat_names = [f.replace("num__", "").replace("cat__", "") for f in preprocessor.get_feature_names_out()]

        shap_df = pd.DataFrame({
            "Clinical Feature": feat_names,
            "SHAP Impact (Log-Odds)": shap_vals,
        }).reindex(np.argsort(np.abs(shap_vals))[::-1]).head(8)

        fig_shap = px.bar(
            shap_df,
            x="SHAP Impact (Log-Odds)",
            y="Clinical Feature",
            orientation="h",
            color="SHAP Impact (Log-Odds)",
            color_continuous_scale=["#2b8cbe", "#f7f7f7", "#e34a33"],
            title="Patient-Level SHAP Feature Attribution (Why This Score Was Assigned)",
        )
        fig_shap.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_shap, use_container_width=True)

with tab2:
    st.subheader("Automated Duplicate Claims & Schema Quarantine Audit Log")
    st.markdown("Malformed records and duplicate insurance claims are automatically isolated from the Gold warehouse.")
    reason_counts = quarantine_df["quarantine_reason"].value_counts().reset_index()
    reason_counts.columns = ["Quarantine Reason", "Blocked Records"]
    st.plotly_chart(px.bar(reason_counts, x="Quarantine Reason", y="Blocked Records", color="Quarantine Reason"), use_container_width=True)
    st.dataframe(
        quarantine_df[["encounter_id", "claim_id", "patient_id", "primary_icd10", "claim_amount_inr", "quarantine_reason"]],
        use_container_width=True,
    )

with tab3:
    st.subheader("Clinical Precision-Recall Trade-Off Curve")
    st.markdown("In hospital care, lowering the classification threshold increases **Recall** (catching more at-risk patients before readmission).")
    pr = artifact["pr_curve"]
    fig_pr = go.Figure()
    fig_pr.add_trace(go.Scatter(x=pr["recall"], y=pr["precision"], mode="lines", name="XGBoost PR Curve"))
    fig_pr.update_layout(xaxis_title="Recall (Sensitivity)", yaxis_title="Precision (PPV)", height=420)
    st.plotly_chart(fig_pr, use_container_width=True)
