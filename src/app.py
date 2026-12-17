import pickle
import sqlite3
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Put the project root on the path so this also works when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import CLINICAL_ALERT_THRESHOLD  # noqa: E402
from src.etl_pipeline import run_pipeline  # noqa: E402
from src.explainability import CalibratedShapExplainer  # noqa: E402
from src.monitoring import (  # noqa: E402
    DRIFT_FEATURES, MIN_LIVE_SAMPLES, MODERATE_PSI, RELIABLE_SAMPLES, SIGNIFICANT_PSI,
    compute_drift, load_recent_inferences,
)
from src.train_model import train_pipeline  # noqa: E402

st.set_page_config(page_title="Clinical Readmission & Claims Platform", layout="wide")

DB_PATH = "data/clinical_warehouse.db"

MODEL_PATH = "models/readmission_xgb.pkl"

def warehouse_ready() -> bool:
    if not Path(DB_PATH).exists():
        return False
    conn = sqlite3.connect(DB_PATH)
    try:
        return conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'gold_readmission_features'"
        ).fetchone() is not None
    finally:
        conn.close()

# Cached so that simultaneous first visitors trigger only one build
@st.cache_resource(show_spinner="First launch: building the warehouse and training the model...")
def ensure_artifacts():
    if not warehouse_ready():
        run_pipeline(db_path=Path(DB_PATH))
    if not Path(MODEL_PATH).exists():
        train_pipeline(db_path=Path(DB_PATH), model_path=Path(MODEL_PATH))

ensure_artifacts()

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

tab1, tab2, tab3, tab4 = st.tabs([
    "🩺 Clinical Risk & SHAP Explainability",
    "🛡️ ETL Data Quality & Claims Audit",
    "📈 Threshold & Recall Trade-Off",
    "📉 Model & Data Drift Monitoring",
])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Validated Encounters (Gold)", f"{len(df):,}")
    c2.metric("30-Day Readmission Rate", f"{df['readmitted_30d'].mean() * 100:.1f}%")
    c3.metric("Model Test ROC-AUC", f"{artifact['roc_auc']:.3f}")
    c4.metric("Quarantined Bad Claims", f"{len(quarantine_df):,}")

    st.subheader("Pre-Discharge Patient Risk Simulator")
    threshold = st.slider("Clinical Alert Threshold (Lower = Higher Recall)", 0.20, 0.70, CLINICAL_ALERT_THRESHOLD, 0.01)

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
        icd_avg = artifact["icd10_avg_claim_map"][icd]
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
        prob = float(model.predict_proba(X_proc)[0, 1])

        if prob >= threshold:
            st.error(f"🚨 High Readmission Risk: **{prob * 100:.1f}%** (Threshold: {threshold:.0%}) — Trigger 48-hour nurse tele-follow-up.")
        else:
            st.success(f"✅ Low-to-Moderate Risk: **{prob * 100:.1f}%** (Threshold: {threshold:.0%}) — Standard discharge pathway.")

        explainer = CalibratedShapExplainer(model)
        shap_vals = explainer.shap_values(X_proc)[0]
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

with tab4:
    st.subheader("Data Drift vs. Training Baseline (PSI)")
    st.markdown(
        f"**Population Stability Index** compares incoming patients with the training data. "
        f"Up to {MODERATE_PSI:.2f} is stable, above {MODERATE_PSI:.2f} is moderate drift, "
        f"above {SIGNIFICANT_PSI:.2f} is significant drift."
    )

    live_df = load_recent_inferences(DB_PATH)
    has_live = len(live_df) >= MIN_LIVE_SAMPLES
    if not has_live:
        st.info(f"{len(live_df)} live API calls logged; {MIN_LIVE_SAMPLES} are needed. Showing a simulated batch instead.")

    source = st.radio(
        "Data source",
        ["Live API calls", "Simulated batch"] if has_live else ["Simulated batch"],
        horizontal=True,
    )
    simulated = source == "Simulated batch"
    if simulated:
        shift = st.slider(
            "Simulated shift (standard deviations added to age, HbA1c and claim amount)", 0.0, 2.0, 0.0, 0.25
        )
        current = df[DRIFT_FEATURES].sample(1000, random_state=42).astype(float)
        for col in ["age", "hba1c_level", "claim_amount_inr"]:
            current[col] += shift * artifact["baseline_stats"][col]["std"]
    else:
        current = live_df

    drift = compute_drift(current, artifact["baseline_stats"])
    icons = {"Stable": "✅", "Moderate Drift": "⚠️", "Significant Drift": "🚨"}

    d1, d2, d3 = st.columns(3)
    d1.metric("Overall Status", f"{icons[drift['overall_status']]} {drift['overall_status']}")
    d2.metric("Highest Feature PSI", f"{drift['max_psi']:.3f}")
    d3.metric("Encounters Compared", f"{drift['sample_size']:,}")
    if drift["low_sample_warning"]:
        st.warning(f"Fewer than {RELIABLE_SAMPLES} encounters: PSI runs high on small samples, so a drift flag here may be noise.")

    drift_df = pd.DataFrame(drift["features"]).T.rename_axis("Feature").reset_index()
    drift_df = drift_df.astype({"psi": float, "baseline_mean": float, "current_mean": float})
    drift_df["Status"] = drift_df["status"].map(lambda s: f"{icons[s]} {s}")

    fig_psi = px.bar(
        drift_df,
        x="psi",
        y="Feature",
        orientation="h",
        color="status",
        color_discrete_map={"Stable": "#0aac23", "Moderate Drift": "#fbb315", "Significant Drift": "#dc3c3d"},
        text=drift_df["psi"].map("{:.3f}".format),
        labels={"psi": "PSI", "status": "Status"},
        title="PSI by Feature" + (" (simulated batch)" if simulated else " (live API calls)"),
    )
    fig_psi.add_vline(x=MODERATE_PSI, line_dash="dot", line_color="#898781")
    fig_psi.add_vline(x=SIGNIFICANT_PSI, line_dash="dash", line_color="#898781")
    fig_psi.update_traces(textposition="outside", cliponaxis=False, width=0.5)
    fig_psi.update_layout(
        xaxis_range=[0, max(0.3, drift["max_psi"] * 1.15)],
        yaxis={"categoryorder": "array", "categoryarray": DRIFT_FEATURES[::-1], "title": None},
        height=360,
        margin_l=170,
    )
    st.plotly_chart(fig_psi, use_container_width=True)

    st.dataframe(
        drift_df[["Feature", "psi", "Status", "baseline_mean", "current_mean"]].rename(
            columns={"psi": "PSI", "baseline_mean": "Baseline Mean", "current_mean": "Current Mean"}
        ),
        use_container_width=True,
        hide_index=True,
    )
