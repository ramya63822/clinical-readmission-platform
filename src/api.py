import logging
import pickle
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from src.config import CLINICAL_ALERT_THRESHOLD
from src.explainability import CalibratedShapExplainer
from src.monitoring import MIN_LIVE_SAMPLES, compute_drift, load_recent_inferences, log_prediction

DB_PATH = Path("data/clinical_warehouse.db")

MODEL_PATH = Path("models/readmission_xgb.pkl")

with open(MODEL_PATH, "rb") as f:
    ARTIFACT = pickle.load(f)

PREPROCESSOR = ARTIFACT["preprocessor"]
MODEL = ARTIFACT["model"]
FEATURES = ARTIFACT["features"]
ICD10_AVG_CLAIM = ARTIFACT["icd10_avg_claim_map"]
BASELINE_STATS = ARTIFACT["baseline_stats"]
EXPLAINER = CalibratedShapExplainer(MODEL)

app = FastAPI(
    title="Clinical 30-Day Readmission Risk API",
    version="1.0.0",
    description="Real-time patient discharge risk scoring with SHAP clinical feature attributions.",
)


class DischargeRiskRequest(BaseModel):
    age: int = Field(ge=0, le=120, example=71)
    gender: str = Field(example="Male")
    department: str = Field(example="Cardiology")
    primary_icd10: str = Field(example="I50.9")
    length_of_stay: int = Field(ge=1, example=7)
    num_lab_procedures: int = Field(ge=0, example=45)
    num_medications: int = Field(ge=0, example=15)
    prior_inpatient_visits: int = Field(ge=0, example=3)
    hba1c_level: float = Field(ge=3.0, le=18.0, example=8.9)
    claim_amount_inr: float = Field(gt=0, example=92000.0)
    discharge_disposition: str = Field(example="Home")
    icd10_avg_claim: float | None = Field(
        default=None,
        gt=0,
        description="Optional override; defaults to the Gold-warehouse average for primary_icd10.",
    )

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_roc_auc": ARTIFACT["roc_auc"]}

@app.get("/drift")
def data_drift():
    """PSI of the most recent logged requests against the training baseline."""
    recent = load_recent_inferences(DB_PATH)
    if len(recent) < MIN_LIVE_SAMPLES:
        return {
            "overall_status": "Insufficient Data",
            "sample_size": len(recent),
            "min_samples_required": MIN_LIVE_SAMPLES,
        }
    return compute_drift(recent, BASELINE_STATS)

@app.post("/predict")
def predict_readmission(req: DischargeRiskRequest):
    row = req.model_dump()
    icd_avg = row["icd10_avg_claim"] or ICD10_AVG_CLAIM.get(row["primary_icd10"])
    row["total_patient_encounters"] = row["prior_inpatient_visits"] + 1
    # Unknown ICD-10 code with no override: no baseline, so no anomaly flag
    row["high_cost_claim_anomaly"] = int(icd_avg is not None and row["claim_amount_inr"] > 1.8 * icd_avg)
    row["high_glycemic_risk"] = int(row["hba1c_level"] >= 8.0)
    row["frequent_flyer_flag"] = int(row["prior_inpatient_visits"] >= 2)

    df_in = pd.DataFrame([row])[FEATURES]
    X_proc = PREPROCESSOR.transform(df_in)
    prob = float(MODEL.predict_proba(X_proc)[0, 1])

    shap_vals = EXPLAINER.shap_values(X_proc)[0]
    feat_names = [f.replace("num__", "").replace("cat__", "") for f in PREPROCESSOR.get_feature_names_out()]

    top_indices = np.argsort(np.abs(shap_vals))[::-1][:5]
    top_drivers = [
        {"feature": feat_names[idx], "shap_impact": round(float(shap_vals[idx]), 4)}
        for idx in top_indices
    ]

    risk_tier = "HIGH" if prob >= CLINICAL_ALERT_THRESHOLD else "LOW_MODERATE"
    action = (
        "Schedule 48-hour nurse tele-follow-up and medication reconciliation."
        if risk_tier == "HIGH"
        else "Proceed with standard discharge instructions."
    )

    # A logging failure must not block a clinical prediction
    try:
        log_prediction(DB_PATH, req.model_dump(), prob, risk_tier)
    except sqlite3.Error:
        logging.exception("Could not write to prediction_inference_log")

    return {
        "readmission_probability": round(prob, 4),
        "risk_tier": risk_tier,
        "recommended_action": action,
        "top_shap_drivers": top_drivers,
    }
