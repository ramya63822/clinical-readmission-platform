import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path("models/readmission_xgb.pkl")

with open(MODEL_PATH, "rb") as f:
    ARTIFACT = pickle.load(f)

PREPROCESSOR = ARTIFACT["preprocessor"]
MODEL = ARTIFACT["model"]
FEATURES = ARTIFACT["features"]
EXPLAINER = shap.TreeExplainer(MODEL)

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
    icd10_avg_claim: float = Field(gt=0, default=75000.0)

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_roc_auc": ARTIFACT["roc_auc"]}

@app.post("/predict")
def predict_readmission(req: DischargeRiskRequest):
    row = req.model_dump()
    row["total_patient_encounters"] = row["prior_inpatient_visits"] + 1
    row["high_cost_claim_anomaly"] = int(row["claim_amount_inr"] > 1.8 * row["icd10_avg_claim"])
    row["high_glycemic_risk"] = int(row["hba1c_level"] >= 8.0)
    row["frequent_flyer_flag"] = int(row["prior_inpatient_visits"] >= 2)

    df_in = pd.DataFrame([row])[FEATURES]
    X_proc = PREPROCESSOR.transform(df_in)
    prob = float(MODEL.predict_proba(X_proc))

    shap_vals = EXPLAINER.shap_values(X_proc)
    feat_names = [f.replace("num__", "").replace("cat__", "") for f in PREPROCESSOR.get_feature_names_out()]

    top_indices = np.argsort(np.abs(shap_vals))[::-1][:5]
    top_drivers = [
        {"feature": feat_names[idx], "shap_impact": round(float(shap_vals[idx]), 4)}
        for idx in top_indices
    ]

    risk_tier = "HIGH" if prob >= 0.35 else "LOW_MODERATE"
    action = (
        "Schedule 48-hour nurse tele-follow-up and medication reconciliation."
        if risk_tier == "HIGH"
        else "Proceed with standard discharge instructions."
    )

    return {
        "readmission_probability": round(prob, 4),
        "risk_tier": risk_tier,
        "recommended_action": action,
        "top_shap_drivers": top_drivers,
    }
