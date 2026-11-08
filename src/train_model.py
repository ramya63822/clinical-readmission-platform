import logging
import pickle
import sqlite3
from pathlib import Path
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

DB_PATH = Path("data/clinical_warehouse.db")

MODEL_PATH = Path("models/readmission_xgb.pkl")

FEATURE_COLS = [
    "age",
    "gender",
    "department",
    "primary_icd10",
    "length_of_stay",
    "num_lab_procedures",
    "num_medications",
    "prior_inpatient_visits",
    "hba1c_level",
    "claim_amount_inr",
    "discharge_disposition",
    "total_patient_encounters",
    "high_cost_claim_anomaly",
    "high_glycemic_risk",
    "frequent_flyer_flag",
]

CAT_COLS = ["gender", "department", "primary_icd10", "discharge_disposition"]
NUM_COLS = [c for c in FEATURE_COLS if c not in CAT_COLS]

def train_pipeline() -> None:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM gold_readmission_features", conn)
    conn.close()

    X = df[FEATURE_COLS]
    y = df["readmitted_30d"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    logging.info("Applying SMOTE to balance minority 30-day readmission class...")
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train_proc, y_train)

    logging.info("Training XGBoost readmission risk classifier...")
    model = XGBClassifier(
        n_estimators=180,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        eval_metric="logloss",
    )
    model.fit(X_train_bal, y_train_bal)

    probs = model.predict_proba(X_test_proc)[:, 1]
    roc_auc = roc_auc_score(y_test, probs)
    logging.info(f"Test ROC-AUC Score: {roc_auc:.4f}")

    # Clinical threshold (0.35 prioritizes catching high-risk patients over false alarms)
    clinical_preds = (probs >= 0.35).astype(int)
    print("\n--- Clinical High-Recall Threshold (0.35) Report ---")
    print(classification_report(y_test, clinical_preds))

    precision, recall, thresholds = precision_recall_curve(y_test, probs)

    artifact = {
        "preprocessor": preprocessor,
        "model": model,
        "features": FEATURE_COLS,
        "roc_auc": round(float(roc_auc), 4),
        "pr_curve": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "thresholds": thresholds.tolist(),
        },
    }

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(artifact, f)
    logging.info(f"Saved model artifact to {MODEL_PATH}")

if __name__ == "__main__":
    train_pipeline()
