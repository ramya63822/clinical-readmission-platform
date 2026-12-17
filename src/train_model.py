import logging
import pickle
import sqlite3
import sys
from pathlib import Path
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.metrics import brier_score_loss, classification_report, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

# Put the project root on the path so this also works when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import CLINICAL_ALERT_THRESHOLD  # noqa: E402
from src.monitoring import compute_baseline_stats  # noqa: E402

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

def train_pipeline(db_path: Path = DB_PATH, model_path: Path = MODEL_PATH) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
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

    # SMOTE runs inside each calibration fold, so it only touches that fold's training rows.
    # The isotonic map is then fitted on held-out rows at the true readmission rate; fitting it
    # on SMOTE-balanced rows would calibrate to a 50% base rate instead.
    logging.info("Training SMOTE + XGBoost with isotonic calibration (3-fold)...")
    model = CalibratedClassifierCV(
        Pipeline([
            ("smote", SMOTE(random_state=42)),
            ("xgb", XGBClassifier(
                n_estimators=180,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=42,
                eval_metric="logloss",
            )),
        ]),
        method="isotonic",
        cv=3,
    )
    model.fit(X_train_proc, y_train)

    probs = model.predict_proba(X_test_proc)[:, 1]
    roc_auc = roc_auc_score(y_test, probs)
    logging.info(f"Test ROC-AUC Score: {roc_auc:.4f}")
    logging.info(
        f"Brier score: {brier_score_loss(y_test, probs):.4f} | "
        f"Mean predicted risk: {probs.mean():.3f} vs observed rate: {y_test.mean():.3f}"
    )

    # Clinical threshold (prioritizes catching high-risk patients over false alarms)
    clinical_preds = (probs >= CLINICAL_ALERT_THRESHOLD).astype(int)
    print(f"\n--- Clinical High-Recall Threshold ({CLINICAL_ALERT_THRESHOLD}) Report ---")
    print(classification_report(y_test, clinical_preds))

    precision, recall, thresholds = precision_recall_curve(y_test, probs)

    artifact = {
        "preprocessor": preprocessor,
        "model": model,
        "features": FEATURE_COLS,
        "roc_auc": round(float(roc_auc), 4),
        # Exact Gold-table ICD-10 averages, so live scoring derives high_cost_claim_anomaly identically
        "icd10_avg_claim_map": df.groupby("primary_icd10")["icd10_avg_claim"].first().astype(float).to_dict(),
        "baseline_stats": compute_baseline_stats(X_train),
        "pr_curve": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "thresholds": thresholds.tolist(),
        },
    }

    with open(model_path, "wb") as f:
        pickle.dump(artifact, f)
    logging.info(f"Saved model artifact to {model_path}")

if __name__ == "__main__":
    train_pipeline()
