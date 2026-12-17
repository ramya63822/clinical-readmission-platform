import pickle
import sqlite3
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from src.etl_pipeline import generate_raw_hospital_feed, run_pipeline, validate_and_partition
from src.monitoring import DRIFT_FEATURES, compute_drift
from src.train_model import train_pipeline


def _counts(db_path, *tables):
    conn = sqlite3.connect(db_path)
    try:
        return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}
    finally:
        conn.close()

def test_duplicate_and_schema_quarantine():
    sample = pd.DataFrame([
        {
            "encounter_id": "ENC_1", "claim_id": "CLM_1", "patient_id": "PAT_1",
            "age": 55, "gender": "Male", "department": "Cardiology",
            "primary_icd10": "I50.9", "length_of_stay": 4, "num_lab_procedures": 20,
            "num_medications": 8, "prior_inpatient_visits": 1, "hba1c_level": 7.1,
            "claim_amount_inr": 45000.0, "discharge_disposition": "Home", "readmitted_30d": 0
        },
        {
            "encounter_id": "ENC_2", "claim_id": "CLM_DUP", "patient_id": "PAT_1",
            "age": 55, "gender": "Male", "department": "Cardiology",
            "primary_icd10": "I50.9", "length_of_stay": 4, "num_lab_procedures": 20,
            "num_medications": 8, "prior_inpatient_visits": 1, "hba1c_level": 7.1,
            "claim_amount_inr": 45000.0, "discharge_disposition": "Home", "readmitted_30d": 0
        },
        {
            "encounter_id": "ENC_3", "claim_id": "CLM_BAD", "patient_id": "PAT_2",
            "age": -10, "gender": "Female", "department": "Endocrinology",
            "primary_icd10": "E11.9", "length_of_stay": 3, "num_lab_procedures": 12,
            "num_medications": 5, "prior_inpatient_visits": 0, "hba1c_level": 8.4,
            "claim_amount_inr": 30000.0, "discharge_disposition": "Home", "readmitted_30d": 1
        }
    ])

    silver, quarantine = validate_and_partition(sample)
    assert len(silver) == 1
    assert len(quarantine) == 2
    assert "DUPLICATE_BILLING_CLAIM" in quarantine["quarantine_reason"].values

def test_gold_warehouse_integrity():
    conn = sqlite3.connect("data/clinical_warehouse.db")
    gold_df = pd.read_sql("SELECT * FROM gold_readmission_features", conn)
    conn.close()

    assert len(gold_df) > 5000
    assert gold_df["primary_icd10"].isnull().sum() == 0
    assert (gold_df["age"] >= 0).all()
    assert (gold_df["claim_amount_inr"] > 0).all()


def test_pipeline_rerun_is_idempotent(tmp_path):
    db_path = tmp_path / "warehouse.db"
    batch = generate_raw_hospital_feed(6000)
    tables = ("bronze_claims_raw", "silver_encounters", "quarantine_audit_log", "gold_readmission_features")

    first = run_pipeline(db_path=db_path, raw_df=batch)
    after_first = _counts(db_path, *tables)
    second = run_pipeline(db_path=db_path, raw_df=batch)
    after_second = _counts(db_path, *tables)

    assert after_first == after_second
    assert after_first["bronze_claims_raw"] == len(batch)
    assert after_first["silver_encounters"] == after_first["gold_readmission_features"]

    conn = sqlite3.connect(db_path)
    silver_dupes = conn.execute(
        "SELECT COUNT(*) - COUNT(DISTINCT encounter_id) FROM silver_encounters").fetchone()[0]
    gold_dupes = conn.execute(
        "SELECT COUNT(*) - COUNT(DISTINCT encounter_id) FROM gold_readmission_features").fetchone()[0]
    runs = pd.read_sql("SELECT * FROM etl_run_metadata ORDER BY run_timestamp", conn)
    conn.close()

    assert silver_dupes == 0
    assert gold_dupes == 0
    assert len(runs) == 2
    assert set(runs["run_id"]) == {first["run_id"], second["run_id"]}
    assert (runs["bronze_rows_processed"] == len(batch)).all()
    assert (runs["silver_upserted"] == after_first["silver_encounters"]).all()
    assert (runs["quarantined_count"] == after_first["quarantine_audit_log"]).all()


def test_incremental_batch_catches_cross_batch_duplicate(tmp_path):
    db_path = tmp_path / "warehouse.db"
    batch = generate_raw_hospital_feed(6000)
    run_pipeline(db_path=db_path, raw_df=batch)
    before = _counts(db_path, "silver_encounters", "quarantine_audit_log")

    # Next batch: one brand-new encounter, plus a re-billed copy of a claim already in silver
    new_encounter = batch.iloc[[1000]].assign(encounter_id="ENC_NEW_1", claim_id="CLM_NEW_1", patient_id="PAT_NEW_1")
    rebilled = batch.iloc[[1001]].assign(claim_id="CLM_REBILL_1")
    run_pipeline(db_path=db_path, raw_df=pd.concat([new_encounter, rebilled], ignore_index=True))
    after = _counts(db_path, "silver_encounters", "quarantine_audit_log")

    assert after["silver_encounters"] == before["silver_encounters"] + 1
    assert after["quarantine_audit_log"] == before["quarantine_audit_log"] + 1
    conn = sqlite3.connect(db_path)
    reason = conn.execute(
        "SELECT quarantine_reason FROM quarantine_audit_log WHERE claim_id = 'CLM_REBILL_1'").fetchone()[0]
    conn.close()
    assert reason == "DUPLICATE_BILLING_CLAIM"


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Fresh warehouse + model in a temp folder, so tests never touch the real artifacts."""
    root = tmp_path_factory.mktemp("mlops")
    db_path, model_path = root / "warehouse.db", root / "model.pkl"
    run_pipeline(db_path=db_path)
    train_pipeline(db_path=db_path, model_path=model_path)
    with open(model_path, "rb") as f:
        artifact = pickle.load(f)
    conn = sqlite3.connect(db_path)
    gold = pd.read_sql("SELECT * FROM gold_readmission_features", conn)
    conn.close()
    return artifact, gold


def test_model_is_calibrated_with_baseline_stats(trained):
    artifact, gold = trained
    assert isinstance(artifact["model"], CalibratedClassifierCV)
    assert artifact["model"].method == "isotonic"
    assert {"preprocessor", "features", "roc_auc", "pr_curve", "icd10_avg_claim_map"} <= artifact.keys()

    assert set(artifact["baseline_stats"]) == set(DRIFT_FEATURES)
    for stats in artifact["baseline_stats"].values():
        assert {"mean", "std", "quantiles", "bin_edges", "bin_proportions"} <= stats.keys()
        assert sum(stats["bin_proportions"]) == pytest.approx(1.0)

    # Calibrated to the true base rate, not SMOTE's 50%
    X = artifact["preprocessor"].transform(gold[artifact["features"]])
    mean_risk = artifact["model"].predict_proba(X)[:, 1].mean()
    assert mean_risk == pytest.approx(gold["readmitted_30d"].mean(), abs=0.03)


def test_psi_detects_shifted_data_only(trained):
    artifact, gold = trained
    baseline = artifact["baseline_stats"]

    unshifted = compute_drift(gold, baseline)
    assert all(f["psi"] < 0.05 for f in unshifted["features"].values())
    assert unshifted["overall_status"] == "Stable"

    shifted = gold.copy()
    for col in DRIFT_FEATURES:
        shifted[col] = shifted[col] + 1.5 * baseline[col]["std"]
    drifted = compute_drift(shifted, baseline)
    assert all(f["psi"] > 0.20 for f in drifted["features"].values())
    assert drifted["overall_status"] == "Significant Drift"


def test_api_logs_predictions_and_reports_drift(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from src import api

    db_path = tmp_path / "inference.db"
    monkeypatch.setattr(api, "DB_PATH", db_path)
    client = TestClient(api.app)
    payload = {
        "age": 71, "gender": "Male", "department": "Cardiology", "primary_icd10": "I50.9",
        "length_of_stay": 7, "num_lab_procedures": 45, "num_medications": 15,
        "prior_inpatient_visits": 3, "hba1c_level": 8.9, "claim_amount_inr": 92000.0,
        "discharge_disposition": "Home",
    }

    assert client.get("/drift").json()["overall_status"] == "Insufficient Data"
    for _ in range(10):
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        assert len(response.json()["top_shap_drivers"]) == 5
    assert _counts(db_path, "prediction_inference_log") == {"prediction_inference_log": 10}

    drift = client.get("/drift").json()
    assert drift["sample_size"] == 10
    assert drift["overall_status"] == "Significant Drift"  # ten identical patients
    assert drift["low_sample_warning"] is True
