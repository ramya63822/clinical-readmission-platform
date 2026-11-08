import sqlite3
import pandas as pd
from src.etl_pipeline import validate_and_partition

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
