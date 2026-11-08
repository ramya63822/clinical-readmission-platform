import logging
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
DB_PATH = Path("data/clinical_warehouse.db")


class PatientEncounterSchema(BaseModel):
    encounter_id: str
    claim_id: str
    patient_id: str
    age: int = Field(ge=0, le=120)
    gender: str
    department: str
    primary_icd10: str
    length_of_stay: int = Field(ge=1)
    num_lab_procedures: int = Field(ge=0)
    num_medications: int = Field(ge=0)
    prior_inpatient_visits: int = Field(ge=0)
    hba1c_level: float = Field(ge=3.0, le=18.0)
    claim_amount_inr: float = Field(gt=0)
    discharge_disposition: str
    readmitted_30d: int = Field(ge=0, le=1)

def generate_raw_hospital_feed(n_records: int = 6000) -> pd.DataFrame:
    np.random.seed(42)
    departments = ["Cardiology", "Endocrinology", "General Medicine", "Pulmonology", "Nephrology"]
    icd10_codes = ["I50.9", "E11.9", "J44.9", "N18.9", "I10", "J18.9"]
    dispositions = ["Home", "Home Health Service", "Rehab Facility", "Left AMA"]

    los = np.random.randint(1, 15, size=n_records)
    labs = np.random.randint(5, 85, size=n_records)

    df = pd.DataFrame({
        "encounter_id": [f"ENC_{100000 + i}" for i in range(n_records)],
        "claim_id": [f"CLM_{500000 + i}" for i in range(n_records)],
        "patient_id": [f"PAT_{np.random.randint(10000, 14000)}" for _ in range(n_records)],
        "age": np.random.randint(18, 92, size=n_records),
        "gender": np.random.choice(["Male", "Female"], size=n_records),
        "department": np.random.choice(departments, size=n_records, p=[0.25, 0.25, 0.20, 0.15, 0.15]),
        "primary_icd10": np.random.choice(icd10_codes, size=n_records),
        "length_of_stay": los,
        "num_lab_procedures": labs,
        "num_medications": np.random.randint(1, 30, size=n_records),
        "prior_inpatient_visits": np.random.poisson(0.8, size=n_records),
        "hba1c_level": np.round(np.random.normal(7.2, 1.8, size=n_records).clip(4.2, 15.5), 1),
        "claim_amount_inr": np.round(12000 + (los * 8500) + (labs * 450) + np.random.normal(0, 3000, n_records), 2),
        "discharge_disposition": np.random.choice(dispositions, size=n_records, p=[0.70, 0.15, 0.10, 0.05]),
    })

    # Clinical risk log-odds signal
    risk_score = (
        0.02 * (df["age"] - 50)
        + 0.48 * df["prior_inpatient_visits"]
        + 0.09 * df["length_of_stay"]
        + 0.35 * (df["hba1c_level"] >= 8.0).astype(int)
        + 0.70 * (df["discharge_disposition"] == "Left AMA").astype(int)
        - 2.45
    )
    prob = 1 / (1 + np.exp(-risk_score))
    df["readmitted_30d"] = (np.random.rand(n_records) < prob).astype(int)

    # Inject production anomalies: invalid ages, negative claims, missing ICD-10, duplicate claims
    df.loc[0:14, "age"] = -4
    df.loc[15:29, "claim_amount_inr"] = -2500.0
    df.loc[30:44, "primary_icd10"] = None

    duplicates = df.iloc[200:240].copy()
    duplicates["claim_id"] = [f"CLM_DUP_{i}" for i in range(40)]
    return pd.concat([df, duplicates], ignore_index=True)

def validate_and_partition(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = raw_df.copy()
    df["is_duplicate_claim"] = df.duplicated(
        subset=["patient_id", "primary_icd10", "length_of_stay", "claim_amount_inr"],
        keep="first",
    )

    valid_rows = []
    quarantined_rows = []

    for row in df.to_dict(orient="records"):
        if row["is_duplicate_claim"]:
            row["quarantine_reason"] = "DUPLICATE_BILLING_CLAIM"
            quarantined_rows.append(row)
            continue
        try:
            validated = PatientEncounterSchema(**row)
            valid_rows.append(validated.model_dump())
        except ValidationError as exc:
            err_field = exc.errors()[0]["loc"][0]
            row["quarantine_reason"] = f"SCHEMA_VIOLATION:{err_field}"
            quarantined_rows.append(row)

    return pd.DataFrame(valid_rows), pd.DataFrame(quarantined_rows)

def run_pipeline() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    logging.info("Extracting raw EHR admissions and billing claims...")
    raw_df = generate_raw_hospital_feed(6000)

    conn = sqlite3.connect(DB_PATH)
    raw_df.to_sql("bronze_claims_raw", conn, if_exists="replace", index=False)

    logging.info("Running Pydantic schema validation & duplicate claims deduplication...")
    silver_df, quarantine_df = validate_and_partition(raw_df)
    silver_df.to_sql("silver_encounters", conn, if_exists="replace", index=False)
    quarantine_df.to_sql("quarantine_audit_log", conn, if_exists="replace", index=False)

    logging.info(f"Silver Validated Rows: {len(silver_df):,} | Quarantined Rows: {len(quarantine_df):,}")

    logging.info("Materializing Gold clinical feature mart via SQL window functions...")
    conn.execute("DROP TABLE IF EXISTS gold_readmission_features;")
    conn.execute("""
    CREATE TABLE gold_readmission_features AS
    SELECT
        e.*,
        COUNT(e.encounter_id) OVER (PARTITION BY e.patient_id) AS total_patient_encounters,
        ROUND(AVG(e.claim_amount_inr) OVER (PARTITION BY e.primary_icd10), 2) AS icd10_avg_claim,
        CASE WHEN e.claim_amount_inr > (1.8 * AVG(e.claim_amount_inr) OVER (PARTITION BY e.primary_icd10))
             THEN 1 ELSE 0 END AS high_cost_claim_anomaly,
        CASE WHEN e.hba1c_level >= 8.0 THEN 1 ELSE 0 END AS high_glycemic_risk,
        CASE WHEN e.prior_inpatient_visits >= 2 THEN 1 ELSE 0 END AS frequent_flyer_flag
    FROM silver_encounters e;
    """)
    conn.commit()
    conn.close()
    logging.info("ETL & Claims Audit pipeline completed successfully.")

if __name__ == "__main__":
    run_pipeline()
