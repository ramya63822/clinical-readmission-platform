import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
DB_PATH = Path("data/clinical_warehouse.db")

DEDUP_KEYS = ["patient_id", "primary_icd10", "length_of_stay", "claim_amount_inr"]

ENCOUNTER_COLUMNS = {
    "encounter_id": "TEXT NOT NULL",
    "claim_id": "TEXT NOT NULL",
    "patient_id": "TEXT",
    "age": "INTEGER",
    "gender": "TEXT",
    "department": "TEXT",
    "primary_icd10": "TEXT",
    "length_of_stay": "INTEGER",
    "num_lab_procedures": "INTEGER",
    "num_medications": "INTEGER",
    "prior_inpatient_visits": "INTEGER",
    "hba1c_level": "REAL",
    "claim_amount_inr": "REAL",
    "discharge_disposition": "TEXT",
    "readmitted_30d": "INTEGER",
}

# table -> (columns, primary key). Bronze is keyed on (encounter_id, claim_id) because a
# duplicate billing claim reuses its original encounter_id: keying on encounter_id alone
# would overwrite the raw duplicate rows that the quarantine audit depends on.
TABLES = {
    "bronze_claims_raw": (
        {**ENCOUNTER_COLUMNS, "ingested_at": "TEXT NOT NULL"},
        ("encounter_id", "claim_id"),
    ),
    "silver_encounters": (
        {**ENCOUNTER_COLUMNS, "ingested_at": "TEXT NOT NULL"},
        ("encounter_id",),
    ),
    "quarantine_audit_log": (
        {
            **ENCOUNTER_COLUMNS,
            "is_duplicate_claim": "INTEGER",
            "quarantine_reason": "TEXT NOT NULL",
            "ingested_at": "TEXT NOT NULL",
        },
        ("claim_id",),
    ),
    "etl_run_metadata": (
        {
            "run_id": "TEXT NOT NULL",
            "run_timestamp": "TEXT NOT NULL",
            "bronze_rows_processed": "INTEGER NOT NULL",
            "silver_upserted": "INTEGER NOT NULL",
            "quarantined_count": "INTEGER NOT NULL",
        },
        ("run_id",),
    ),
}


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

def validate_and_partition(
    raw_df: pd.DataFrame, existing_silver: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a batch into (silver, quarantine).

    A claim is a duplicate if it repeats an earlier claim in the batch, or if it matches a
    claim already in silver under a different claim_id. Re-delivering the same claim_id is
    not a duplicate: the upsert simply refreshes it.
    """
    df = raw_df.copy()
    df["is_duplicate_claim"] = df.duplicated(subset=DEDUP_KEYS, keep="first")

    if existing_silver is not None and not existing_silver.empty:
        matches = df[["claim_id", *DEDUP_KEYS]].reset_index().merge(
            existing_silver[["claim_id", *DEDUP_KEYS]], on=DEDUP_KEYS, suffixes=("", "_prior")
        )
        cross_batch = matches.loc[matches["claim_id"] != matches["claim_id_prior"], "index"]
        df.loc[cross_batch.unique(), "is_duplicate_claim"] = True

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

GOLD_SQL = """
CREATE TABLE gold_readmission_features AS
WITH enriched AS (
    SELECT
        e.*,
        COUNT(e.encounter_id) OVER (PARTITION BY e.patient_id) AS warehouse_patient_encounters,
        ROUND(AVG(e.claim_amount_inr) OVER (PARTITION BY e.primary_icd10), 2) AS icd10_avg_claim
    FROM silver_encounters e
)
SELECT
    enriched.*,
    -- Derived from point-of-discharge data only, so live scoring can reproduce it exactly
    (prior_inpatient_visits + 1) AS total_patient_encounters,
    CASE WHEN claim_amount_inr > 1.8 * icd10_avg_claim THEN 1 ELSE 0 END AS high_cost_claim_anomaly,
    CASE WHEN hba1c_level >= 8.0 THEN 1 ELSE 0 END AS high_glycemic_risk,
    CASE WHEN prior_inpatient_visits >= 2 THEN 1 ELSE 0 END AS frequent_flyer_flag
FROM enriched;
"""


def _ensure_table(conn: sqlite3.Connection, name: str) -> None:
    """Create a table with its primary key. A table from before keyed upserts (no matching
    primary key) is renamed aside rather than dropped, so no data is lost."""
    columns, pk = TABLES[name]
    info = conn.execute(f"PRAGMA table_info({name})").fetchall()
    if info:
        existing_pk = tuple(r[1] for r in sorted((r for r in info if r[5]), key=lambda r: r[5]))
        if existing_pk == pk:
            return
        legacy = f"{name}_legacy_{datetime.now(timezone.utc):%Y%m%d%H%M%S}"
        logging.warning(f"{name} has no primary key {pk}; renaming it to {legacy} and rebuilding.")
        conn.execute(f"ALTER TABLE {name} RENAME TO {legacy}")
    col_defs = ", ".join(f"{col} {sql_type}" for col, sql_type in columns.items())
    conn.execute(f"CREATE TABLE {name} ({col_defs}, PRIMARY KEY ({', '.join(pk)}))")


def _to_sqlite(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return value.item() if isinstance(value, np.generic) else value


def _upsert(conn: sqlite3.Connection, name: str, df: pd.DataFrame) -> int:
    """INSERT ... ON CONFLICT(pk) DO UPDATE: re-delivered rows are refreshed, never duplicated."""
    if df.empty:
        return 0
    columns, pk = TABLES[name]
    cols = list(columns)
    updates = ", ".join(f"{c} = excluded.{c}" for c in cols if c not in pk)
    sql = (
        f"INSERT INTO {name} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))}) "
        f"ON CONFLICT({', '.join(pk)}) DO UPDATE SET {updates}"
    )
    rows = [tuple(_to_sqlite(rec.get(c)) for c in cols) for rec in df.to_dict(orient="records")]
    conn.executemany(sql, rows)
    return len(rows)


def run_pipeline(db_path: Path = DB_PATH, raw_df: pd.DataFrame | None = None) -> dict:
    """Run one incremental, idempotent ETL batch. The whole run is a single transaction:
    on any failure nothing is written, including the etl_run_metadata row."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_df is None:
        logging.info("Extracting raw EHR admissions and billing claims...")
        raw_df = generate_raw_hospital_feed(6000)

    run_id = uuid.uuid4().hex
    run_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")

    conn = sqlite3.connect(db_path, isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        for name in TABLES:
            _ensure_table(conn, name)

        bronze = raw_df.assign(ingested_at=run_ts)
        _upsert(conn, "bronze_claims_raw", bronze)

        logging.info("Running Pydantic schema validation & duplicate claims deduplication...")
        existing_silver = pd.read_sql(
            f"SELECT claim_id, {', '.join(DEDUP_KEYS)} FROM silver_encounters", conn
        )
        silver_df, quarantine_df = validate_and_partition(raw_df, existing_silver)
        silver_upserted = _upsert(conn, "silver_encounters", silver_df.assign(ingested_at=run_ts))
        quarantined = _upsert(conn, "quarantine_audit_log", quarantine_df.assign(ingested_at=run_ts))
        logging.info(f"Silver Upserted Rows: {silver_upserted:,} | Quarantined Rows: {quarantined:,}")

        logging.info("Rebuilding Gold clinical feature mart from silver via SQL window functions...")
        conn.execute("DROP TABLE IF EXISTS gold_readmission_features")
        conn.execute(GOLD_SQL)

        metadata = {
            "run_id": run_id,
            "run_timestamp": run_ts,
            "bronze_rows_processed": len(raw_df),
            "silver_upserted": silver_upserted,
            "quarantined_count": quarantined,
        }
        _upsert(conn, "etl_run_metadata", pd.DataFrame([metadata]))
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()

    logging.info(f"ETL run {run_id} completed successfully.")
    return metadata


if __name__ == "__main__":
    run_pipeline()
