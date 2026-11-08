# 🏥 Clinical Claims ETL & 30-Day Readmission Intelligence Platform

An end-to-end Healthcare Data Engineering and Explainable Machine Learning platform that validates hospital admissions and insurance claims, isolates duplicate or malformed billing records into a quarantine audit log, and predicts 30-day patient readmission risk with **SHAP** clinical explanations.

---

## 🏗️ System Architecture

```text
[Raw EHR & Claims Feed]
        │
        ▼
[Pydantic Schema & Duplicate Claims Validator] ──▶ [Quarantine Audit Log (SQLite)]
        │ (Clean Records)
        ▼
[Medallion SQL Warehouse: Bronze ──▶ Silver ──▶ Gold Feature Mart]
        │
        ├──▶ [SMOTE + XGBoost Readmission Classifier] ──▶ [FastAPI REST Endpoint (/predict)]
        │
        └──▶ [Streamlit Clinical Operations & SHAP Explainability Dashboard]
```

---

## ✨ Key Engineering & Data Science Features

### 1. Data Engineering & Claims Quality Layer (`src/etl_pipeline.py`)
* **Medallion Architecture:** Organizes hospital encounters across `bronze_claims_raw`, `silver_encounters`, and `gold_readmission_features` tables.
* **Automated Quarantine & Deduplication:** Flags duplicate insurance claims (matching patient ID, ICD-10 diagnosis, length of stay, and claim amount) and blocks schema violations (negative claims, missing ICD-10 codes, invalid ages) into `quarantine_audit_log`.
* **SQL Window Feature Engineering:** Computes patient-level encounter counts (`PARTITION BY patient_id`) and ICD-10 average claim benchmarks (`PARTITION BY primary_icd10`) to flag high-cost billing anomalies.
* **Automated Testing (`tests/test_etl.py`):** Verifies quarantine routing and warehouse integrity via `pytest`.

### 2. Predictive Risk & Explainability Layer (`src/train_model.py`, `src/api.py`, `src/app.py`)
* **Imbalanced Classification:** Uses **SMOTE** + **XGBoost** to predict 30-day readmission probability, calibrated at a high-recall clinical alert threshold (`0.35`) to minimize missed high-risk discharges.
* **Patient-Level SHAP Explanations:** Computes real-time **SHAP TreeExplainer** feature attributions so clinicians see the exact drivers pushing a patient's risk score (e.g., prior inpatient visits, elevated `HbA1c`, length of stay).
* **Production REST API (`FastAPI`):** Exposes `/predict` and `/health` endpoints with strict Pydantic input validation for seamless EHR integration.

---

## 🚀 Quickstart

### 1. Install Dependencies
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run ETL Pipeline, Data Quality Tests & Model Training
```bash
python src/etl_pipeline.py
python -m pytest -v
python src/train_model.py
```

### 3. Launch Clinical Dashboard & REST API
```bash
# Terminal 1: Streamlit Clinical Dashboard
streamlit run src/app.py

# Terminal 2: FastAPI Inference Service (Swagger UI at http://127.0.0)
uvicorn src.api:app --reload
```

---

## 🐳 Docker Deployment
```bash
docker build -t clinical-readmission-platform .
docker run -p 8501:8501 clinical-readmission-platform
```
