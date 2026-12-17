"""Baseline feature statistics, inference logging and PSI drift detection."""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

DRIFT_FEATURES = ["age", "length_of_stay", "prior_inpatient_visits", "hba1c_level", "claim_amount_inr"]

MODERATE_PSI = 0.10
SIGNIFICANT_PSI = 0.20
MIN_LIVE_SAMPLES = 10
# PSI is biased upwards on small samples. With 10 bins, chance alone gives a 95th-percentile PSI
# of about 16.9 / n, so below ~200 rows undrifted traffic can still cross the 0.10 threshold.
RELIABLE_SAMPLES = 200
RECENT_WINDOW = 500

INFERENCE_LOG_DDL = """
CREATE TABLE IF NOT EXISTS prediction_inference_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    logged_at TEXT NOT NULL,
    request_payload TEXT NOT NULL,
    readmission_probability REAL NOT NULL,
    risk_tier TEXT NOT NULL
)
"""


def _bin_proportions(values, inner_edges) -> np.ndarray:
    """Share of values per bin. The outer bins are open-ended, so out-of-range values count."""
    bins = np.searchsorted(inner_edges, np.asarray(values, dtype=float), side="right")
    return np.bincount(bins, minlength=len(inner_edges) + 1) / len(bins)


def compute_baseline_stats(df: pd.DataFrame, n_bins: int = 10) -> dict:
    """Training-time reference distribution for each monitored feature.

    Bins are deciles. Discrete features with repeated deciles (e.g. prior_inpatient_visits,
    mostly 0-2) collapse to fewer bins.
    """
    stats = {}
    for col in DRIFT_FEATURES:
        values = df[col].astype(float)
        edges = np.unique(values.quantile(np.linspace(0, 1, n_bins + 1)[1:-1]))
        edges = edges[edges > values.min()]
        stats[col] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "quantiles": {str(q): float(values.quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
            "bin_edges": edges.tolist(),
            "bin_proportions": _bin_proportions(values, edges).tolist(),
        }
    return stats


def calculate_psi(expected, actual, eps: float = 1e-4) -> float:
    """Population Stability Index between two binned distributions."""
    e = np.clip(np.asarray(expected, dtype=float), eps, None)
    a = np.clip(np.asarray(actual, dtype=float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def classify_psi(psi: float) -> str:
    if psi > SIGNIFICANT_PSI:
        return "Significant Drift"
    if psi > MODERATE_PSI:
        return "Moderate Drift"
    return "Stable"


def compute_drift(current: pd.DataFrame, baseline_stats: dict) -> dict:
    """PSI per monitored feature; the overall status follows the worst feature."""
    features = {}
    for col, base in baseline_stats.items():
        psi = calculate_psi(base["bin_proportions"], _bin_proportions(current[col], base["bin_edges"]))
        features[col] = {
            "psi": round(psi, 4),
            "status": classify_psi(psi),
            "baseline_mean": round(base["mean"], 2),
            "current_mean": round(float(current[col].mean()), 2),
        }
    max_psi = max(f["psi"] for f in features.values())
    return {
        "overall_status": classify_psi(max_psi),
        "max_psi": max_psi,
        "sample_size": len(current),
        "low_sample_warning": len(current) < RELIABLE_SAMPLES,
        "features": features,
    }


def log_prediction(db_path: Path, payload: dict, probability: float, risk_tier: str) -> None:
    conn = sqlite3.connect(db_path, timeout=10)
    try:
        with conn:
            conn.execute(INFERENCE_LOG_DDL)
            conn.execute(
                "INSERT INTO prediction_inference_log "
                "(logged_at, request_payload, readmission_probability, risk_tier) VALUES (?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(), json.dumps(payload), probability, risk_tier),
            )
    finally:
        conn.close()


def load_recent_inferences(db_path: Path, limit: int = RECENT_WINDOW) -> pd.DataFrame:
    """Monitored features of the most recent logged requests (empty if nothing is logged yet)."""
    conn = sqlite3.connect(db_path, timeout=10)
    try:
        conn.execute(INFERENCE_LOG_DDL)
        rows = conn.execute(
            "SELECT request_payload FROM prediction_inference_log ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    finally:
        conn.close()
    return pd.DataFrame([json.loads(r[0]) for r in rows], columns=DRIFT_FEATURES)
