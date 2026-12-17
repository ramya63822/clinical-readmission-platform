"""Settings shared by training, the API and the dashboard."""

# Calibrated probability at or above which a discharge is flagged HIGH risk.
# On the held-out test set this gives about 58% recall at 38% precision.
CLINICAL_ALERT_THRESHOLD = 0.28
