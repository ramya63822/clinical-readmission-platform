"""SHAP attributions for the calibrated ensemble."""
import numpy as np
import shap


class CalibratedShapExplainer:
    """Averages TreeExplainer values over the XGBoost model in each calibration fold.

    Values are log-odds contributions to the underlying XGBoost score, before isotonic
    calibration. They rank the drivers but do not add up to the calibrated probability.
    """

    def __init__(self, calibrated_model):
        self._explainers = [
            shap.TreeExplainer(fold.estimator.named_steps["xgb"])
            for fold in calibrated_model.calibrated_classifiers_
        ]

    def shap_values(self, X) -> np.ndarray:
        return np.mean([e.shap_values(X) for e in self._explainers], axis=0)
