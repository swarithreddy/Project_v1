"""Version-safe probability calibration wrapper (Platt Scaling & Isotonic Regression)."""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class ProbabilityCalibrator:
    def __init__(self, method: str = "platt") -> None:
        if method not in ("platt", "isotonic"):
            raise ValueError(f"Unsupported calibration method: {method}")
        self.method = method
        self._model = None

    @staticmethod
    def _to_logits(probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p)).reshape(-1, 1)

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "ProbabilityCalibrator":
        if self.method == "platt":
            self._model = LogisticRegression(C=1e6, solver="lbfgs")
            self._model.fit(self._to_logits(probs), y_true)
        else:
            self._model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            self._model.fit(np.asarray(probs, dtype=np.float64), y_true)
        return self

    def predict_proba(self, probs: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Calibrator must be fitted before calling predict_proba.")
        if self.method == "platt":
            return self._model.predict_proba(self._to_logits(probs))[:, 1]
        return np.asarray(self._model.predict(np.asarray(probs, dtype=np.float64)), dtype=np.float64)
