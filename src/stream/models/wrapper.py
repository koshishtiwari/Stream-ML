"""Lightweight, low-latency calibrated model wrapper avoiding pandas on the hot path."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression


@dataclass
class CalibratedModel:
    name: str
    estimator: Any
    calibrator: IsotonicRegression | None
    feature_names: tuple[str, ...]
    medians: np.ndarray
    clip_low: np.ndarray | None = None
    clip_high: np.ndarray | None = None
    threshold: float = 0.5
    metadata: dict[str, Any] | None = None

    def prepare_vector(self, features: dict[str, Any]) -> tuple[np.ndarray, int, int]:
        """Extract ordered float vector, imputing NaNs/missing values and optionally clipping.

        Returns (vector_1d, missing_count, clipped_count).
        """
        n = len(self.feature_names)
        vec = np.empty(n, dtype=np.float64)
        missing = 0
        clipped = 0

        for i, col in enumerate(self.feature_names):
            raw = features.get(col)
            val = np.nan
            if raw is not None:
                try:
                    val = float(raw)
                except (TypeError, ValueError):
                    val = np.nan
            if not np.isfinite(val):
                val = float(self.medians[i])
                missing += 1
            elif self.clip_low is not None and self.clip_high is not None:
                lo = float(self.clip_low[i])
                hi = float(self.clip_high[i])
                if val < lo:
                    val = lo
                    clipped += 1
                elif val > hi:
                    val = hi
                    clipped += 1
            vec[i] = val

        return vec, missing, clipped

    def predict_proba_array(self, X: np.ndarray) -> np.ndarray:
        """Return calibrated probability of class 1 for 2D array X."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        # Replace non-finite values with medians
        if not np.all(np.isfinite(arr)):
            arr = arr.copy()
            for j in range(arr.shape[1]):
                bad = ~np.isfinite(arr[:, j])
                if np.any(bad):
                    arr[bad, j] = self.medians[j]
        if self.clip_low is not None and self.clip_high is not None:
            arr = np.clip(arr, self.clip_low, self.clip_high)

        raw_proba = self.estimator.predict_proba(arr)[:, 1]
        if self.calibrator is not None:
            cal_proba = self.calibrator.predict(raw_proba)
            return np.clip(cal_proba, 1e-6, 1.0 - 1e-6)
        return np.clip(raw_proba, 1e-6, 1.0 - 1e-6)

    def predict_one(self, vec_1d: np.ndarray) -> tuple[int, float]:
        p = float(self.predict_proba_array(vec_1d.reshape(1, -1))[0])
        pred = 1 if p >= self.threshold else 0
        return pred, p
