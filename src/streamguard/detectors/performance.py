"""Label-free performance estimation (CBPE, ATC, Entropy) and online concept drift detection."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from river import drift as river_drift
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score


def estimate_cbpe(probs: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Confidence-Based Performance Estimation (CBPE) for calibrated binary classifiers.

    Computes expected confusion matrix entries directly from calibrated probabilities:
      E[TP] = sum(p_i for y_hat=1), E[FP] = sum(1-p_i for y_hat=1)
      E[TN] = sum(1-p_i for y_hat=0), E[FN] = sum(p_i for y_hat=0)
    Plus expected ROC-AUC via expected TPR/FPR sweep and analytical accuracy standard error.
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    n = len(p)
    if n == 0:
        return {
            "accuracy": 0.0,
            "accuracy_se": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "roc_auc": 0.5,
        }

    pred_pos = p >= threshold
    tp = float(np.sum(p[pred_pos]))
    fp = float(np.sum(1.0 - p[pred_pos]))
    tn = float(np.sum(1.0 - p[~pred_pos]))
    fn = float(np.sum(p[~pred_pos]))

    acc = (tp + tn) / n
    # Variance of sum of independent Bernoullis: sum(p_i * (1 - p_i))
    acc_se = float(np.sqrt(np.sum(p * (1.0 - p))) / n)
    prec = tp / max(tp + fp, 1e-9)
    rec = tp / max(tp + fn, 1e-9)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-9)

    # Expected ROC-AUC across sorted thresholds (O(n log n))
    order = np.argsort(-p)
    p_sorted = p[order]
    total_pos = float(np.sum(p_sorted))
    total_neg = float(n - total_pos)
    if total_pos > 1e-6 and total_neg > 1e-6:
        cum_tp = np.cumsum(p_sorted) / total_pos
        cum_fp = np.cumsum(1.0 - p_sorted) / total_neg
        tpr = np.concatenate(([0.0], cum_tp, [1.0]))
        fpr = np.concatenate(([0.0], cum_fp, [1.0]))
        roc_auc = float(np.trapezoid(tpr, fpr))
    else:
        roc_auc = 0.5

    return {
        "accuracy": float(acc),
        "accuracy_se": acc_se,
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": float(np.clip(roc_auc, 0.0, 1.0)),
    }


def estimate_atc(probs: np.ndarray, atc_threshold: float) -> float:
    """Average Thresholded Confidence (Garg et al., ICLR 2022) accuracy estimator."""
    p = np.asarray(probs, dtype=np.float64)
    if len(p) == 0:
        return 0.0
    conf = np.maximum(p, 1.0 - p)
    return float(np.mean(conf > atc_threshold))


def estimate_entropy_proxy(
    probs: np.ndarray, ref_entropy: float, ref_accuracy: float
) -> dict[str, float]:
    """Prediction Shannon entropy proxy (maps entropy increase to rough accuracy proxy)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    if len(p) == 0:
        return {"mean_entropy": 0.0, "entropy_delta": 0.0, "proxy_accuracy": ref_accuracy}
    ent = float(np.mean(-(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))))
    delta = ent - ref_entropy
    # Linear first-order approximation around reference operating point (ln(2) ≈ 0.693 -> 0.5 acc)
    slope = (ref_accuracy - 0.5) / max(np.log(2.0) - ref_entropy, 0.05)
    proxy_acc = float(np.clip(ref_accuracy - slope * delta, 0.5, 1.0))
    return {"mean_entropy": ent, "entropy_delta": delta, "proxy_accuracy": proxy_acc}


@dataclass
class LabeledObservation:
    request_id: str
    timestamp: float
    label_timestamp: float
    model_version: str
    prediction: int
    probability: float
    true_label: int
    features: dict[str, Any]


@dataclass
class PerformanceSnapshot:
    timestamp: float
    estimated_cbpe: dict[str, float]
    estimated_atc_accuracy: float
    entropy_proxy: dict[str, float]
    realized_global: dict[str, float] | None
    realized_by_model: dict[str, dict[str, float]]
    estimation_gap_accuracy: float | None
    concept_drift_adwin: bool
    concept_drift_ph: bool
    is_concept_drift: bool
    labeled_count_window: int
    mean_label_delay_s: float


@dataclass
class PerformanceMonitor:
    """Tracks label-free estimates, delayed ground-truth metrics, and streaming concept drift."""

    baseline_accuracy: float
    baseline_entropy: float
    atc_threshold: float
    window_size: int = 300
    retrain_buffer_size: int = 2000

    # Pending predictions awaiting delayed ground-truth labels: request_id -> record
    _pending: dict[str, dict[str, Any]] = field(default_factory=dict)
    _pending_order: deque[str] = field(default_factory=deque)
    _max_pending: int = 20_000

    # Recent labeled observations (rolling window + larger retrain buffer)
    _labeled_window: deque[LabeledObservation] = field(default_factory=lambda: deque(maxlen=400))
    _retrain_buffer: deque[LabeledObservation] = field(default_factory=lambda: deque(maxlen=2500))
    _by_model_labeled: dict[str, deque[LabeledObservation]] = field(default_factory=dict)

    # River concept drift detectors on prediction error & Brier score stream (per model & champion)
    _adwin_err: dict[str, river_drift.ADWIN] = field(default_factory=dict)
    _ph_err: dict[str, river_drift.PageHinkley] = field(default_factory=dict)
    _adwin_triggered_at: float = 0.0
    _ph_triggered_at: float = 0.0

    def record_prediction(self, pred_event: dict[str, Any]) -> None:
        req_id = pred_event["request_id"]
        self._pending[req_id] = pred_event
        self._pending_order.append(req_id)
        while len(self._pending_order) > self._max_pending:
            old_id = self._pending_order.popleft()
            self._pending.pop(old_id, None)

    def _get_detectors(self, model_name: str) -> tuple[river_drift.ADWIN, river_drift.PageHinkley]:
        if model_name not in self._adwin_err:
            self._adwin_err[model_name] = river_drift.ADWIN(delta=0.005)
            self._ph_err[model_name] = river_drift.PageHinkley(
                min_instances=40, delta=0.01, threshold=18.0
            )
        return self._adwin_err[model_name], self._ph_err[model_name]

    def record_label(self, request_id: str, true_label: int, label_ts: float) -> LabeledObservation | None:
        pred_ev = self._pending.pop(request_id, None)
        if pred_ev is None:
            return None

        model_name = pred_ev["model_version"]
        obs = LabeledObservation(
            request_id=request_id,
            timestamp=float(pred_ev["timestamp"]),
            label_timestamp=label_ts,
            model_version=model_name,
            prediction=int(pred_ev["prediction"]),
            probability=float(pred_ev["probability"]),
            true_label=int(true_label),
            features=pred_ev["features"],
        )
        self._labeled_window.append(obs)
        self._retrain_buffer.append(obs)

        if model_name not in self._by_model_labeled:
            self._by_model_labeled[model_name] = deque(maxlen=self.window_size)
        self._by_model_labeled[model_name].append(obs)

        # Feed 0/1 error into River ADWIN & PageHinkley for this model
        err = 1.0 if obs.prediction != obs.true_label else 0.0
        adwin, ph = self._get_detectors(model_name)
        adwin.update(err)
        if adwin.drift_detected:
            self._adwin_triggered_at = label_ts
        ph.update(err)
        if ph.drift_detected:
            self._ph_triggered_at = label_ts
        return obs

    def reset_for_model(self, model_name: str | None = None) -> None:
        if model_name is None:
            self._adwin_err.clear()
            self._ph_err.clear()
            self._adwin_triggered_at = 0.0
            self._ph_triggered_at = 0.0
            self._pending.clear()
            self._pending_order.clear()
            self._labeled_window.clear()
            self._retrain_buffer.clear()
            self._by_model_labeled.clear()
        else:
            self._adwin_err.pop(model_name, None)
            self._ph_err.pop(model_name, None)
            self._by_model_labeled.pop(model_name, None)

    def get_retrain_buffer(self) -> list[LabeledObservation]:
        return list(self._retrain_buffer)

    def get_labeled_window(self, model_name: str | None = None) -> list[LabeledObservation]:
        if model_name is None:
            return list(self._labeled_window)
        return list(self._by_model_labeled.get(model_name, ()))

    @staticmethod
    def _compute_realized(obs_list: list[LabeledObservation]) -> dict[str, float]:
        y_true = np.array([o.true_label for o in obs_list], dtype=int)
        y_pred = np.array([o.prediction for o in obs_list], dtype=int)
        probs = np.array([o.probability for o in obs_list], dtype=np.float64)
        roc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.5
        return {
            "count": float(len(obs_list)),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "roc_auc": roc,
            "brier": float(brier_score_loss(y_true, probs)),
        }

    def evaluate(
        self,
        recent_probs: np.ndarray,
        timestamp: float,
        active_primary_model: str = "champion",
    ) -> PerformanceSnapshot:
        cbpe = estimate_cbpe(recent_probs)
        atc_acc = estimate_atc(recent_probs, self.atc_threshold)
        ent = estimate_entropy_proxy(recent_probs, self.baseline_entropy, self.baseline_accuracy)

        realized_by_model: dict[str, dict[str, float]] = {}
        for m_name, dq in self._by_model_labeled.items():
            # Only consider labels from recent horizon (last 60s)
            recent_obs = [o for o in dq if (timestamp - o.label_timestamp) <= 60.0]
            if len(recent_obs) >= 25:
                realized_by_model[m_name] = self._compute_realized(recent_obs)

        recent_global = [o for o in self._labeled_window if (timestamp - o.label_timestamp) <= 60.0]
        realized_global = self._compute_realized(recent_global) if len(recent_global) >= 30 else None
        mean_delay = (
            float(np.mean([max(0.0, o.label_timestamp - o.timestamp) for o in recent_global]))
            if recent_global
            else 0.0
        )

        # Estimation gap: |CBPE estimated accuracy - realized accuracy|
        gap = None
        if realized_global is not None and len(recent_probs) >= 20:
            gap = float(cbpe["accuracy"] - realized_global["accuracy"])

        adwin_recent = (timestamp - self._adwin_triggered_at) <= 20.0
        ph_recent = (timestamp - self._ph_triggered_at) <= 20.0

        # Concept drift confirmation: primary model's realized accuracy dropped significantly
        # below baseline AND (streaming detector fired OR large CBPE-vs-realized calibration gap)
        primary_real = realized_by_model.get(active_primary_model) or realized_global
        is_concept_drift = False
        if primary_real is not None and primary_real["count"] >= 40:
            acc_drop = self.baseline_accuracy - primary_real["accuracy"]
            if acc_drop >= 0.12 and (adwin_recent or ph_recent or (gap is not None and gap >= 0.10)):
                is_concept_drift = True

        return PerformanceSnapshot(
            timestamp=timestamp,
            estimated_cbpe=cbpe,
            estimated_atc_accuracy=atc_acc,
            entropy_proxy=ent,
            realized_global=realized_global,
            realized_by_model=realized_by_model,
            estimation_gap_accuracy=gap,
            concept_drift_adwin=adwin_recent,
            concept_drift_ph=ph_recent,
            is_concept_drift=is_concept_drift,
            labeled_count_window=len(recent_global),
            mean_label_delay_s=mean_delay,
        )
