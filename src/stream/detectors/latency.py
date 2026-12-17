"""Inference latency, stage breakdown, error rate, and multi-window SLO burn-rate monitor."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from river import drift as river_drift


STAGES = ("validation_ms", "feature_prep_ms", "inference_ms", "telemetry_enqueue_ms", "total_ms")


@dataclass
class LatencyRecord:
    timestamp: float
    model_version: str
    total_ms: float
    validation_ms: float
    feature_prep_ms: float
    inference_ms: float
    telemetry_enqueue_ms: float
    is_error: bool


@dataclass
class LatencySLOSnapshot:
    timestamp: float
    rps: float
    global_p50_ms: float
    global_p95_ms: float
    global_p99_ms: float
    error_rate: float
    fast_burn_rate: float
    slow_burn_rate: float
    by_model: dict[str, dict[str, float]]
    by_stage_p95: dict[str, float]
    by_model_stage_p95: dict[str, dict[str, float]]
    is_latency_regression: bool
    is_error_spike: bool
    culprit_model: str | None
    culprit_stage: str | None


@dataclass
class LatencySLOMonitor:
    """Tracks per-stage and per-model inference performance with SRE multi-window burn-rate alerts."""

    slo_p95_ms: float = 15.0
    slo_p99_ms: float = 30.0
    slo_error_rate: float = 0.01
    fast_window_s: float = 8.0
    slow_window_s: float = 25.0
    max_records: int = 10_000

    _records: deque[LatencyRecord] = field(default_factory=lambda: deque(maxlen=10_000))
    _baseline_stage_p95: dict[str, float] = field(
        default_factory=lambda: {
            "validation_ms": 0.15,
            "feature_prep_ms": 0.25,
            "inference_ms": 1.20,
            "telemetry_enqueue_ms": 0.25,
            "total_ms": 2.50,
        }
    )
    _baseline_calibrated: bool = False
    _ph_p95: river_drift.PageHinkley = field(
        default_factory=lambda: river_drift.PageHinkley(min_instances=15, delta=0.5, threshold=25.0)
    )

    def record(self, event: dict[str, Any]) -> None:
        stages = event.get("stage_latencies_ms", {})
        rec = LatencyRecord(
            timestamp=float(event["timestamp"]),
            model_version=str(event.get("model_version", "unknown")),
            total_ms=float(stages.get("total_ms", 0.0)),
            validation_ms=float(stages.get("validation_ms", 0.0)),
            feature_prep_ms=float(stages.get("feature_prep_ms", 0.0)),
            inference_ms=float(stages.get("inference_ms", 0.0)),
            telemetry_enqueue_ms=float(stages.get("telemetry_enqueue_ms", 0.0)),
            is_error=bool(event.get("is_error", False)),
        )
        self._records.append(rec)

    def reset(self) -> None:
        self._records.clear()
        self._ph_p95 = river_drift.PageHinkley(min_instances=15, delta=0.5, threshold=25.0)

    def metrics_since(self, since_ts: float) -> dict[str, float] | None:
        """Compute strictly post-mitigation latency & error metrics (no stale pre-action window)."""
        recs = [r for r in self._records if r.timestamp >= since_ts]
        if len(recs) < 10:
            return None
        totals = np.array([r.total_ms for r in recs], dtype=np.float64)
        return {
            "count": float(len(recs)),
            "p50_ms": float(np.percentile(totals, 50)),
            "p95_ms": float(np.percentile(totals, 95)),
            "p99_ms": float(np.percentile(totals, 99)),
            "error_rate": float(np.mean([r.is_error for r in recs])),
        }

    def evaluate(self, now: float) -> LatencySLOSnapshot:
        fast = [r for r in self._records if (now - r.timestamp) <= self.fast_window_s]
        slow = [r for r in self._records if (now - r.timestamp) <= self.slow_window_s]

        if len(fast) < 10:
            return LatencySLOSnapshot(
                timestamp=now,
                rps=len(fast) / max(self.fast_window_s, 1.0),
                global_p50_ms=0.0,
                global_p95_ms=0.0,
                global_p99_ms=0.0,
                error_rate=0.0,
                fast_burn_rate=0.0,
                slow_burn_rate=0.0,
                by_model={},
                by_stage_p95={s: 0.0 for s in STAGES},
                by_model_stage_p95={},
                is_latency_regression=False,
                is_error_spike=False,
                culprit_model=None,
                culprit_stage=None,
            )

        totals_fast = np.array([r.total_ms for r in fast], dtype=np.float64)
        totals_slow = np.array([r.total_ms for r in slow], dtype=np.float64)

        p50 = float(np.percentile(totals_fast, 50))
        p95 = float(np.percentile(totals_fast, 95))
        p99 = float(np.percentile(totals_fast, 99))
        err_rate = float(np.mean([r.is_error for r in fast]))

        # Calibrate healthy baseline stage latencies once on early healthy traffic
        if not self._baseline_calibrated and len(slow) >= 80 and p95 < self.slo_p95_ms:
            for st in STAGES:
                vals = [getattr(r, st) for r in slow]
                self._baseline_stage_p95[st] = max(float(np.percentile(vals, 95)), 0.05)
            self._baseline_calibrated = True

        # SRE multi-window SLO error-budget burn rate (allowed p95 breach budget = 5%)
        allowed_breach = 0.05
        fast_breach_frac = float(np.mean(totals_fast > self.slo_p95_ms))
        slow_breach_frac = float(np.mean(totals_slow > self.slo_p95_ms))
        fast_burn = fast_breach_frac / allowed_breach
        slow_burn = slow_breach_frac / allowed_breach

        self._ph_p95.update(p95)

        by_stage_p95 = {
            st: float(np.percentile([getattr(r, st) for r in fast], 95)) for st in STAGES
        }

        # Per-model and per-model-stage breakdown
        models = sorted({r.model_version for r in fast})
        by_model: dict[str, dict[str, float]] = {}
        by_model_stage_p95: dict[str, dict[str, float]] = {}
        for m in models:
            m_recs = [r for r in fast if r.model_version == m]
            m_tot = np.array([r.total_ms for r in m_recs], dtype=np.float64)
            by_model[m] = {
                "count": float(len(m_recs)),
                "p50_ms": float(np.percentile(m_tot, 50)),
                "p95_ms": float(np.percentile(m_tot, 95)),
                "p99_ms": float(np.percentile(m_tot, 99)),
                "error_rate": float(np.mean([r.is_error for r in m_recs])),
            }
            by_model_stage_p95[m] = {
                st: float(np.percentile([getattr(r, st) for r in m_recs], 95)) for st in STAGES
            }

        # Multi-window burn-rate alert: prevents single-spike false alarms!
        # Triggers if fast window burns > 3x budget AND slow window burns > 1.5x budget
        # OR severe immediate breach (p95 > 2x SLO on >= 25 requests).
        is_latency_regression = (
            (len(fast) >= 20 and fast_burn >= 3.0 and slow_burn >= 1.5)
            or (len(fast) >= 25 and p95 >= self.slo_p95_ms * 1.8)
        )
        is_error_spike = len(fast) >= 20 and err_rate >= max(self.slo_error_rate * 3.0, 0.03)

        culprit_model = None
        culprit_stage = None
        if is_latency_regression or is_error_spike:
            if is_error_spike:
                culprit_model = max(by_model, key=lambda m: by_model[m]["error_rate"])
            else:
                culprit_model = max(by_model, key=lambda m: by_model[m]["p95_ms"])
                # Attribute stage with largest absolute excess above baseline p95
                m_stages = by_model_stage_p95[culprit_model]
                sub_stages = ("validation_ms", "feature_prep_ms", "inference_ms", "telemetry_enqueue_ms")
                culprit_stage = max(
                    sub_stages,
                    key=lambda s: m_stages[s] - self._baseline_stage_p95.get(s, 0.2),
                )

        return LatencySLOSnapshot(
            timestamp=now,
            rps=len(fast) / max(self.fast_window_s, 1.0),
            global_p50_ms=p50,
            global_p95_ms=p95,
            global_p99_ms=p99,
            error_rate=err_rate,
            fast_burn_rate=fast_burn,
            slow_burn_rate=slow_burn,
            by_model=by_model,
            by_stage_p95=by_stage_p95,
            by_model_stage_p95=by_model_stage_p95,
            is_latency_regression=is_latency_regression,
            is_error_spike=is_error_spike,
            culprit_model=culprit_model,
            culprit_stage=culprit_stage,
        )
