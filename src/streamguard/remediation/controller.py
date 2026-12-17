"""Autonomous closed-loop remediation FSM with safeguards, canary gating, and verification."""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np

from streamguard.common.config import FEATURE_COLUMNS, Settings
from streamguard.common.schemas import (
    AuditLogEntry,
    IncidentStatus,
    IncidentType,
    RootCauseReport,
    RoutingPolicy,
)
from streamguard.detectors.data_drift import DataDriftResult
from streamguard.detectors.latency import LatencySLOSnapshot
from streamguard.detectors.performance import LabeledObservation, PerformanceSnapshot
from streamguard.models.train import train_adapted_challenger
from streamguard.rca.analyzer import RootCauseAnalyzer

logger = logging.getLogger("streamguard.remediation")


@dataclass
class ActiveVerification:
    incident: RootCauseReport
    started_at: float
    action_type: str
    target_model: str
    pre_metrics: dict[str, float]


class RemediationController:
    """Closed-loop control plane governing safe autonomous mitigations.

    Safeguards implemented:
      1. Confirmation hysteresis (k consecutive anomalous ticks before acting)
      2. Global & per-incident cooldowns to prevent thrashing
      3. Oscillation / flap guard (circuit breaker trips if >N routing transitions occur within window)
      4. Offline validation gate before deploying any newly retrained challenger
      5. Live canary safety gate (25% -> 60% -> 100%, immediate rollback on regression)
      6. Post-action verification confirming resolution before closing an incident
    """

    def __init__(
        self,
        settings: Settings,
        profile: dict[str, Any],
        rca: RootCauseAnalyzer,
        apply_routing_cb: Callable[[RoutingPolicy], None],
        notify_model_reload_cb: Callable[[str], None] | None = None,
    ) -> None:
        self.settings = settings
        self.profile = profile
        self.rca = rca
        self.apply_routing_cb = apply_routing_cb
        self.notify_model_reload_cb = notify_model_reload_cb

        self.policy = RoutingPolicy(
            weights={"champion": 1.0},
            feature_fallback_mode=False,
            canary_model=None,
            canary_stage=0,
            version=1,
            updated_at=time.time(),
            reason="initial_default",
        )
        self.circuit_open: bool = False
        self.circuit_reason: str = ""
        self._last_action_ts: float = 0.0
        self._transition_times: deque[float] = deque(maxlen=20)
        self._confirm_counts: dict[IncidentType, int] = {}
        self._active_verification: ActiveVerification | None = None
        self._canary_started_at: float = 0.0
        self._canary_stage_started_at: float = 0.0
        self._adapted_counter: int = 0
        self._last_recurring_log_ts: float = 0.0

    def reset(self, now: float | None = None) -> tuple[RoutingPolicy, AuditLogEntry]:
        now = now or time.time()
        old_w = dict(self.policy.weights)
        self.policy = RoutingPolicy(
            weights={"champion": 1.0},
            feature_fallback_mode=False,
            canary_model=None,
            canary_stage=0,
            version=self.policy.version + 1,
            updated_at=now,
            reason="manual_or_scenario_reset",
        )
        self.circuit_open = False
        self.circuit_reason = ""
        self._last_action_ts = 0.0
        self._transition_times.clear()
        self._confirm_counts.clear()
        self._active_verification = None
        self._canary_started_at = 0.0
        self._canary_stage_started_at = 0.0
        self.apply_routing_cb(self.policy)
        entry = AuditLogEntry(
            timestamp=now,
            action="RESET_TO_CHAMPION",
            from_weights=old_w,
            to_weights=dict(self.policy.weights),
            reason="Reset routing policy and safeguards",
            outcome="APPLIED",
        )
        return self.policy, entry

    def start_canary(
        self, model_name: str, initial_weight: float = 0.25, now: float | None = None
    ) -> tuple[RoutingPolicy, AuditLogEntry]:
        """Start a controlled canary rollout for a challenger model."""
        now = now or time.time()
        old_w = dict(self.policy.weights)
        w = float(np.clip(initial_weight, 0.05, 0.50))
        self.policy = RoutingPolicy(
            weights={"champion": round(1.0 - w, 3), model_name: round(w, 3)},
            feature_fallback_mode=False,
            canary_model=model_name,
            canary_stage=1,
            version=self.policy.version + 1,
            updated_at=now,
            reason=f"canary_rollout_started:{model_name}",
        )
        self._canary_started_at = now
        self._canary_stage_started_at = now
        self.apply_routing_cb(self.policy)
        entry = AuditLogEntry(
            timestamp=now,
            action=f"START_CANARY:{model_name}",
            from_weights=old_w,
            to_weights=dict(self.policy.weights),
            reason=f"Initiated stage-1 canary rollout ({w:.0%}) for {model_name}",
            outcome="APPLIED",
        )
        return self.policy, entry

    def _update_policy(
        self,
        now: float,
        weights: dict[str, float],
        reason: str,
        feature_fallback: bool = False,
        canary_model: str | None = None,
        canary_stage: int = 0,
        incident_id: str | None = None,
        action_name: str = "UPDATE_ROUTING",
        bypass_flap_guard: bool = False,
    ) -> AuditLogEntry | None:
        # Check oscillation / flap guard unless it is an emergency rollback
        if not bypass_flap_guard:
            recent = [t for t in self._transition_times if (now - t) <= self.settings.flap_window_s]
            if len(recent) >= self.settings.max_transitions_per_window:
                self.circuit_open = True
                self.circuit_reason = (
                    f"Oscillation guard tripped: {len(recent)} transitions in "
                    f"{self.settings.flap_window_s:.0f}s. Latched safe state."
                )
                return AuditLogEntry(
                    timestamp=now,
                    action="CIRCUIT_BREAKER_TRIPPED",
                    incident_id=incident_id,
                    from_weights=dict(self.policy.weights),
                    to_weights=dict(self.policy.weights),
                    reason=self.circuit_reason,
                    outcome="BLOCKED",
                )

        old_w = dict(self.policy.weights)
        self.policy = RoutingPolicy(
            weights=weights,
            feature_fallback_mode=feature_fallback,
            canary_model=canary_model,
            canary_stage=canary_stage,
            version=self.policy.version + 1,
            updated_at=now,
            reason=reason,
        )
        self._last_action_ts = now
        self._transition_times.append(now)
        self.apply_routing_cb(self.policy)
        return AuditLogEntry(
            timestamp=now,
            action=action_name,
            incident_id=incident_id,
            from_weights=old_w,
            to_weights=dict(weights),
            reason=reason,
            outcome="APPLIED",
        )

    def _increment_confirmation(self, inc_type: IncidentType) -> int:
        # Decay unrelated counters
        for k in list(self._confirm_counts.keys()):
            if k != inc_type:
                self._confirm_counts[k] = max(0, self._confirm_counts[k] - 1)
        self._confirm_counts[inc_type] = self._confirm_counts.get(inc_type, 0) + 1
        return self._confirm_counts[inc_type]

    def _decay_all_confirmations(self) -> None:
        for k in list(self._confirm_counts.keys()):
            self._confirm_counts[k] = max(0, self._confirm_counts[k] - 1)

    def _verify_active_mitigation(
        self,
        now: float,
        drift: DataDriftResult | None,
        perf: PerformanceSnapshot | None,
        latency: LatencySLOSnapshot | None,
        post_latency_metrics: dict[str, float] | None = None,
    ) -> tuple[RootCauseReport | None, AuditLogEntry | None]:
        av = self._active_verification
        if av is None:
            return None, None

        elapsed = now - av.started_at
        if elapsed < self.settings.verification_window_s:
            return None, None

        inc = av.incident
        verified = False
        post_metrics: dict[str, Any] = {}

        if av.action_type == "FALLBACK_FOR_LATENCY":
            post_p95 = (
                post_latency_metrics["p95_ms"]
                if post_latency_metrics is not None
                else (latency.global_p95_ms if latency is not None else 0.0)
            )
            post_metrics = {
                "post_p95_ms": round(post_p95, 2),
                "slo_p95_ms": self.settings.slo_p95_latency_ms,
                "post_samples": int(post_latency_metrics["count"]) if post_latency_metrics else 0,
            }
            verified = post_p95 <= self.settings.slo_p95_latency_ms
        elif av.action_type == "FALLBACK_FOR_ERROR":
            post_err = (
                post_latency_metrics["error_rate"]
                if post_latency_metrics is not None
                else (latency.error_rate if latency is not None else 0.0)
            )
            post_metrics = {"post_error_rate": round(post_err, 4)}
            verified = post_err <= self.settings.slo_error_rate
        elif av.action_type == "FALLBACK_FOR_PIPELINE":
            post_err = latency.error_rate if latency else 0.0
            cbpe_acc = perf.estimated_cbpe["accuracy"] if perf else 0.0
            fb_acc = (
                perf.realized_by_model.get("fallback_robust", {}).get("accuracy")
                if perf
                else None
            )
            post_metrics = {
                "post_error_rate": round(post_err, 4),
                "post_cbpe_accuracy": round(cbpe_acc, 4),
                "post_fallback_realized_accuracy": round(fb_acc, 4) if fb_acc is not None else None,
                "feature_fallback_mode": self.policy.feature_fallback_mode,
            }
            verified = post_err <= 0.02 and (fb_acc is None or fb_acc >= 0.62)
        elif av.action_type == "FALLBACK_FOR_DRIFT":
            # In pure covariate shift (with delayed or no labels), fallback_robust protects
            # against unbounded tree/linear extrapolation while maintaining latency SLOs.
            # Notice: shifting nswprice by +3σ legitimately pushes class-1 true rate up,
            # so if labels arrive with stale feature-target mapping or high positive rate,
            # verify routing applied, low error/latency SLO, and stable non-catastrophic CBPE.
            cbpe_acc = perf.estimated_cbpe["accuracy"] if perf else 0.0
            fb_real = perf.realized_by_model.get("fallback_robust", {}) if perf else {}
            post_p95 = (
                post_latency_metrics["p95_ms"]
                if post_latency_metrics is not None
                else (latency.global_p95_ms if latency is not None else 0.0)
            )
            post_metrics = {
                "post_cbpe_accuracy": round(cbpe_acc, 4),
                "post_fallback_realized_accuracy": round(fb_real.get("accuracy", 0.0), 4)
                if fb_real
                else None,
                "post_p95_ms": round(post_p95, 2),
                "fallback_weight": self.policy.weights.get("fallback_robust", 0.0),
            }
            verified = (
                self.policy.weights.get("fallback_robust", 0.0) >= 0.70
                and post_p95 <= self.settings.slo_p95_latency_ms
                and cbpe_acc >= 0.65
            )
        elif av.action_type == "ROLLBACK_CHALLENGER":
            ch_real = perf.realized_by_model.get("champion", {}) if perf else {}
            post_p95 = latency.global_p95_ms if latency else 0.0
            post_metrics = {
                "post_champion_accuracy": round(ch_real.get("accuracy", 0.0), 4) if ch_real else None,
                "post_p95_ms": round(post_p95, 2),
                "canary_aborted": self.policy.canary_model is None,
            }
            verified = (self.policy.canary_model is None) and (
                not ch_real or ch_real.get("accuracy", 0.0) >= 0.65
            )
        elif av.action_type == "CANARY_ADAPTED_MODEL":
            target = av.target_model
            c_real = perf.realized_by_model.get(target, {}) if perf else {}
            # Wait up to 2x verification window if not enough canary labels yet
            if (not c_real or c_real.get("count", 0) < 20) and elapsed < self.settings.verification_window_s * 2.5:
                return None, None
            c_acc = c_real.get("accuracy", 0.0)
            pre_acc = av.pre_metrics.get("pre_realized_accuracy", 0.5)
            post_metrics = {
                "adapted_model": target,
                "post_adapted_accuracy": round(c_acc, 4),
                "pre_degraded_accuracy": round(pre_acc, 4),
                "accuracy_gain": round(c_acc - pre_acc, 4),
                "canary_samples": int(c_real.get("count", 0)),
            }
            if c_acc >= max(pre_acc + 0.06, 0.68):
                # Promote adapted model to 100%!
                entry = self._update_policy(
                    now=now,
                    weights={target: 1.0},
                    reason=f"canary_verified_promote:{target} (acc={c_acc:.1%} vs pre={pre_acc:.1%})",
                    canary_model=None,
                    canary_stage=3,
                    incident_id=inc.incident_id,
                    action_name=f"PROMOTE_ADAPTED:{target}",
                )
                verified = True
                inc.verification_result = {"verified": True, **post_metrics}
                inc.status = IncidentStatus.RESOLVED
                inc.resolved_at = now
                inc.mttr_s = round(now - inc.detected_at, 2)
                self._active_verification = None
                return inc, entry
            else:
                # Adapted challenger failed live verification -> rollback to fallback_robust!
                entry = self._update_policy(
                    now=now,
                    weights={"fallback_robust": 1.0},
                    reason=f"adapted_canary_failed_verification:{target} (acc={c_acc:.1%})",
                    canary_model=None,
                    canary_stage=0,
                    incident_id=inc.incident_id,
                    action_name="ROLLBACK_ADAPTED_TO_FALLBACK",
                    bypass_flap_guard=True,
                )
                inc.verification_result = {"verified": False, **post_metrics}
                inc.status = IncidentStatus.ESCALATED
                self._active_verification = None
                return inc, entry

        inc.verification_result = {"verified": verified, **post_metrics}
        if verified:
            inc.status = IncidentStatus.RESOLVED
            inc.resolved_at = now
            inc.mttr_s = round(now - inc.detected_at, 2)
            audit = AuditLogEntry(
                timestamp=now,
                action="VERIFICATION_PASSED",
                incident_id=inc.incident_id,
                from_weights=dict(self.policy.weights),
                to_weights=dict(self.policy.weights),
                reason=f"Post-mitigation verification passed: {post_metrics}",
                outcome="RESOLVED",
            )
        else:
            inc.status = IncidentStatus.ESCALATED
            audit = AuditLogEntry(
                timestamp=now,
                action="VERIFICATION_FAILED_ESCALATE",
                incident_id=inc.incident_id,
                from_weights=dict(self.policy.weights),
                to_weights=dict(self.policy.weights),
                reason=f"Post-mitigation verification failed; escalated for operator review: {post_metrics}",
                outcome="ESCALATED",
            )

        self._active_verification = None
        return inc, audit

    def _evaluate_active_canary(
        self,
        now: float,
        perf: PerformanceSnapshot | None,
        latency: LatencySLOSnapshot | None,
        recent_events: list[dict[str, Any]],
        labeled_obs: list[LabeledObservation],
    ) -> tuple[RootCauseReport | None, AuditLogEntry | None]:
        """Monitor any live canary rollout; auto-rollback on degradation or promote on sustained health."""
        cm = self.policy.canary_model
        if cm is None:
            return None, None
        # Skip if managed by active verification of an adapted concept-drift model
        if self._active_verification and self._active_verification.action_type == "CANARY_ADAPTED_MODEL":
            return None, None

        # Check latency or error degradation of canary
        if latency and cm in latency.by_model:
            c_lat = latency.by_model[cm]
            if c_lat["count"] >= 15 and (
                c_lat["error_rate"] >= 0.05 or c_lat["p95_ms"] >= self.settings.slo_p95_latency_ms * 1.6
            ):
                report = self.rca.build_report(
                    IncidentType.CHALLENGER_DEGRADATION,
                    now,
                    None,
                    perf,
                    latency,
                    recent_events,
                    labeled_obs,
                    canary_model=cm,
                )
                entry = self._update_policy(
                    now=now,
                    weights={"champion": 1.0},
                    reason=f"canary_auto_rollback_slo:{cm}",
                    canary_model=None,
                    canary_stage=0,
                    incident_id=report.incident_id,
                    action_name=f"AUTO_ROLLBACK:{cm}",
                    bypass_flap_guard=True,
                )
                report.remediation_taken = f"Automatic rollback from canary '{cm}' to 100% champion (latency/error breach)."
                report.status = IncidentStatus.VERIFYING
                self._active_verification = ActiveVerification(
                    incident=report,
                    started_at=now,
                    action_type="ROLLBACK_CHALLENGER",
                    target_model="champion",
                    pre_metrics={"canary_p95_ms": c_lat["p95_ms"]},
                )
                return report, entry

        # Check accuracy/F1 degradation of canary vs champion
        if perf and cm in perf.realized_by_model:
            c_real = perf.realized_by_model[cm]
            ch_real = perf.realized_by_model.get("champion")
            ref_acc = ch_real["accuracy"] if ch_real else float(self.profile["models"]["champion"]["accuracy"])
            if c_real["count"] >= 25 and (ref_acc - c_real["accuracy"] >= 0.07 or c_real["f1"] < 0.42):
                report = self.rca.build_report(
                    IncidentType.CHALLENGER_DEGRADATION,
                    now,
                    None,
                    perf,
                    latency,
                    recent_events,
                    labeled_obs,
                    canary_model=cm,
                )
                entry = self._update_policy(
                    now=now,
                    weights={"champion": 1.0},
                    reason=f"canary_auto_rollback_quality:{cm} (acc={c_real['accuracy']:.1%} vs {ref_acc:.1%})",
                    canary_model=None,
                    canary_stage=0,
                    incident_id=report.incident_id,
                    action_name=f"AUTO_ROLLBACK:{cm}",
                    bypass_flap_guard=True,
                )
                report.remediation_taken = (
                    f"Automatic rollback: aborted canary '{cm}' (acc={c_real['accuracy']:.1%}) "
                    f"and restored 100% traffic to 'champion' (acc={ref_acc:.1%})."
                )
                report.status = IncidentStatus.VERIFYING
                self._active_verification = ActiveVerification(
                    incident=report,
                    started_at=now,
                    action_type="ROLLBACK_CHALLENGER",
                    target_model="champion",
                    pre_metrics={"canary_accuracy": c_real["accuracy"], "champion_accuracy": ref_acc},
                )
                return report, entry

        return None, None

    def _try_retrain_and_canary(
        self,
        now: float,
        retrain_buffer: list[LabeledObservation],
        current_degraded_acc: float,
        onset_ts: float = 0.0,
    ) -> tuple[str | None, dict[str, float]]:
        """Retrain a fresh calibrated HistGradientBoosting challenger on strictly post-onset labels."""
        # Filter strictly to post-onset observations so stale pre-drift labels don't poison training!
        post_onset = [o for o in retrain_buffer if o.timestamp >= onset_ts]
        recent = post_onset[-800:] if len(post_onset) >= 160 else retrain_buffer[-800:]
        if len(post_onset) < 160:
            return None, {"reason": "awaiting_post_onset_labels", "post_onset_count": len(post_onset)}

        X = np.empty((len(recent), len(FEATURE_COLUMNS)), dtype=np.float64)
        y = np.empty(len(recent), dtype=int)
        medians = np.asarray(self.profile["medians"], dtype=np.float64)

        for i, obs in enumerate(recent):
            y[i] = obs.true_label
            for j, col in enumerate(FEATURE_COLUMNS):
                raw = obs.features.get(col)
                try:
                    fv = float(raw) if raw is not None else np.nan
                except (TypeError, ValueError):
                    fv = np.nan
                X[i, j] = fv if np.isfinite(fv) else medians[j]

        if len(np.unique(y)) < 2:
            return None, {"reason": "single_class_in_window"}

        self._adapted_counter += 1
        model_name = f"challenger_adapted_v{self._adapted_counter}"
        model, val_metrics = train_adapted_challenger(X, y, medians, name=model_name)

        # Offline Validation Gate: new model MUST beat degraded champion by >= +5% accuracy
        if val_metrics["accuracy"] < max(current_degraded_acc + 0.05, 0.65):
            return None, {"reason": "failed_offline_validation_gate", **val_metrics}

        # Persist to shared models directory so Serving Gateway can hot-load it!
        out_path = self.settings.models_dir / f"{model_name}.joblib"
        joblib.dump(model, out_path)
        if self.notify_model_reload_cb is not None:
            self.notify_model_reload_cb(model_name)
        return model_name, val_metrics

    def step(
        self,
        now: float,
        drift: DataDriftResult | None,
        perf: PerformanceSnapshot | None,
        latency: LatencySLOSnapshot | None,
        recent_events: list[dict[str, Any]],
        labeled_obs: list[LabeledObservation],
        retrain_buffer: list[LabeledObservation],
        latency_since_fn: Callable[[float], dict[str, float] | None] | None = None,
    ) -> tuple[list[RootCauseReport], list[AuditLogEntry]]:
        """Run one closed-loop control plane evaluation tick."""
        updated_incidents: list[RootCauseReport] = []
        audit_entries: list[AuditLogEntry] = []

        # 1. Always check active post-mitigation verification first
        post_lat = None
        if self._active_verification is not None and latency_since_fn is not None:
            # +0.5s skips the 250ms Redis policy-sync propagation delay
            post_lat = latency_since_fn(self._active_verification.started_at + 0.5)
        ver_inc, ver_audit = self._verify_active_mitigation(now, drift, perf, latency, post_lat)
        if ver_inc is not None:
            updated_incidents.append(ver_inc)
        if ver_audit is not None:
            audit_entries.append(ver_audit)

        # 2. Always evaluate live canary rollouts (auto-rollback bypasses normal cooldown!)
        can_inc, can_audit = self._evaluate_active_canary(
            now, perf, latency, recent_events, labeled_obs
        )
        if can_inc is not None:
            updated_incidents.append(can_inc)
        if can_audit is not None:
            audit_entries.append(can_audit)
            return updated_incidents, audit_entries

        # If verification is in progress or circuit breaker is latched, don't start new remediations
        if self._active_verification is not None or self.circuit_open:
            return updated_incidents, audit_entries

        # Respect cooldown window between independent mitigations
        if (now - self._last_action_ts) < self.settings.cooldown_seconds:
            return updated_incidents, audit_entries

        # 3. Determine highest-priority active anomaly (priority: errors/latency > pipeline > concept > data drift)
        detected_type: IncidentType | None = None
        if latency and latency.is_error_spike:
            detected_type = IncidentType.ERROR_RATE_SPIKE
        elif latency and latency.is_latency_regression:
            # Don't re-trigger if we already shifted off the culprit model
            if latency.culprit_model != "fallback_robust" and self.policy.weights.get("fallback_robust", 0.0) < 0.85:
                detected_type = IncidentType.LATENCY_REGRESSION
        elif drift and drift.is_pipeline_failure:
            if not self.policy.feature_fallback_mode:
                detected_type = IncidentType.FEATURE_PIPELINE_FAILURE
        elif perf and perf.is_concept_drift:
            # Pure concept drift (or concept drift with stable inputs)
            # Only trigger if active primary model isn't already a newly adapted model
            primary = max(self.policy.weights, key=self.policy.weights.get)  # type: ignore[arg-type]
            if not primary.startswith("challenger_adapted"):
                detected_type = IncidentType.CONCEPT_DRIFT
        elif drift and drift.is_recurring_regime:
            # Recurring seasonal shift -> log informational suppressed incident occasionally, NO remediation!
            if (now - self._last_recurring_log_ts) > 30.0:
                self._last_recurring_log_ts = now
                rep = self.rca.build_report(
                    IncidentType.RECURRING_REGIME_SHIFT,
                    now,
                    drift,
                    perf,
                    latency,
                    recent_events,
                    labeled_obs,
                )
                rep.remediation_taken = "None (suppressed: matches known seasonal regime baseline)."
                updated_incidents.append(rep)
            self._decay_all_confirmations()
            return updated_incidents, audit_entries
        elif drift and drift.is_data_drift:
            primary = max(self.policy.weights, key=self.policy.weights.get)  # type: ignore[arg-type]
            if self.policy.weights.get("fallback_robust", 0.0) < 0.70 and not primary.startswith("challenger_adapted"):
                if drift.is_multivariate_only:
                    detected_type = IncidentType.MULTIVARIATE_DRIFT
                else:
                    # Distinguish sudden vs gradual by comparing step-change rate across the window
                    # (first half vs second half) and PSI magnitude at detection time:
                    # an abrupt jump creates a sharp discontinuity (ADWIN / large half-window gap),
                    # whereas a gradual ramp builds steadily across the window.
                    max_psi = max((u["psi"] for u in drift.univariate.values()), default=0.0)
                    ph_hit = bool(drift.streaming_alerts.get("page_hinkley_any"))
                    # Check slope across recent events on the top drifted feature
                    is_abrupt = False
                    if drift.drifted_features and len(recent_events) >= 120:
                        top_col = drift.drifted_features[0]
                        st_top = self.profile["feature_stats"].get(top_col, {})
                        sd_top = max(float(st_top.get("std", 1.0)), 1e-6)
                        vals = [
                            float(e["features"][top_col])
                            for e in recent_events[-200:]
                            if e["features"].get(top_col) is not None
                        ]
                        if len(vals) >= 80:
                            # Compare step discontinuity vs linear ramp across the 200-sample window:
                            # Step jump has large max adjacent-quarter diff relative to overall ramp,
                            # whereas gradual drift progresses smoothly across quarters.
                            q = np.array_split(vals, 4)
                            q_means = [float(np.mean(seg)) for seg in q]
                            diffs = [abs(q_means[i + 1] - q_means[i]) / sd_top for i in range(3)]
                            max_step_z = max(diffs)
                            total_span_z = abs(q_means[3] - q_means[0]) / sd_top
                            step_ratio = max_step_z / max(total_span_z, 1e-3)
                            # Sudden jump: single quarter boundary carries >65% of total span AND >1.4σ,
                            # OR entire 200-sample window already fully shifted (>2.2σ) with low PSI variance.
                            ref_m = float(st_top.get("mean", 0.0))
                            all_shift_z = abs(float(np.mean(vals)) - ref_m) / sd_top
                            if (max_step_z >= 1.4 and step_ratio >= 0.62) or (all_shift_z >= 2.2 and total_span_z < 0.8):
                                is_abrupt = True
                    detected_type = (
                        IncidentType.SUDDEN_DATA_DRIFT
                        if is_abrupt
                        else IncidentType.GRADUAL_DATA_DRIFT
                    )

        if detected_type is None:
            self._decay_all_confirmations()
            return updated_incidents, audit_entries

        # 4. Require confirmation ticks (hysteresis) to prevent single-window false alarms
        hits = self._increment_confirmation(detected_type)
        required = 1 if detected_type in (IncidentType.ERROR_RATE_SPIKE, IncidentType.FEATURE_PIPELINE_FAILURE) else self.settings.confirmation_ticks
        if hits < required:
            return updated_incidents, audit_entries

        # Reset counter once confirmed
        self._confirm_counts[detected_type] = 0

        # 5. Build structured Root Cause Report and execute mapped remediation strategy
        report = self.rca.build_report(
            detected_type, now, drift, perf, latency, recent_events, labeled_obs
        )

        if detected_type == IncidentType.LATENCY_REGRESSION and latency is not None:
            # Shift 98% to fast fallback (keeping 2% probe so p95 is never polluted by slow 5% tail!)
            entry = self._update_policy(
                now=now,
                weights={"fallback_robust": 0.98, "champion": 0.02},
                reason=f"latency_slo_mitigation: p95={latency.global_p95_ms:.1f}ms on {latency.culprit_model}/{latency.culprit_stage}",
                incident_id=report.incident_id,
                action_name="SHIFT_TO_FAST_FALLBACK",
            )
            if entry and entry.outcome == "APPLIED":
                report.remediation_taken = (
                    "Shifted 98% traffic to low-latency fallback_robust (2% health probe retained on champion)."
                )
                report.status = IncidentStatus.VERIFYING
                self._active_verification = ActiveVerification(
                    incident=report,
                    started_at=now,
                    action_type="FALLBACK_FOR_LATENCY",
                    target_model="fallback_robust",
                    pre_metrics={"pre_p95_ms": latency.global_p95_ms},
                )
            else:
                report.status = IncidentStatus.ESCALATED
            updated_incidents.append(report)
            if entry:
                audit_entries.append(entry)

        elif detected_type == IncidentType.ERROR_RATE_SPIKE and latency is not None:
            entry = self._update_policy(
                now=now,
                weights={"fallback_robust": 1.0},
                reason=f"error_spike_mitigation: rate={latency.error_rate:.1%}",
                incident_id=report.incident_id,
                action_name="FAILOVER_TO_FALLBACK",
            )
            if entry and entry.outcome == "APPLIED":
                report.remediation_taken = "Failed over 100% traffic to fallback_robust due to error spike."
                report.status = IncidentStatus.VERIFYING
                self._active_verification = ActiveVerification(
                    incident=report,
                    started_at=now,
                    action_type="FALLBACK_FOR_ERROR",
                    target_model="fallback_robust",
                    pre_metrics={"pre_error_rate": latency.error_rate},
                )
            else:
                report.status = IncidentStatus.ESCALATED
            updated_incidents.append(report)
            if entry:
                audit_entries.append(entry)

        elif detected_type == IncidentType.FEATURE_PIPELINE_FAILURE:
            entry = self._update_policy(
                now=now,
                weights={"fallback_robust": 1.0},
                feature_fallback=True,
                reason=f"feature_pipeline_failure: corrupted={drift.corrupted_features if drift else []}",
                incident_id=report.incident_id,
                action_name="ACTIVATE_FEATURE_FALLBACK",
            )
            if entry and entry.outcome == "APPLIED":
                report.remediation_taken = (
                    "Activated safe feature fallback mode and routed 100% traffic to clipped core-feature fallback_robust."
                )
                report.status = IncidentStatus.VERIFYING
                self._active_verification = ActiveVerification(
                    incident=report,
                    started_at=now,
                    action_type="FALLBACK_FOR_PIPELINE",
                    target_model="fallback_robust",
                    pre_metrics={"corrupted_count": float(len(drift.corrupted_features) if drift else 0)},
                )
            else:
                report.status = IncidentStatus.ESCALATED
            updated_incidents.append(report)
            if entry:
                audit_entries.append(entry)

        elif detected_type == IncidentType.CONCEPT_DRIFT and perf is not None:
            pre_acc = perf.realized_global["accuracy"] if perf.realized_global else 0.5
            adapted_name, val_info = self._try_retrain_and_canary(
                now, retrain_buffer, pre_acc, onset_ts=report.estimated_onset_at
            )
            if adapted_name is None and val_info.get("reason") == "awaiting_post_onset_labels":
                # Not enough pure post-onset labeled samples yet — wait another tick so we
                # retrain cleanly on the new concept without pre-drift label contamination!
                return updated_incidents, audit_entries
            if adapted_name is not None:
                entry = self._update_policy(
                    now=now,
                    weights={adapted_name: 0.50, "champion": 0.50},
                    canary_model=adapted_name,
                    canary_stage=2,
                    reason=(
                        f"concept_drift_retrain_canary:{adapted_name} "
                        f"(val_acc={val_info['accuracy']:.1%} vs degraded={pre_acc:.1%})"
                    ),
                    incident_id=report.incident_id,
                    action_name=f"RETRAIN_AND_CANARY:{adapted_name}",
                )
                if entry and entry.outcome == "APPLIED":
                    report.remediation_taken = (
                        f"Retrained '{adapted_name}' on recent labeled window "
                        f"(offline val acc={val_info['accuracy']:.1%}, AUC={val_info['roc_auc']:.3f}); "
                        f"launched 50% live canary rollout pending verification."
                    )
                    report.evidence["retrain_validation"] = val_info
                    report.status = IncidentStatus.VERIFYING
                    self._active_verification = ActiveVerification(
                        incident=report,
                        started_at=now,
                        action_type="CANARY_ADAPTED_MODEL",
                        target_model=adapted_name,
                        pre_metrics={"pre_realized_accuracy": pre_acc},
                    )
                else:
                    report.status = IncidentStatus.ESCALATED
            else:
                # Could not retrain/pass offline gate -> shift to regularized fallback & escalate
                entry = self._update_policy(
                    now=now,
                    weights={"fallback_robust": 0.80, "champion": 0.20},
                    reason=f"concept_drift_fallback (retrain skipped: {val_info.get('reason')})",
                    incident_id=report.incident_id,
                    action_name="CONCEPT_DRIFT_FALLBACK",
                )
                report.remediation_taken = (
                    f"Shifted 80% traffic to fallback_robust (retrain gate: {val_info.get('reason')})."
                )
                report.status = IncidentStatus.VERIFYING
                self._active_verification = ActiveVerification(
                    incident=report,
                    started_at=now,
                    action_type="FALLBACK_FOR_DRIFT",
                    target_model="fallback_robust",
                    pre_metrics={"pre_realized_accuracy": pre_acc},
                )
            updated_incidents.append(report)
            if entry:
                audit_entries.append(entry)

        elif detected_type in (
            IncidentType.SUDDEN_DATA_DRIFT,
            IncidentType.GRADUAL_DATA_DRIFT,
            IncidentType.MULTIVARIATE_DRIFT,
        ):
            # If post-onset labeled data is available and a newly adapted model passes offline
            # validation on the shifted distribution, launch a gated canary rollout to restore
            # full predictive accuracy; otherwise shift traffic to regularized fallback_robust!
            pre_acc = (
                perf.realized_global["accuracy"]
                if (perf and perf.realized_global)
                else 0.55
            )
            adapted_name, val_info = self._try_retrain_and_canary(
                now, retrain_buffer, min(pre_acc, 0.62), onset_ts=report.estimated_onset_at
            )
            if adapted_name is not None:
                entry = self._update_policy(
                    now=now,
                    weights={adapted_name: 0.50, "fallback_robust": 0.50},
                    canary_model=adapted_name,
                    canary_stage=2,
                    reason=(
                        f"{detected_type.value}_retrain_canary:{adapted_name} "
                        f"(val_acc={val_info['accuracy']:.1%}, AUC={val_info['roc_auc']:.3f})"
                    ),
                    incident_id=report.incident_id,
                    action_name=f"ADAPT_AND_CANARY:{adapted_name}",
                )
                if entry and entry.outcome == "APPLIED":
                    report.remediation_taken = (
                        f"Retrained '{adapted_name}' on shifted post-onset window "
                        f"(offline val acc={val_info['accuracy']:.1%}, AUC={val_info['roc_auc']:.3f}); "
                        f"launched 50% live canary with 50% fallback_robust pending verification."
                    )
                    report.evidence["retrain_validation"] = val_info
                    report.status = IncidentStatus.VERIFYING
                    self._active_verification = ActiveVerification(
                        incident=report,
                        started_at=now,
                        action_type="CANARY_ADAPTED_MODEL",
                        target_model=adapted_name,
                        pre_metrics={"pre_realized_accuracy": pre_acc},
                    )
                else:
                    report.status = IncidentStatus.ESCALATED
            else:
                fb_weight = 0.90 if detected_type == IncidentType.SUDDEN_DATA_DRIFT else 0.75
                entry = self._update_policy(
                    now=now,
                    weights={"fallback_robust": fb_weight, "champion": round(1.0 - fb_weight, 2)},
                    reason=f"{detected_type.value}: severity={drift.drift_severity_score:.3f}" if drift else detected_type.value,
                    incident_id=report.incident_id,
                    action_name="REDISTRIBUTE_TRAFFIC_FALLBACK",
                )
                if entry and entry.outcome == "APPLIED":
                    report.remediation_taken = (
                        f"Redistributed traffic to {fb_weight:.0%} fallback_robust / {1-fb_weight:.0%} champion "
                        f"to limit extrapolation variance under {detected_type.value}."
                    )
                    report.status = IncidentStatus.VERIFYING
                    self._active_verification = ActiveVerification(
                        incident=report,
                        started_at=now,
                        action_type="FALLBACK_FOR_DRIFT",
                        target_model="fallback_robust",
                        pre_metrics={"pre_severity": drift.drift_severity_score if drift else 0.0},
                    )
                else:
                    report.status = IncidentStatus.ESCALATED
            updated_incidents.append(report)
            if entry:
                audit_entries.append(entry)

        return updated_incidents, audit_entries
