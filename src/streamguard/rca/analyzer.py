"""Automated Root-Cause Analysis (RCA) with changepoint onset estimation, feature/segment/component attribution."""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np

from streamguard.common.config import CONTINUOUS_FEATURES, FEATURE_COLUMNS
from streamguard.common.schemas import (
    ComponentAttribution,
    FeatureAttribution,
    IncidentStatus,
    IncidentType,
    RootCauseReport,
    SegmentAttribution,
    Severity,
)
from streamguard.detectors.data_drift import DataDriftResult
from streamguard.detectors.latency import STAGES, LatencySLOSnapshot
from streamguard.detectors.performance import LabeledObservation, PerformanceSnapshot
from streamguard.models.dataset import day_to_segment, period_to_regime


def estimate_changepoint_timestamp(
    timestamps: list[float], values: np.ndarray, min_segment: int = 15
) -> float:
    """Binary-segmentation / CUSUM mean-shift changepoint estimator.

    Finds index k maximizing |sum(x[:k] - mean(x))| (standard Pettitt/CUSUM onset estimator)
    to estimate WHEN the shift actually began rather than when the detector crossed threshold.
    """
    n = len(values)
    if n < 2 * min_segment or len(timestamps) != n:
        return timestamps[0] if timestamps else 0.0
    finite = np.where(np.isfinite(values), values, np.nanmedian(values) if np.any(np.isfinite(values)) else 0.0)
    centered = finite - np.mean(finite)
    cusum = np.abs(np.cumsum(centered))
    # Restrict search away from boundaries
    valid = cusum[min_segment : n - min_segment]
    if len(valid) == 0:
        return timestamps[0]
    best_k = int(np.argmax(valid)) + min_segment
    return float(timestamps[best_k])


def _slice_segments_by_error(
    labeled_obs: list[LabeledObservation], baseline_acc: float
) -> list[SegmentAttribution]:
    """Subgroup discovery: identify operational segments with disproportionate accuracy drop."""
    if len(labeled_obs) < 30:
        return []

    total_errors = sum(1 for o in labeled_obs if o.prediction != o.true_label)
    attributions: list[SegmentAttribution] = []

    for seg_col, extractor in (
        ("period_regime", lambda o: period_to_regime(float(o.features.get("period", 0.5) or 0.5))),
        ("day_type", lambda o: day_to_segment(int(o.features.get("day", 1) or 1))),
        ("model_version", lambda o: o.model_version),
    ):
        buckets: dict[str, list[LabeledObservation]] = {}
        for o in labeled_obs:
            buckets.setdefault(extractor(o), []).append(o)

        for val, group in buckets.items():
            if len(group) < 10:
                continue
            acc = float(np.mean([1.0 if o.prediction == o.true_label else 0.0 for o in group]))
            errs = sum(1 for o in group if o.prediction != o.true_label)
            delta = acc - baseline_acc
            attributions.append(
                SegmentAttribution(
                    segment_column=seg_col,
                    segment_value=val,
                    sample_count=len(group),
                    metric_name="accuracy",
                    segment_value_metric=round(acc, 4),
                    baseline_metric=round(baseline_acc, 4),
                    delta=round(delta, 4),
                    share_of_anomalies=round(errs / max(total_errors, 1), 4),
                )
            )

    # Sort worst accuracy delta first
    attributions.sort(key=lambda s: s.delta)
    return attributions[:5]


def _slice_segments_by_drift(
    recent_events: list[dict[str, Any]], target_feature: str, ref_mean: float, ref_std: float
) -> list[SegmentAttribution]:
    """Identify which segments exhibit the strongest feature shift or corruption."""
    if len(recent_events) < 30:
        return []
    attributions: list[SegmentAttribution] = []
    for seg_col, extractor in (
        ("period_regime", lambda e: period_to_regime(float(e["features"].get("period") or 0.5))),
        ("day_type", lambda e: day_to_segment(int(e["features"].get("day") or 1))),
    ):
        buckets: dict[str, list[float]] = {}
        for ev in recent_events:
            v = ev["features"].get(target_feature)
            try:
                fv = float(v) if v is not None else np.nan
            except (TypeError, ValueError):
                fv = np.nan
            buckets.setdefault(extractor(ev), []).append(fv)

        for val, vals in buckets.items():
            if len(vals) < 15:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            finite = arr[np.isfinite(arr)]
            null_frac = float(np.mean(~np.isfinite(arr)))
            if null_frac > 0.05:
                attributions.append(
                    SegmentAttribution(
                        segment_column=seg_col,
                        segment_value=val,
                        sample_count=len(vals),
                        metric_name=f"{target_feature}_null_rate",
                        segment_value_metric=round(null_frac, 4),
                        baseline_metric=0.0,
                        delta=round(null_frac, 4),
                        share_of_anomalies=round(float(np.sum(~np.isfinite(arr))) / max(len(recent_events), 1), 4),
                    )
                )
            elif len(finite) >= 10:
                z_shift = float((np.mean(finite) - ref_mean) / max(ref_std, 1e-6))
                attributions.append(
                    SegmentAttribution(
                        segment_column=seg_col,
                        segment_value=val,
                        sample_count=len(vals),
                        metric_name=f"{target_feature}_mean_z",
                        segment_value_metric=round(z_shift, 3),
                        baseline_metric=0.0,
                        delta=round(z_shift, 3),
                        share_of_anomalies=round(len(vals) / max(len(recent_events), 1), 4),
                    )
                )

    attributions.sort(key=lambda s: abs(s.delta), reverse=True)
    return attributions[:4]


class RootCauseAnalyzer:
    """Produces structured, evidence-backed RCA reports for all detected ML incidents."""

    def __init__(self, profile: dict[str, Any], baseline_stage_p95: dict[str, float]) -> None:
        self.profile = profile
        self.baseline_stage_p95 = baseline_stage_p95
        self.importance = profile["feature_importance"]
        self.baseline_acc = float(profile["models"]["champion"]["accuracy"])

    def build_report(
        self,
        incident_type: IncidentType,
        detected_at: float,
        drift: DataDriftResult | None,
        perf: PerformanceSnapshot | None,
        latency: LatencySLOSnapshot | None,
        recent_events: list[dict[str, Any]],
        labeled_obs: list[LabeledObservation],
        canary_model: str | None = None,
    ) -> RootCauseReport:
        incident_id = f"INC-{uuid.uuid4().hex[:8].upper()}"
        features_attr: list[FeatureAttribution] = []
        segments_attr: list[SegmentAttribution] = []
        components_attr: list[ComponentAttribution] = []
        evidence: dict[str, Any] = {}
        impact: dict[str, Any] = {}
        severity = Severity.MEDIUM
        onset_ts = detected_at
        what_changed = ""
        recommended_action = ""

        # 1. Feature attributions (for drift / pipeline failure)
        if drift is not None:
            for col in FEATURE_COLUMNS:
                uni = drift.univariate.get(col, {})
                qual = drift.quality.get(col, {})
                imp = float(self.importance.get(col, 0.05))
                if incident_type == IncidentType.FEATURE_PIPELINE_FAILURE:
                    corrupt_score = max(
                        qual.get("null_rate", 0.0),
                        qual.get("oor_rate", 0.0),
                        qual.get("stuck_rate", 0.0),
                    )
                    if corrupt_score > 0.02:
                        features_attr.append(
                            FeatureAttribution(
                                feature=col,
                                drift_score=round(corrupt_score, 4),
                                metric="corruption_rate",
                                model_importance=round(imp, 4),
                                impact_score=round(corrupt_score * max(imp, 0.1), 4),
                                null_rate=round(qual.get("null_rate", 0.0), 4),
                                oor_rate=round(qual.get("oor_rate", 0.0), 4),
                                stuck_rate=round(qual.get("stuck_rate", 0.0), 4),
                                detail=f"null={qual.get('null_rate', 0):.1%}, oor={qual.get('oor_rate', 0):.1%}, stuck={qual.get('stuck_rate', 0):.1%}",
                            )
                        )
                else:
                    psi = float(uni.get("psi", 0.0))
                    w1 = float(uni.get("wasserstein_norm", 0.0))
                    if psi > 0.12 or w1 > 0.20:
                        features_attr.append(
                            FeatureAttribution(
                                feature=col,
                                drift_score=round(psi, 4),
                                metric="psi",
                                model_importance=round(imp, 4),
                                impact_score=round(psi * max(imp, 0.05), 4),
                                detail=f"PSI={psi:.3f}, W1/IQR={w1:.3f}, z={uni.get('mean_shift_z', 0):+.2f}, q_fdr={uni.get('p_value_fdr', 1):.2e}",
                            )
                        )
            features_attr.sort(key=lambda f: f.impact_score, reverse=True)

        # 2. Incident-specific attribution, onset estimation, impact, and recommendation
        if incident_type == IncidentType.FEATURE_PIPELINE_FAILURE and drift is not None:
            top_f = features_attr[0].feature if features_attr else (drift.corrupted_features[0] if drift.corrupted_features else "unknown")
            # Estimate onset from null/OOR indicator stream
            ts_list = [float(e["timestamp"]) for e in recent_events]
            if ts_list and top_f in self.profile["feature_stats"]:
                st = self.profile["feature_stats"][top_f]
                lo = min(st["min"] - 2 * st["iqr"], st["mean"] - 5 * st["std"])
                hi = max(st["max"] + 2 * st["iqr"], st["mean"] + 5 * st["std"])
                bad_ind = np.array(
                    [
                        1.0
                        if (
                            e["features"].get(top_f) is None
                            or not np.isfinite(float(e["features"].get(top_f)))
                            or float(e["features"].get(top_f)) < lo
                            or float(e["features"].get(top_f)) > hi
                        )
                        else 0.0
                        for e in recent_events
                    ]
                )
                onset_ts = estimate_changepoint_timestamp(ts_list, bad_ind)
                segments_attr = _slice_segments_by_drift(recent_events, top_f, st["mean"], st["std"])

            severity = Severity.CRITICAL
            what_changed = (
                f"Feature pipeline corruption detected on {', '.join(drift.corrupted_features)}: "
                f"elevated null/NaN, out-of-range, or frozen sensor values."
            )
            components_attr.append(
                ComponentAttribution(
                    component="feature_ingestion_pipeline",
                    metric_name="corrupted_feature_count",
                    current_value=float(len(drift.corrupted_features)),
                    baseline_value=0.0,
                    delta_pct=100.0,
                    detail=f"Corrupted features: {', '.join(drift.corrupted_features)}",
                )
            )
            impact = {
                "corrupted_features": drift.corrupted_features,
                "max_corruption_rate": round(max((f.drift_score for f in features_attr), default=0.0), 4),
                "estimated_cbpe_accuracy": round(perf.estimated_cbpe["accuracy"], 4) if perf else None,
            }
            evidence = {"quality": {k: drift.quality[k] for k in drift.corrupted_features}}
            recommended_action = (
                "Activate safe feature fallback mode and shift 100% traffic to fallback_robust "
                "(clipped core-feature model) until upstream feature pipeline recovers."
            )

        elif incident_type in (
            IncidentType.SUDDEN_DATA_DRIFT,
            IncidentType.GRADUAL_DATA_DRIFT,
            IncidentType.MULTIVARIATE_DRIFT,
        ) and drift is not None:
            top_f = features_attr[0].feature if features_attr else CONTINUOUS_FEATURES[1]
            ts_list = [float(e["timestamp"]) for e in recent_events]
            if ts_list and top_f in self.profile["feature_stats"]:
                st = self.profile["feature_stats"][top_f]
                vals = np.array(
                    [
                        float(e["features"].get(top_f))
                        if e["features"].get(top_f) is not None and np.isfinite(float(e["features"].get(top_f)))
                        else st["median"]
                        for e in recent_events
                    ]
                )
                onset_ts = estimate_changepoint_timestamp(ts_list, vals)
                segments_attr = _slice_segments_by_drift(recent_events, top_f, st["mean"], st["std"])

            max_psi = max((f.drift_score for f in features_attr), default=0.0)
            pca_z = drift.multivariate.get("pca_recon_z", 0.0)
            severity = Severity.HIGH if (max_psi > 0.6 or pca_z > 2.0) else Severity.MEDIUM
            if incident_type == IncidentType.MULTIVARIATE_DRIFT:
                what_changed = (
                    f"Multivariate joint-distribution shift detected (PCA recon z={pca_z:+.2f}, "
                    f"MMD z={drift.multivariate.get('mmd_z', 0):+.2f}) while individual marginals remained mostly stable."
                )
            elif incident_type == IncidentType.GRADUAL_DATA_DRIFT:
                what_changed = (
                    f"Gradual covariate drift detected across {', '.join(drift.drifted_features or [top_f])} "
                    f"(max PSI={max_psi:.3f}, Page-Hinkley/long-window trend confirmed)."
                )
            else:
                what_changed = (
                    f"Abrupt distribution shift detected on {', '.join(drift.drifted_features or [top_f])} "
                    f"(max PSI={max_psi:.3f}, PCA recon z={pca_z:+.2f})."
                )

            cbpe_acc = perf.estimated_cbpe["accuracy"] if perf else self.baseline_acc
            impact = {
                "drifted_feature_count": len(drift.drifted_features),
                "max_psi": round(max_psi, 4),
                "pca_recon_z": round(pca_z, 3),
                "mmd_z": round(drift.multivariate.get("mmd_z", 0.0), 3),
                "estimated_cbpe_accuracy": round(cbpe_acc, 4),
                "estimated_accuracy_delta": round(cbpe_acc - self.baseline_acc, 4),
            }
            evidence = {
                "multivariate": drift.multivariate,
                "streaming_alerts": drift.streaming_alerts,
                "regime_info": drift.regime_info,
            }
            recommended_action = (
                "Redistribute traffic toward regularized fallback_robust (or retrain adapted challenger "
                "if recent labeled window is available) and verify post-shift accuracy."
            )

        elif incident_type == IncidentType.RECURRING_REGIME_SHIFT and drift is not None:
            severity = Severity.INFO
            reg = drift.regime_info.get("dominant_regime", "unknown")
            what_changed = (
                f"Recurring operational regime shift detected (dominant regime='{reg}', "
                f"share={drift.regime_info.get('dominant_share', 0):.0%}). Within-regime max PSI="
                f"{drift.regime_info.get('regime_max_psi', 0):.3f} is normal."
            )
            impact = {"dominant_regime": reg, "action_required": False}
            evidence = {"regime_info": drift.regime_info}
            recommended_action = "Suppress remediation (known seasonal/diurnal regime; no model rollback needed)."

        elif incident_type == IncidentType.CONCEPT_DRIFT and perf is not None:
            ts_list = [o.timestamp for o in labeled_obs]
            errs = np.array([1.0 if o.prediction != o.true_label else 0.0 for o in labeled_obs])
            if ts_list:
                onset_ts = estimate_changepoint_timestamp(ts_list, errs)
            segments_attr = _slice_segments_by_error(labeled_obs, self.baseline_acc)
            real_acc = perf.realized_global["accuracy"] if perf.realized_global else 0.0
            cbpe_acc = perf.estimated_cbpe["accuracy"]
            gap = perf.estimation_gap_accuracy or 0.0
            severity = Severity.CRITICAL if (self.baseline_acc - real_acc) >= 0.20 else Severity.HIGH
            what_changed = (
                f"Concept drift detected via delayed ground-truth labels: realized accuracy fell to "
                f"{real_acc:.1%} (baseline {self.baseline_acc:.1%}) while label-free CBPE estimated "
                f"{cbpe_acc:.1%} (estimation gap {gap:+.1%}), indicating P(Y|X) shift with stable inputs."
            )
            components_attr.append(
                ComponentAttribution(
                    component="model_decision_boundary",
                    metric_name="realized_accuracy",
                    current_value=round(real_acc, 4),
                    baseline_value=round(self.baseline_acc, 4),
                    delta_pct=round((real_acc - self.baseline_acc) / max(self.baseline_acc, 1e-6) * 100.0, 2),
                    detail=f"ADWIN={perf.concept_drift_adwin}, PageHinkley={perf.concept_drift_ph}, mean_label_delay={perf.mean_label_delay_s:.1f}s",
                )
            )
            impact = {
                "realized_accuracy": round(real_acc, 4),
                "baseline_accuracy": round(self.baseline_acc, 4),
                "accuracy_drop": round(self.baseline_acc - real_acc, 4),
                "cbpe_estimated_accuracy": round(cbpe_acc, 4),
                "estimation_gap": round(gap, 4),
                "labeled_samples": perf.labeled_count_window,
            }
            evidence = {
                "adwin_triggered": perf.concept_drift_adwin,
                "page_hinkley_triggered": perf.concept_drift_ph,
                "realized_by_model": perf.realized_by_model,
                "input_drift_detected": drift.is_data_drift if drift else False,
            }
            recommended_action = (
                "Retrain adapted HistGradientBoosting challenger on recent labeled sliding window, "
                "validate on held-out slice, and execute gated canary rollout (25% -> 60% -> 100%)."
            )

        elif incident_type == IncidentType.LATENCY_REGRESSION and latency is not None:
            culprit_model = latency.culprit_model or "unknown"
            culprit_stage = latency.culprit_stage or "total_ms"
            m_lat = latency.by_model.get(culprit_model, {})
            stage_cur = latency.by_model_stage_p95.get(culprit_model, {}).get(culprit_stage, latency.global_p95_ms)
            stage_base = self.baseline_stage_p95.get(culprit_stage, 1.0)

            # Estimate onset from latency series
            ts_list = [float(e["timestamp"]) for e in recent_events]
            lat_vals = np.array([float(e.get("stage_latencies_ms", {}).get("total_ms", 0.0)) for e in recent_events])
            if ts_list:
                onset_ts = estimate_changepoint_timestamp(ts_list, lat_vals)

            severity = Severity.CRITICAL if latency.global_p95_ms >= 30.0 else Severity.HIGH
            what_changed = (
                f"Inference latency SLO regression: global p95 reached {latency.global_p95_ms:.1f}ms "
                f"(fast burn rate {latency.fast_burn_rate:.1f}x). Root cause localized to model='{culprit_model}', "
                f"stage='{culprit_stage}' ({stage_cur:.1f}ms vs {stage_base:.2f}ms baseline)."
            )
            components_attr.append(
                ComponentAttribution(
                    component=f"model:{culprit_model}/{culprit_stage}",
                    metric_name="p95_latency_ms",
                    current_value=round(stage_cur, 2),
                    baseline_value=round(stage_base, 2),
                    delta_pct=round((stage_cur - stage_base) / max(stage_base, 0.05) * 100.0, 1),
                    detail=f"Model p95={m_lat.get('p95_ms', 0):.1f}ms, p99={m_lat.get('p99_ms', 0):.1f}ms",
                )
            )
            for st in STAGES[:-1]:
                if st == culprit_stage:
                    continue
                v = latency.by_model_stage_p95.get(culprit_model, {}).get(st, 0.0)
                b = self.baseline_stage_p95.get(st, 0.2)
                if v > b * 2.0 and v > 2.0:
                    components_attr.append(
                        ComponentAttribution(
                            component=f"model:{culprit_model}/{st}",
                            metric_name="p95_latency_ms",
                            current_value=round(v, 2),
                            baseline_value=round(b, 2),
                            delta_pct=round((v - b) / max(b, 0.05) * 100.0, 1),
                        )
                    )
            impact = {
                "global_p95_ms": round(latency.global_p95_ms, 2),
                "global_p99_ms": round(latency.global_p99_ms, 2),
                "fast_burn_rate": round(latency.fast_burn_rate, 2),
                "slow_burn_rate": round(latency.slow_burn_rate, 2),
                "culprit_model": culprit_model,
                "culprit_stage": culprit_stage,
            }
            evidence = {
                "by_model": latency.by_model,
                "by_stage_p95": latency.by_stage_p95,
            }
            recommended_action = (
                f"Shift production traffic away from '{culprit_model}' to fast 'fallback_robust' "
                f"(retaining 5% health probe traffic) until p95 latency returns below SLO."
            )

        elif incident_type == IncidentType.CHALLENGER_DEGRADATION and perf is not None:
            cm = canary_model or "challenger"
            c_real = perf.realized_by_model.get(cm, {})
            ch_real = perf.realized_by_model.get("champion", {})
            c_acc = c_real.get("accuracy", 0.0)
            ch_acc = ch_real.get("accuracy", self.baseline_acc)
            segments_attr = _slice_segments_by_error(labeled_obs, self.baseline_acc)
            severity = Severity.HIGH
            what_changed = (
                f"Canary challenger '{cm}' significantly underperformed champion: "
                f"accuracy={c_acc:.1%} vs champion {ch_acc:.1%} (F1={c_real.get('f1', 0):.3f} vs {ch_real.get('f1', 0):.3f})."
            )
            components_attr.append(
                ComponentAttribution(
                    component=f"canary:{cm}",
                    metric_name="accuracy",
                    current_value=round(c_acc, 4),
                    baseline_value=round(ch_acc, 4),
                    delta_pct=round((c_acc - ch_acc) / max(ch_acc, 1e-6) * 100.0, 2),
                    detail=f"Canary samples={int(c_real.get('count', 0))}, Brier={c_real.get('brier', 0):.3f}",
                )
            )
            impact = {
                "canary_model": cm,
                "canary_accuracy": round(c_acc, 4),
                "champion_accuracy": round(ch_acc, 4),
                "accuracy_delta": round(c_acc - ch_acc, 4),
            }
            evidence = {"realized_by_model": perf.realized_by_model}
            recommended_action = f"Immediately abort canary rollout of '{cm}' and roll back 100% traffic to 'champion'."

        elif incident_type == IncidentType.ERROR_RATE_SPIKE and latency is not None:
            cm = latency.culprit_model or "champion"
            severity = Severity.CRITICAL
            what_changed = (
                f"Inference error rate spiked to {latency.error_rate:.1%} (SLO <= 1.0%) on model='{cm}'."
            )
            components_attr.append(
                ComponentAttribution(
                    component=f"model:{cm}",
                    metric_name="error_rate",
                    current_value=round(latency.error_rate, 4),
                    baseline_value=0.0,
                    delta_pct=100.0,
                )
            )
            impact = {"error_rate": round(latency.error_rate, 4), "culprit_model": cm}
            evidence = {"by_model": latency.by_model}
            recommended_action = f"Reroute 100% traffic away from '{cm}' to 'fallback_robust'."

        detection_delay = max(0.0, detected_at - onset_ts)
        return RootCauseReport(
            incident_id=incident_id,
            incident_type=incident_type,
            severity=severity,
            status=IncidentStatus.SUPPRESSED if incident_type == IncidentType.RECURRING_REGIME_SHIFT else IncidentStatus.OPEN,
            detected_at=detected_at,
            estimated_onset_at=onset_ts,
            detection_delay_s=round(detection_delay, 2),
            what_changed=what_changed,
            responsible_features=features_attr[:5],
            responsible_segments=segments_attr,
            responsible_components=components_attr,
            impact_summary=impact,
            evidence=evidence,
            recommended_action=recommended_action,
        )
