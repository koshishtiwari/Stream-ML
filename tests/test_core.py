"""Unit and component tests for StreamGuard detectors, estimators, RCA, and remediation safeguards."""

from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pytest

from streamguard.common.config import FEATURE_COLUMNS, Settings
from streamguard.common.schemas import IncidentStatus, IncidentType, RoutingPolicy
from streamguard.detectors.data_drift import (
    DataDriftDetector,
    bh_fdr_adjust,
    compute_psi,
    compute_rbf_mmd2,
)
from streamguard.detectors.latency import LatencySLOMonitor
from streamguard.detectors.performance import PerformanceMonitor, estimate_atc, estimate_cbpe
from streamguard.models.dataset import get_elec2_splits
from streamguard.models.train import train_all_models
from streamguard.rca.analyzer import RootCauseAnalyzer, estimate_changepoint_timestamp
from streamguard.remediation.controller import RemediationController


@pytest.fixture(scope="module")
def artifacts():
    settings = Settings()
    profile = train_all_models(settings, force=False)
    ref_npz = np.load(settings.models_dir / "reference_arrays.npz", allow_pickle=True)
    pca_bundle = joblib.load(settings.models_dir / "pca_drift.joblib")
    splits = get_elec2_splits(settings)
    return settings, profile, ref_npz, pca_bundle, splits


def test_bh_fdr_monotonicity():
    raw = [0.001, 0.04, 0.03, 0.50]
    adj = bh_fdr_adjust(raw)
    assert len(adj) == 4
    assert adj[0] <= adj[2] <= adj[1] <= adj[3]
    assert all(0.0 <= p <= 1.0 for p in adj)


def test_cbpe_and_atc_calibration(artifacts):
    settings, profile, ref_npz, _, _ = artifacts
    probs = ref_npz["probs_ref"]
    y = ref_npz["y_ref"]
    cbpe = estimate_cbpe(probs)
    real_acc = float(np.mean((probs >= 0.5) == y))
    # On calibrated in-distribution data, CBPE accuracy should be within 3% of realized accuracy
    assert abs(cbpe["accuracy"] - real_acc) < 0.03
    atc_acc = estimate_atc(probs, profile["models"]["champion"]["atc_threshold"])
    assert abs(atc_acc - real_acc) < 0.04


def test_univariate_and_multivariate_drift_detection(artifacts):
    _, profile, ref_npz, pca_bundle, splits = artifacts
    det = DataDriftDetector(
        profile=profile,
        X_ref=ref_npz["X_ref"],
        X_ref_cont=ref_npz["X_ref_cont"],
        recon_err_ref=ref_npz["recon_err_ref"],
        pca_bundle=pca_bundle,
    )
    clean_rows = splits.stream[list(FEATURE_COLUMNS)].iloc[:250].to_dict(orient="records")
    res_clean = det.evaluate_window(clean_rows, timestamp=1000.0)
    assert not res_clean.is_pipeline_failure
    assert not res_clean.is_data_drift

    # Inject sudden univariate shift
    shifted = [dict(r, nswprice=float(r["nswprice"]) + 0.15) for r in clean_rows]
    res_shift = det.evaluate_window(shifted, timestamp=1005.0)
    assert res_shift.is_data_drift
    assert "nswprice" in res_shift.drifted_features

    # Inject pure pipeline failure (NaNs + OOR)
    corrupted = [dict(r, vicdemand=None if i % 3 == 0 else r["vicdemand"], vicprice=50.0 if i % 4 == 0 else r["vicprice"]) for i, r in enumerate(clean_rows)]
    res_pipe = det.evaluate_window(corrupted, timestamp=1010.0)
    assert res_pipe.is_pipeline_failure
    assert "vicdemand" in res_pipe.corrupted_features
    assert "vicprice" in res_pipe.corrupted_features


def test_multivariate_correlation_only_shift_detected(artifacts):
    """Permuting one correlated column preserves marginals exactly, yet multivariate PCA/MMD catches it."""
    _, profile, ref_npz, pca_bundle, splits = artifacts
    det = DataDriftDetector(
        profile=profile,
        X_ref=ref_npz["X_ref"],
        X_ref_cont=ref_npz["X_ref_cont"],
        recon_err_ref=ref_npz["recon_err_ref"],
        pca_bundle=pca_bundle,
    )
    df_sub = splits.stream[list(FEATURE_COLUMNS)].iloc[:300].copy()
    rng = np.random.default_rng(7)
    # Break joint correlation while preserving exact marginal distributions!
    df_sub["vicdemand"] = rng.permutation(df_sub["vicdemand"].to_numpy())
    df_sub["nswdemand"] = rng.permutation(df_sub["nswdemand"].to_numpy())
    df_sub["transfer"] = rng.permutation(df_sub["transfer"].to_numpy())
    res = det.evaluate_window(df_sub.to_dict(orient="records"), timestamp=1020.0)
    assert len(res.drifted_features) == 0  # Marginals identical!
    assert res.multivariate["pca_recon_z"] > 0.8 or res.multivariate["mmd_z"] > 4.0


def test_changepoint_onset_estimator():
    ts = [float(i) for i in range(100)]
    vals = np.concatenate([np.zeros(40), np.full(60, 5.0)])
    est = estimate_changepoint_timestamp(ts, vals)
    assert 37.0 <= est <= 43.0


def test_latency_slo_stage_attribution():
    mon = LatencySLOMonitor(slo_p95_ms=15.0)
    now = 1000.0
    # 50 requests with 35ms bottleneck in feature_prep_ms on champion
    for i in range(50):
        mon.record({
            "timestamp": now - 5.0 + i * 0.1,
            "model_version": "champion",
            "is_error": False,
            "stage_latencies_ms": {
                "validation_ms": 0.1,
                "feature_prep_ms": 35.0,
                "inference_ms": 0.8,
                "telemetry_enqueue_ms": 0.1,
                "total_ms": 36.0,
            },
        })
    snap = mon.evaluate(now)
    assert snap.is_latency_regression
    assert snap.culprit_model == "champion"
    assert snap.culprit_stage == "feature_prep_ms"


def test_oscillation_circuit_breaker_safeguard(artifacts):
    settings, profile, _, _, _ = artifacts
    # Low transition threshold to verify oscillation guard trips cleanly
    strict_settings = Settings(max_transitions_per_window=2, flap_window_s=60.0)
    rca = RootCauseAnalyzer(profile, {"total_ms": 2.0})
    applied: list[RoutingPolicy] = []
    ctrl = RemediationController(strict_settings, profile, rca, apply_routing_cb=applied.append)

    now = time.time()
    e1 = ctrl._update_policy(now, {"fallback_robust": 1.0}, "t1")
    e2 = ctrl._update_policy(now + 1.0, {"champion": 1.0}, "t2")
    e3 = ctrl._update_policy(now + 2.0, {"fallback_robust": 1.0}, "t3")
    assert e1 is not None and e1.outcome == "APPLIED"
    assert e2 is not None and e2.outcome == "APPLIED"
    assert e3 is not None and e3.outcome == "BLOCKED"
    assert ctrl.circuit_open is True
