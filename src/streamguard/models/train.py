"""Train production models and compute reference statistical profiles on ELEC2."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from streamguard.common.config import (
    CATEGORICAL_FEATURES,
    CONTINUOUS_FEATURES,
    CORE_FALLBACK_FEATURES,
    FEATURE_COLUMNS,
    Settings,
)
from streamguard.models.dataset import (
    extract_feature_matrix,
    get_elec2_splits,
    period_to_regime,
)
from streamguard.models.wrapper import CalibratedModel


def _fit_isotonic(raw_probs: np.ndarray, y_true: np.ndarray) -> IsotonicRegression:
    iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
    iso.fit(raw_probs, y_true)
    return iso


def _compute_atc_threshold(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Compute Average Thresholded Confidence (ATC, Garg et al. ICLR 2022) threshold.

    Finds threshold t minimizing |mean(conf > t) - empirical_accuracy| on calibration set
    (robust to isotonic step-function ties).
    """
    preds = (probs >= 0.5).astype(int)
    target_acc = float(np.mean(preds == y_true))
    conf = np.maximum(probs, 1.0 - probs)
    candidates = np.unique(np.concatenate(([0.5], conf, [1.0])))
    best_t = 0.5
    best_err = 2.0
    for c in candidates:
        est = float(np.mean(conf > c))
        err = abs(est - target_acc)
        if err < best_err:
            best_err = err
            best_t = float(c)
    return best_t


def _compute_metrics(probs: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.5,
        "brier": float(brier_score_loss(y_true, probs)),
        "mean_entropy": float(
            np.mean(
                -(probs * np.log(np.clip(probs, 1e-7, 1.0)) + (1 - probs) * np.log(np.clip(1 - probs, 1e-7, 1.0)))
            )
        ),
        "positive_rate": float(np.mean(preds)),
    }


def _feature_stats(values: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    quantiles = np.quantile(values, np.linspace(0.0, 1.0, n_bins + 1))
    # Deduplicate bin edges to keep strictly monotonic edges for PSI
    edges = np.unique(quantiles)
    if len(edges) < 3:
        edges = np.linspace(float(np.min(values)) - 1e-6, float(np.max(values)) + 1e-6, n_bins + 1)
    counts, _ = np.histogram(values, bins=edges)
    props = (counts + 1e-4) / (len(values) + 1e-4 * len(counts))
    q25, q75 = np.quantile(values, [0.25, 0.75])
    return {
        "mean": float(np.mean(values)),
        "std": float(max(np.std(values), 1e-6)),
        "median": float(np.median(values)),
        "iqr": float(max(q75 - q25, 1e-6)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "p01": float(np.quantile(values, 0.01)),
        "p99": float(np.quantile(values, 0.99)),
        "bin_edges": [float(x) for x in edges],
        "bin_props": [float(x) for x in props],
    }


def train_adapted_challenger(
    X_recent: np.ndarray,
    y_recent: np.ndarray,
    medians: np.ndarray,
    name: str = "challenger_adapted",
) -> tuple[CalibratedModel, dict[str, float]]:
    """Retrain a fresh calibrated HistGradientBoosting model on a recent labeled window.

    Strictly splits the recent labeled buffer chronologically (75% train, 25% calibration/val)
    to prevent overfitting and validate before any canary promotion.
    """
    n = len(y_recent)
    split = int(n * 0.75)
    X_tr, y_tr = X_recent[:split], y_recent[:split]
    X_va, y_va = X_recent[split:], y_recent[split:]

    base = HistGradientBoostingClassifier(
        max_iter=120,
        max_depth=5,
        learning_rate=0.08,
        min_samples_leaf=15,
        l2_regularization=1.0,
        random_state=42,
    )
    base.fit(X_tr, y_tr)
    raw_val = base.predict_proba(X_va)[:, 1]
    cal = _fit_isotonic(raw_val, y_va) if len(np.unique(y_va)) > 1 else None

    model = CalibratedModel(
        name=name,
        estimator=base,
        calibrator=cal,
        feature_names=FEATURE_COLUMNS,
        medians=medians,
        metadata={"trained_at": time.time(), "train_samples": int(len(y_tr)), "val_samples": int(len(y_va))},
    )
    val_probs = model.predict_proba_array(X_va)
    metrics = _compute_metrics(val_probs, y_va)
    return model, metrics


def train_all_models(settings: Settings | None = None, force: bool = False) -> dict[str, Any]:
    """Train champion, fallback_robust, and challenger_bad models + build reference profile."""
    settings = settings or Settings()
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    profile_path = settings.models_dir / "reference_profile.json"

    if not force and profile_path.exists() and (settings.models_dir / "champion.joblib").exists():
        return json.loads(profile_path.read_text())

    t0 = time.perf_counter()
    splits = get_elec2_splits(settings)
    train_df, cal_df = splits.train, splits.calibration

    X_train = extract_feature_matrix(train_df, FEATURE_COLUMNS)
    y_train = train_df["target"].to_numpy(dtype=int)
    X_cal = extract_feature_matrix(cal_df, FEATURE_COLUMNS)
    y_cal = cal_df["target"].to_numpy(dtype=int)

    medians_full = np.median(X_train, axis=0)
    p01_full = np.quantile(X_train, 0.01, axis=0)
    p99_full = np.quantile(X_train, 0.99, axis=0)

    # 1. Champion: Calibrated HistGradientBoostingClassifier (LightGBM-style histogram GBDT)
    champ_base = HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=6,
        learning_rate=0.06,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=42,
    )
    champ_base.fit(X_train, y_train)
    champ_raw_cal = champ_base.predict_proba(X_cal)[:, 1]
    champ_cal = _fit_isotonic(champ_raw_cal, y_cal)

    champion = CalibratedModel(
        name="champion",
        estimator=champ_base,
        calibrator=champ_cal,
        feature_names=FEATURE_COLUMNS,
        medians=medians_full,
        clip_low=None,  # champion receives raw features (sensitive to extreme pipeline corruption)
        clip_high=None,
        metadata={"algorithm": "HistGradientBoosting+Isotonic", "n_features": len(FEATURE_COLUMNS)},
    )
    champ_probs_cal = champion.predict_proba_array(X_cal)
    champ_metrics = _compute_metrics(champ_probs_cal, y_cal)
    champ_atc = _compute_atc_threshold(champ_probs_cal, y_cal)

    # Permutation importance on calibration set for RCA feature attribution
    perm = permutation_importance(
        champ_base, X_cal, y_cal, n_repeats=5, random_state=42, scoring="roc_auc"
    )
    raw_imp = np.maximum(perm.importances_mean, 0.0)
    imp_sum = float(np.sum(raw_imp)) or 1.0
    feature_importance = {
        col: float(raw_imp[i] / imp_sum) for i, col in enumerate(FEATURE_COLUMNS)
    }

    # 2. Fallback Robust: Fast clipped regularized linear model on core features (immune to VIC/transfer failures)
    X_train_core = extract_feature_matrix(train_df, CORE_FALLBACK_FEATURES)
    X_cal_core = extract_feature_matrix(cal_df, CORE_FALLBACK_FEATURES)
    medians_core = np.median(X_train_core, axis=0)
    p01_core = np.quantile(X_train_core, 0.01, axis=0)
    p99_core = np.quantile(X_train_core, 0.99, axis=0)

    fallback_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            ("clf", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )
    fallback_pipe.fit(np.clip(X_train_core, p01_core, p99_core), y_train)
    fb_raw_cal = fallback_pipe.predict_proba(np.clip(X_cal_core, p01_core, p99_core))[:, 1]
    fb_cal = _fit_isotonic(fb_raw_cal, y_cal)

    fallback_robust = CalibratedModel(
        name="fallback_robust",
        estimator=fallback_pipe,
        calibrator=fb_cal,
        feature_names=CORE_FALLBACK_FEATURES,
        medians=medians_core,
        clip_low=p01_core,
        clip_high=p99_core,
        metadata={"algorithm": "ClippedRobustLogReg+Isotonic", "n_features": len(CORE_FALLBACK_FEATURES)},
    )
    fb_probs_cal = fallback_robust.predict_proba_array(X_cal_core)
    fb_metrics = _compute_metrics(fb_probs_cal, y_cal)

    # 3. Challenger Bad: genuinely misconfigured/undertrained model (trained on noisy labels + shallow stump)
    # Used for chaos scenario #7 (underperforming challenger requiring automatic rollback).
    rng = np.random.default_rng(1337)
    flip_mask = rng.random(len(y_train)) < 0.35
    y_noisy = np.where(flip_mask, 1 - y_train, y_train)
    bad_base = DecisionTreeClassifier(max_depth=2, random_state=1337)
    bad_base.fit(X_train[:, [0, 6]], y_noisy)  # trained only on period & day with noisy targets
    # Wrap in a tiny adapter expecting full features and slicing [0, 6]
    bad_pipe = Pipeline(steps=[("clf", DecisionTreeClassifier(max_depth=2, random_state=1337))])
    # Zero out predictive features during training to simulate a broken feature-mapping deployment bug
    X_train_broken = X_train.copy()
    X_train_broken[:, 1:6] = rng.normal(0.5, 0.25, size=(len(X_train), 5))
    bad_pipe.fit(X_train_broken, y_noisy)
    challenger_bad = CalibratedModel(
        name="challenger_bad",
        estimator=bad_pipe,
        calibrator=None,
        feature_names=FEATURE_COLUMNS,
        medians=medians_full,
        metadata={"algorithm": "StaleMisconfiguredTree", "note": "Trained with corrupted feature mapping"},
    )
    bad_probs_cal = challenger_bad.predict_proba_array(X_cal)
    bad_metrics = _compute_metrics(bad_probs_cal, y_cal)

    # Save models
    joblib.dump(champion, settings.models_dir / "champion.joblib")
    joblib.dump(fallback_robust, settings.models_dir / "fallback_robust.joblib")
    joblib.dump(challenger_bad, settings.models_dir / "challenger_bad.joblib")

    # 4. Fit Multivariate PCA Reconstruction Error model on calibration continuous features
    cont_idx = [FEATURE_COLUMNS.index(c) for c in CONTINUOUS_FEATURES]
    X_cal_cont = X_cal[:, cont_idx]
    pca_scaler = StandardScaler().fit(X_cal_cont)
    X_cal_scaled = pca_scaler.transform(X_cal_cont)
    pca = PCA(n_components=3, random_state=42).fit(X_cal_scaled)
    X_cal_recon = pca.inverse_transform(pca.transform(X_cal_scaled))
    ref_recon_err = np.sqrt(np.mean((X_cal_scaled - X_cal_recon) ** 2, axis=1))
    joblib.dump({"scaler": pca_scaler, "pca": pca}, settings.models_dir / "pca_drift.joblib")

    # 5. Build Reference Profile (overall + regime-stratified for recurring shift awareness)
    ref_features: dict[str, Any] = {}
    for col in CONTINUOUS_FEATURES:
        idx = FEATURE_COLUMNS.index(col)
        ref_features[col] = _feature_stats(X_cal[:, idx])

    for col in CATEGORICAL_FEATURES:
        idx = FEATURE_COLUMNS.index(col)
        vals = X_cal[:, idx].astype(int)
        counts = {str(k): int(np.sum(vals == k)) for k in range(1, 8)}
        total = max(len(vals), 1)
        ref_features[col] = {
            "categories": list(counts.keys()),
            "props": {k: (v + 1e-4) / (total + 7e-4) for k, v in counts.items()},
        }

    # Stratified regime profiles (off_peak, daytime, evening_peak)
    regimes = np.array([period_to_regime(p) for p in cal_df["period"].to_numpy()])
    regime_profiles: dict[str, dict[str, Any]] = {}
    for reg in ("off_peak", "daytime", "evening_peak"):
        mask = regimes == reg
        if np.sum(mask) < 50:
            continue
        reg_feats: dict[str, Any] = {}
        for col in CONTINUOUS_FEATURES:
            idx = FEATURE_COLUMNS.index(col)
            reg_feats[col] = _feature_stats(X_cal[mask, idx])
        regime_profiles[reg] = {
            "n_samples": int(np.sum(mask)),
            "features": reg_feats,
            "accuracy": float(accuracy_score(y_cal[mask], (champ_probs_cal[mask] >= 0.5).astype(int))),
        }

    # Save subsample arrays for exact two-sample KS, Wasserstein, MMD, and Domain Classifier
    rng_ref = np.random.default_rng(42)
    sample_idx = rng_ref.choice(len(X_cal), size=min(2000, len(X_cal)), replace=False)
    np.savez_compressed(
        settings.models_dir / "reference_arrays.npz",
        X_ref=X_cal[sample_idx],
        X_ref_cont=X_cal_cont[sample_idx],
        y_ref=y_cal[sample_idx],
        probs_ref=champ_probs_cal[sample_idx],
        recon_err_ref=ref_recon_err[sample_idx],
        regimes_ref=regimes[sample_idx],
    )

    profile: dict[str, Any] = {
        "dataset": "OpenML ELEC2 (ID 151)",
        "trained_at": time.time(),
        "train_time_s": round(time.perf_counter() - t0, 3),
        "splits": {
            "train": len(train_df),
            "calibration": len(cal_df),
            "stream": len(splits.stream),
        },
        "feature_columns": list(FEATURE_COLUMNS),
        "continuous_features": list(CONTINUOUS_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "feature_importance": feature_importance,
        "feature_stats": ref_features,
        "regime_profiles": regime_profiles,
        "pca_recon_error": {
            "mean": float(np.mean(ref_recon_err)),
            "std": float(max(np.std(ref_recon_err), 1e-6)),
            "median": float(np.median(ref_recon_err)),
            "iqr": float(max(np.quantile(ref_recon_err, 0.75) - np.quantile(ref_recon_err, 0.25), 1e-6)),
            "p95": float(np.quantile(ref_recon_err, 0.95)),
            "p99": float(np.quantile(ref_recon_err, 0.99)),
        },
        "models": {
            "champion": {**champ_metrics, "atc_threshold": champ_atc},
            "fallback_robust": fb_metrics,
            "challenger_bad": bad_metrics,
        },
        "medians": [float(x) for x in medians_full],
        "p01": [float(x) for x in p01_full],
        "p99": [float(x) for x in p99_full],
    }

    profile_path.write_text(json.dumps(profile, indent=2))
    return profile


if __name__ == "__main__":
    summary = train_all_models(force=True)
    print(json.dumps({"train_time_s": summary["train_time_s"], "splits": summary["splits"], "models": summary["models"], "feature_importance": summary["feature_importance"]}, indent=2))
