"""Real-time univariate, multivariate, quality, streaming, and regime-aware data drift detectors."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from river import drift as river_drift
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from streamguard.common.config import CATEGORICAL_FEATURES, CONTINUOUS_FEATURES, FEATURE_COLUMNS
from streamguard.models.dataset import period_to_regime


def bh_fdr_adjust(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjustment for multiple hypothesis testing."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_idx = order[rank_idx]
        rank = rank_idx + 1
        val = min(prev, p_values[orig_idx] * m / rank)
        adjusted[orig_idx] = float(np.clip(val, 0.0, 1.0))
        prev = adjusted[orig_idx]
    return [float(x) for x in adjusted]


def compute_psi(values: np.ndarray, bin_edges: list[float], ref_props: list[float]) -> float:
    """Population Stability Index against precomputed reference quantile bins."""
    if len(values) < 10:
        return 0.0
    edges = np.asarray(bin_edges, dtype=np.float64)
    # Extend outer edges so out-of-range values fall into extreme bins rather than disappearing
    edges_ext = edges.copy()
    edges_ext[0] = -np.inf
    edges_ext[-1] = np.inf
    counts, _ = np.histogram(values, bins=edges_ext)
    curr_props = (counts + 1e-4) / (len(values) + 1e-4 * len(counts))
    ref_p = np.asarray(ref_props, dtype=np.float64)
    ref_p = np.clip(ref_p, 1e-6, 1.0)
    curr_props = np.clip(curr_props, 1e-6, 1.0)
    return float(np.sum((curr_props - ref_p) * np.log(curr_props / ref_p)))


def compute_categorical_drift(
    values: np.ndarray, ref_props_map: dict[str, float]
) -> dict[str, float]:
    """Chi-square, PSI, and Total Variation Distance for categorical features."""
    n = len(values)
    if n < 10:
        return {"psi": 0.0, "tvd": 0.0, "p_value": 1.0, "stat": 0.0}
    cats = list(ref_props_map.keys())
    ref_p = np.array([ref_props_map[c] for c in cats], dtype=np.float64)
    ref_p = ref_p / np.sum(ref_p)
    int_vals = np.round(values).astype(int)
    obs = np.array([int(np.sum(int_vals == int(c))) for c in cats], dtype=np.float64)
    curr_p = (obs + 1e-4) / (n + 1e-4 * len(cats))
    psi = float(np.sum((curr_p - ref_p) * np.log(np.clip(curr_p, 1e-6, 1.0) / np.clip(ref_p, 1e-6, 1.0))))
    tvd = float(0.5 * np.sum(np.abs(curr_p - ref_p)))
    exp = np.maximum(ref_p * n, 1e-6)
    stat, p_val = stats.chisquare(obs, f_exp=exp)
    return {"psi": psi, "tvd": tvd, "p_value": float(p_val), "stat": float(stat)}


def compute_rbf_mmd2(
    X_ref: np.ndarray, X_curr: np.ndarray, max_samples: int = 250, rng_seed: int = 42
) -> dict[str, float]:
    """Unbiased RBF-kernel Maximum Mean Discrepancy (MMD^2) with standardized z-score.

    Standardizes features using reference mean/std and uses the median pairwise distance
    heuristic for kernel bandwidth. Returns mmd2 and permutation-calibrated z-score.
    """
    rng = np.random.default_rng(rng_seed)
    if len(X_ref) > max_samples:
        X_ref = X_ref[rng.choice(len(X_ref), size=max_samples, replace=False)]
    if len(X_curr) > max_samples:
        X_curr = X_curr[rng.choice(len(X_curr), size=max_samples, replace=False)]

    mu = np.mean(X_ref, axis=0)
    sd = np.maximum(np.std(X_ref, axis=0), 1e-6)
    A = (X_ref - mu) / sd
    B = (X_curr - mu) / sd

    d_aa = cdist(A, A, "sqeuclidean")
    d_bb = cdist(B, B, "sqeuclidean")
    d_ab = cdist(A, B, "sqeuclidean")

    # Median heuristic on reference distances
    upper = d_aa[np.triu_indices_from(d_aa, k=1)]
    median_sq = float(np.median(upper)) if len(upper) > 0 else 1.0
    sigma2 = max(median_sq, 1e-3)

    K_aa = np.exp(-d_aa / (2.0 * sigma2))
    K_bb = np.exp(-d_bb / (2.0 * sigma2))
    K_ab = np.exp(-d_ab / (2.0 * sigma2))

    n = len(A)
    m = len(B)
    np.fill_diagonal(K_aa, 0.0)
    np.fill_diagonal(K_bb, 0.0)
    mmd2 = float(
        K_aa.sum() / (n * (n - 1)) + K_bb.sum() / (m * (m - 1)) - 2.0 * K_ab.sum() / (n * m)
    )
    # Analytical null variance for unbiased two-sample U-statistic MMD^2 under H0:
    # Var_H0(MMD^2) = 2 * (1/(n*(n-1)) + 1/(m*(m-1)) + 2/(n*m)) * E[K_c^2]
    K_all = np.block([[K_aa, K_ab], [K_ab.T, K_bb]])
    row_means = K_all.mean(axis=1, keepdims=True)
    K_c = K_all - row_means - row_means.T + K_all.mean()
    var_factor = 2.0 * (1.0 / (n * (n - 1)) + 1.0 / (m * (m - 1)) + 2.0 / (n * m))
    null_std = float(np.sqrt(max(var_factor * np.mean(K_c**2), 1e-12)))
    z_score = float(mmd2 / null_std)
    return {"mmd2": mmd2, "z_score": z_score}


def compute_domain_classifier_auc(
    X_ref: np.ndarray, X_curr: np.ndarray, max_samples: int = 400
) -> float:
    """Domain classifier (two-sample test via logistic regression + quadratic features) AUC.

    AUC near 0.5 indicates identical distributions; AUC > 0.65 indicates separable shift.
    Includes pairwise interaction terms so pure correlation shifts are separable too.
    """
    rng = np.random.default_rng(42)
    n = min(len(X_ref), len(X_curr), max_samples)
    if n < 30:
        return 0.5
    A = X_ref[rng.choice(len(X_ref), size=n, replace=False)]
    B = X_curr[rng.choice(len(X_curr), size=n, replace=False)]
    X = np.vstack([A, B])
    y = np.concatenate([np.zeros(n, dtype=int), np.ones(n, dtype=int)])

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    # Add pairwise products (captures covariance/correlation shifts)
    d = Xs.shape[1]
    interactions = [Xs[:, i] * Xs[:, j] for i in range(d) for j in range(i, d)]
    X_poly = np.hstack([Xs, np.column_stack(interactions)])

    clf = LogisticRegression(max_iter=200)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    scores = cross_val_score(clf, X_poly, y, cv=cv, scoring="roc_auc")
    return float(np.mean(scores))


@dataclass
class DataDriftResult:
    timestamp: float
    window_size: int
    univariate: dict[str, dict[str, float]]
    quality: dict[str, dict[str, float]]
    multivariate: dict[str, float]
    streaming_alerts: dict[str, bool]
    regime_info: dict[str, Any]
    drifted_features: list[str]
    corrupted_features: list[str]
    is_pipeline_failure: bool
    is_data_drift: bool
    is_multivariate_only: bool
    is_recurring_regime: bool
    drift_severity_score: float


@dataclass
class DataDriftDetector:
    """Production multi-signal data drift & feature pipeline integrity detector."""

    profile: dict[str, Any]
    X_ref: np.ndarray
    X_ref_cont: np.ndarray
    recon_err_ref: np.ndarray
    pca_bundle: dict[str, Any]
    # Streaming detectors (River ADWIN + PageHinkley) for online gradual & abrupt detection
    adwin_features: dict[str, river_drift.ADWIN] = field(default_factory=dict)
    ph_features: dict[str, river_drift.PageHinkley] = field(default_factory=dict)
    adwin_recon: river_drift.ADWIN = field(default_factory=lambda: river_drift.ADWIN(delta=0.002))
    ph_recon: river_drift.PageHinkley = field(
        default_factory=lambda: river_drift.PageHinkley(min_instances=80, delta=0.02, threshold=45.0)
    )
    _streaming_counts: int = 0
    _recent_adwin_hits: dict[str, int] = field(default_factory=dict)
    _recent_ph_hits: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for col in CONTINUOUS_FEATURES:
            self.adwin_features[col] = river_drift.ADWIN(delta=0.002)
            # Page-Hinkley operates on standardized feature z-scores
            self.ph_features[col] = river_drift.PageHinkley(
                min_instances=80, delta=0.02, threshold=45.0
            )
            self._recent_adwin_hits[col] = 0
            self._recent_ph_hits[col] = 0

    def reset_streaming(self) -> None:
        self.adwin_recon = river_drift.ADWIN(delta=0.002)
        self.ph_recon = river_drift.PageHinkley(min_instances=80, delta=0.02, threshold=45.0)
        self._streaming_counts = 0
        for col in CONTINUOUS_FEATURES:
            self.adwin_features[col] = river_drift.ADWIN(delta=0.002)
            self.ph_features[col] = river_drift.PageHinkley(
                min_instances=80, delta=0.02, threshold=45.0
            )
            self._recent_adwin_hits[col] = 0
            self._recent_ph_hits[col] = 0

    def update_streaming(self, raw_features: dict[str, Any]) -> None:
        """Update online River ADWIN and PageHinkley detectors with one incoming observation."""
        self._streaming_counts += 1
        fstats = self.profile["feature_stats"]
        cont_vals = np.empty(len(CONTINUOUS_FEATURES), dtype=np.float64)
        valid_all = True

        for i, col in enumerate(CONTINUOUS_FEATURES):
            v = raw_features.get(col)
            try:
                fv = float(v) if v is not None else np.nan
            except (TypeError, ValueError):
                fv = np.nan
            if not np.isfinite(fv):
                valid_all = False
                cont_vals[i] = fstats[col]["median"]
                continue
            cont_vals[i] = fv
            z = (fv - fstats[col]["mean"]) / max(fstats[col]["std"], 1e-6)
            # Clip extreme pipeline outliers so streaming drift doesn't confuse pipeline bugs with gradual drift
            z_clip = float(np.clip(z, -6.0, 6.0))
            self.adwin_features[col].update(z_clip)
            if self.adwin_features[col].drift_detected:
                self._recent_adwin_hits[col] += 1
            self.ph_features[col].update(z_clip)
            if self.ph_features[col].drift_detected:
                self._recent_ph_hits[col] += 1

        if valid_all:
            scaled = self.pca_bundle["scaler"].transform(cont_vals.reshape(1, -1))
            recon = self.pca_bundle["pca"].inverse_transform(self.pca_bundle["pca"].transform(scaled))
            err = float(np.sqrt(np.mean((scaled - recon) ** 2)))
            err_z = (err - self.profile["pca_recon_error"]["mean"]) / max(
                self.profile["pca_recon_error"]["std"], 1e-6
            )
            self.adwin_recon.update(float(np.clip(err_z, -6.0, 6.0)))
            self.ph_recon.update(float(np.clip(err_z, -6.0, 6.0)))

    def evaluate_window(
        self,
        raw_records: list[dict[str, Any]],
        timestamp: float,
        compute_mmd: bool = True,
    ) -> DataDriftResult:
        """Evaluate data quality, univariate drift, multivariate drift, and regime match on a window."""
        n = len(raw_records)
        fstats = self.profile["feature_stats"]
        quality: dict[str, dict[str, float]] = {}
        univariate: dict[str, dict[str, float]] = {}
        raw_pvals: list[float] = []
        pval_cols: list[str] = []
        corrupted_features: list[str] = []

        # Build clean matrix (medians filled for NaN) for multivariate checks
        X_curr = np.empty((n, len(FEATURE_COLUMNS)), dtype=np.float64)
        for j, col in enumerate(FEATURE_COLUMNS):
            col_raw = []
            null_count = 0
            for r in raw_records:
                v = r.get(col)
                if v is None:
                    null_count += 1
                    col_raw.append(np.nan)
                else:
                    try:
                        fv = float(v)
                        if not np.isfinite(fv):
                            null_count += 1
                            col_raw.append(np.nan)
                        else:
                            col_raw.append(fv)
                    except (TypeError, ValueError):
                        null_count += 1
                        col_raw.append(np.nan)

            arr = np.asarray(col_raw, dtype=np.float64)
            null_rate = null_count / max(n, 1)
            finite_vals = arr[np.isfinite(arr)]

            if col in CONTINUOUS_FEATURES:
                st = fstats[col]
                lo = min(st["min"] - 2.0 * st["iqr"], st["mean"] - 5.0 * st["std"])
                hi = max(st["max"] + 2.0 * st["iqr"], st["mean"] + 5.0 * st["std"])
                oor_rate = (
                    float(np.mean((finite_vals < lo) | (finite_vals > hi)))
                    if len(finite_vals) > 0
                    else 0.0
                )
                # Detect stuck/frozen sensor (e.g. constant 0.0 or single repeated value > 85% of window)
                stuck_rate = 0.0
                if len(finite_vals) >= 20 and st["std"] > 1e-3:
                    _, counts = np.unique(np.round(finite_vals, 5), return_counts=True)
                    max_frac = float(np.max(counts) / len(finite_vals))
                    if max_frac > 0.85:
                        stuck_rate = max_frac

                quality[col] = {
                    "null_rate": float(null_rate),
                    "oor_rate": float(oor_rate),
                    "stuck_rate": float(stuck_rate),
                }
                if null_rate > 0.05 or oor_rate > 0.05 or stuck_rate > 0.85:
                    corrupted_features.append(col)

                # Fill non-finite with median for multivariate projection
                filled = np.where(np.isfinite(arr), arr, st["median"])
                X_curr[:, j] = filled

                # Univariate drift tests on finite values
                if len(finite_vals) >= 20:
                    psi = compute_psi(finite_vals, st["bin_edges"], st["bin_props"])
                    ref_col = self.X_ref[:, j]
                    scale = max(st["std"], st["iqr"], 1e-6)
                    w1 = float(stats.wasserstein_distance(ref_col, finite_vals) / scale)
                    ks_stat, ks_p = stats.ks_2samp(ref_col, finite_vals)
                    mean_z = float((np.mean(finite_vals) - st["mean"]) / st["std"])
                else:
                    psi, w1, ks_stat, ks_p, mean_z = 0.0, 0.0, 0.0, 1.0, 0.0

                univariate[col] = {
                    "psi": psi,
                    "wasserstein_norm": w1,
                    "ks_stat": float(ks_stat),
                    "p_value": float(ks_p),
                    "mean_shift_z": mean_z,
                }
                raw_pvals.append(float(ks_p))
                pval_cols.append(col)
            else:
                # Categorical feature (day: 1..7)
                oor_rate = (
                    float(np.mean((finite_vals < 1) | (finite_vals > 7)))
                    if len(finite_vals) > 0
                    else 0.0
                )
                quality[col] = {"null_rate": float(null_rate), "oor_rate": float(oor_rate), "stuck_rate": 0.0}
                if null_rate > 0.05 or oor_rate > 0.05:
                    corrupted_features.append(col)
                X_curr[:, j] = np.where(np.isfinite(arr), arr, 4.0)

                cat_res = (
                    compute_categorical_drift(finite_vals, fstats[col]["props"])
                    if len(finite_vals) >= 20
                    else {"psi": 0.0, "tvd": 0.0, "p_value": 1.0, "stat": 0.0}
                )
                univariate[col] = {
                    "psi": cat_res["psi"],
                    "wasserstein_norm": cat_res["tvd"],
                    "ks_stat": cat_res["tvd"],
                    "p_value": cat_res["p_value"],
                    "mean_shift_z": 0.0,
                }
                raw_pvals.append(cat_res["p_value"])
                pval_cols.append(col)

        # Benjamini-Hochberg FDR adjustment across all features
        adj_pvals = bh_fdr_adjust(raw_pvals)
        drifted_features: list[str] = []
        for col, q_val in zip(pval_cols, adj_pvals):
            univariate[col]["p_value_fdr"] = q_val
            # Require BOTH statistical significance (FDR < 0.01) AND practical effect size
            # (PSI > 0.25, or normalized Wasserstein > 0.35 corroborated by PSI > 0.15)
            # to prevent false alarms from heavy-tailed outliers or large-N overpower.
            psi = univariate[col]["psi"]
            w1 = univariate[col]["wasserstein_norm"]
            is_col_drifted = (q_val < 0.01) and (psi > 0.25 or (w1 > 0.35 and psi > 0.15))
            univariate[col]["drifted"] = 1.0 if is_col_drifted else 0.0
            if is_col_drifted:
                drifted_features.append(col)

        # Multivariate drift: PCA reconstruction error + RBF-Kernel MMD
        cont_idx = [FEATURE_COLUMNS.index(c) for c in CONTINUOUS_FEATURES]
        X_curr_cont = X_curr[:, cont_idx]
        X_scaled = self.pca_bundle["scaler"].transform(X_curr_cont)
        X_recon = self.pca_bundle["pca"].inverse_transform(self.pca_bundle["pca"].transform(X_scaled))
        curr_recon_err = np.sqrt(np.mean((X_scaled - X_recon) ** 2, axis=1))

        pca_ks, pca_p = stats.ks_2samp(self.recon_err_ref, curr_recon_err)
        # Robust median/IQR z-score (immune to heavy-tailed outliers inflating reference std)
        pca_ref_med = self.profile["pca_recon_error"].get("median", self.profile["pca_recon_error"]["mean"])
        pca_ref_iqr = max(self.profile["pca_recon_error"].get("iqr", self.profile["pca_recon_error"]["std"]), 1e-6)
        pca_mean_z = float((np.median(curr_recon_err) - pca_ref_med) / pca_ref_iqr)
        mmd_res = (
            compute_rbf_mmd2(self.X_ref_cont, X_curr_cont)
            if compute_mmd and n >= 40
            else {"mmd2": 0.0, "z_score": 0.0}
        )
        multivariate = {
            "pca_recon_mean": float(np.mean(curr_recon_err)),
            "pca_recon_median": float(np.median(curr_recon_err)),
            "pca_recon_z": pca_mean_z,
            "pca_ks_stat": float(pca_ks),
            "pca_p_value": float(pca_p),
            "mmd2": mmd_res["mmd2"],
            "mmd_z": mmd_res["z_score"],
        }

        # Recurring regime awareness: check if traffic is concentrated in a single known time-of-day regime
        periods = X_curr[:, FEATURE_COLUMNS.index("period")]
        regime_labels = [period_to_regime(float(p)) for p in periods]
        regime_counts = {r: regime_labels.count(r) for r in ("off_peak", "daytime", "evening_peak")}
        dominant_regime = max(regime_counts, key=regime_counts.get)  # type: ignore[arg-type]
        dominant_share = regime_counts[dominant_regime] / max(n, 1)

        regime_max_psi = 0.0
        is_recurring_regime = False
        if dominant_share >= 0.70 and dominant_regime in self.profile.get("regime_profiles", {}):
            reg_feats = self.profile["regime_profiles"][dominant_regime]["features"]
            reg_psis = []
            for col in CONTINUOUS_FEATURES:
                if col == "period":
                    continue
                vals = X_curr[:, FEATURE_COLUMNS.index(col)]
                reg_psis.append(compute_psi(vals, reg_feats[col]["bin_edges"], reg_feats[col]["bin_props"]))
            regime_max_psi = float(max(reg_psis)) if reg_psis else 0.0
            # If pooled features look drifted, but within the matching operational regime PSI is low,
            # this is a known recurring seasonal/diurnal shift, NOT novel drift!
            if len(drifted_features) > 0 and regime_max_psi < 0.22 and pca_mean_z < 1.2:
                is_recurring_regime = True

        regime_info = {
            "dominant_regime": dominant_regime,
            "dominant_share": float(dominant_share),
            "regime_max_psi": regime_max_psi,
            "is_recurring_regime": is_recurring_regime,
        }

        streaming_alerts = {
            "adwin_any": any(v > 0 for v in self._recent_adwin_hits.values()) or self.adwin_recon.drift_detected,
            "page_hinkley_any": any(v > 0 for v in self._recent_ph_hits.values()) or self.ph_recon.drift_detected,
            "adwin_features": [k for k, v in self._recent_adwin_hits.items() if v > 0],
            "ph_features": [k for k, v in self._recent_ph_hits.items() if v > 0],
        }
        # Decay hit counters only when caller explicitly requests (i.e., once per eval tick)
        # Note: evaluate_window preserves recent hits for the current tick; reset happens after reading.
        for col in CONTINUOUS_FEATURES:
            self._recent_adwin_hits[col] = 0
            self._recent_ph_hits[col] = 0

        is_pipeline_failure = len(corrupted_features) > 0
        is_multivariate_drift = (pca_p < 0.005 and pca_mean_z > 0.85) or (mmd_res["z_score"] > 4.5)
        is_multivariate_only = (
            is_multivariate_drift and len(drifted_features) == 0 and not is_pipeline_failure
        )

        # Combine importance-weighted drift score
        imp = self.profile["feature_importance"]
        weighted_psi = sum(
            univariate[c]["psi"] * max(imp.get(c, 0.05), 0.05) for c in FEATURE_COLUMNS
        )
        drift_severity_score = float(max(weighted_psi, max(0.0, pca_mean_z * 0.25)))

        is_data_drift = (
            not is_pipeline_failure
            and not is_recurring_regime
            and (len(drifted_features) >= 1 or is_multivariate_drift)
        )

        return DataDriftResult(
            timestamp=timestamp,
            window_size=n,
            univariate=univariate,
            quality=quality,
            multivariate=multivariate,
            streaming_alerts=streaming_alerts,
            regime_info=regime_info,
            drifted_features=drifted_features,
            corrupted_features=corrupted_features,
            is_pipeline_failure=is_pipeline_failure,
            is_data_drift=is_data_drift,
            is_multivariate_only=is_multivariate_only,
            is_recurring_regime=is_recurring_regime,
            drift_severity_score=drift_severity_score,
        )
