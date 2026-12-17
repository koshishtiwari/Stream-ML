"""Rigorous experimental comparison of drift detection algorithms on OpenML ELEC2."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from river import drift as river_drift
from scipy import stats

from streamguard.common.config import CONTINUOUS_FEATURES, FEATURE_COLUMNS, Settings
from streamguard.detectors.data_drift import (
    DataDriftDetector,
    bh_fdr_adjust,
    compute_domain_classifier_auc,
    compute_psi,
    compute_rbf_mmd2,
)
from streamguard.models.dataset import get_elec2_splits, period_to_regime
from streamguard.models.train import train_all_models


def _build_windows(df_rows: list[dict[str, Any]], window_size: int = 200, step: int = 100) -> list[list[dict[str, Any]]]:
    windows = []
    for i in range(0, len(df_rows) - window_size + 1, step):
        windows.append(df_rows[i : i + window_size])
    return windows


def _eval_window_methods(
    window: list[dict[str, Any]],
    det: DataDriftDetector,
    X_ref: np.ndarray,
    X_ref_cont: np.ndarray,
    profile: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Run all window-based detectors on one window and return (alerts, latencies_ms)."""
    alerts: dict[str, bool] = {}
    timings: dict[str, float] = {}
    fstats = profile["feature_stats"]

    # Build continuous array
    n = len(window)
    X_curr = np.empty((n, len(FEATURE_COLUMNS)), dtype=np.float64)
    for j, col in enumerate(FEATURE_COLUMNS):
        X_curr[:, j] = [float(r[col]) for r in window]
    cont_idx = [FEATURE_COLUMNS.index(c) for c in CONTINUOUS_FEATURES]
    X_curr_cont = X_curr[:, cont_idx]

    # 1. KS Raw (p < 0.05 on any feature)
    t0 = time.perf_counter()
    pvals = []
    for j in cont_idx:
        _, p = stats.ks_2samp(X_ref[:, j], X_curr[:, j])
        pvals.append(float(p))
    timings["KS (raw p<0.05)"] = (time.perf_counter() - t0) * 1000.0
    alerts["KS (raw p<0.05)"] = any(p < 0.05 for p in pvals)

    # 2. KS + BH-FDR (q < 0.01)
    t0 = time.perf_counter()
    qvals = bh_fdr_adjust(pvals)
    timings["KS + BH-FDR (q<0.01)"] = timings["KS (raw p<0.05)"] + (time.perf_counter() - t0) * 1000.0
    alerts["KS + BH-FDR (q<0.01)"] = any(q < 0.01 for q in qvals)

    # 3. PSI (> 0.25 on any feature)
    t0 = time.perf_counter()
    psis = [
        compute_psi(X_curr[:, FEATURE_COLUMNS.index(c)], fstats[c]["bin_edges"], fstats[c]["bin_props"])
        for c in CONTINUOUS_FEATURES
    ]
    timings["PSI (>0.25)"] = (time.perf_counter() - t0) * 1000.0
    alerts["PSI (>0.25)"] = any(v > 0.25 for v in psis)

    # 4. Wasserstein-1 (normalized by max(std, iqr) > 0.35)
    t0 = time.perf_counter()
    w1s = [
        float(
            stats.wasserstein_distance(X_ref[:, FEATURE_COLUMNS.index(c)], X_curr[:, FEATURE_COLUMNS.index(c)])
            / max(fstats[c]["std"], fstats[c]["iqr"], 1e-6)
        )
        for c in CONTINUOUS_FEATURES
    ]
    timings["Wasserstein-1 (>0.35)"] = (time.perf_counter() - t0) * 1000.0
    alerts["Wasserstein-1 (>0.35)"] = any(v > 0.35 for v in w1s)

    # 5. StreamGuard Combined (FDR + Effect Size + Regime Awareness)
    t0 = time.perf_counter()
    sg_res = det.evaluate_window(window, timestamp=0.0, compute_mmd=False)
    timings["StreamGuard (FDR+Effect+Regime)"] = (time.perf_counter() - t0) * 1000.0
    alerts["StreamGuard (FDR+Effect+Regime)"] = sg_res.is_data_drift

    # 6. PCA Reconstruction Error (Multivariate)
    t0 = time.perf_counter()
    Xs = det.pca_bundle["scaler"].transform(X_curr_cont)
    Xr = det.pca_bundle["pca"].inverse_transform(det.pca_bundle["pca"].transform(Xs))
    err = np.sqrt(np.mean((Xs - Xr) ** 2, axis=1))
    _, pca_p = stats.ks_2samp(det.recon_err_ref, err)
    pca_z = (np.median(err) - profile["pca_recon_error"]["median"]) / max(profile["pca_recon_error"]["iqr"], 1e-6)
    timings["PCA Recon Error (MV)"] = (time.perf_counter() - t0) * 1000.0
    alerts["PCA Recon Error (MV)"] = (pca_p < 0.005) and (pca_z > 0.85)

    # 7. RBF-Kernel MMD (Multivariate)
    t0 = time.perf_counter()
    mmd = compute_rbf_mmd2(X_ref_cont, X_curr_cont, max_samples=200)
    timings["RBF-Kernel MMD (MV)"] = (time.perf_counter() - t0) * 1000.0
    alerts["RBF-Kernel MMD (MV)"] = mmd["z_score"] > 4.5

    # 8. Domain Classifier Poly-LR AUC (Multivariate)
    t0 = time.perf_counter()
    auc = compute_domain_classifier_auc(X_ref_cont, X_curr_cont, max_samples=200)
    timings["Domain Classifier AUC (MV)"] = (time.perf_counter() - t0) * 1000.0
    alerts["Domain Classifier AUC (MV)"] = auc > 0.65

    return alerts, timings


def _eval_streaming_on_sequence(
    rows: list[dict[str, Any]],
    profile: dict[str, Any],
    onset_idx: int,
    target_col: str = "nswprice",
) -> dict[str, dict[str, Any]]:
    """Evaluate River ADWIN, Page-Hinkley, and KSWIN on a sequential stream with known onset."""
    st = profile["feature_stats"][target_col]
    mu, sd = st["mean"], max(st["std"], 1e-6)
    z_vals = [float(np.clip((float(r[target_col]) - mu) / sd, -6.0, 6.0)) for r in rows]

    detectors = {
        "River ADWIN": river_drift.ADWIN(delta=0.002),
        "River PageHinkley": river_drift.PageHinkley(min_instances=80, delta=0.02, threshold=45.0),
        "River KSWIN": river_drift.KSWIN(alpha=0.001, window_size=200, stat_size=60, seed=42),
    }

    out: dict[str, dict[str, Any]] = {}
    for name, d in detectors.items():
        t0 = time.perf_counter()
        fp = 0
        first_tp_delay: int | None = None
        for idx, z in enumerate(z_vals):
            d.update(z)
            if d.drift_detected:
                if idx < onset_idx:
                    fp += 1
                elif first_tp_delay is None:
                    first_tp_delay = idx - onset_idx
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out[name] = {
            "detected": first_tp_delay is not None,
            "delay_samples": first_tp_delay,
            "pre_onset_false_alarms": fp,
            "ms_per_200_samples": round(elapsed_ms / max(len(z_vals) / 200.0, 1.0), 3),
        }
    return out


def run_evaluation() -> dict[str, Any]:
    settings = Settings()
    profile = train_all_models(settings, force=False)
    ref_npz = np.load(settings.models_dir / "reference_arrays.npz", allow_pickle=True)
    pca_bundle = joblib.load(settings.models_dir / "pca_drift.joblib")
    splits = get_elec2_splits(settings)
    fstats = profile["feature_stats"]

    det = DataDriftDetector(
        profile=profile,
        X_ref=ref_npz["X_ref"],
        X_ref_cont=ref_npz["X_ref_cont"],
        recon_err_ref=ref_npz["recon_err_ref"],
        pca_bundle=pca_bundle,
    )
    X_ref = ref_npz["X_ref"]
    X_ref_cont = ref_npz["X_ref_cont"]

    base_rows = splits.stream[list(FEATURE_COLUMNS)].to_dict(orient="records")
    nat_rows = splits.natural_drift[list(FEATURE_COLUMNS)].to_dict(orient="records")
    rng = np.random.default_rng(2026)

    # Build 15 windows of size 200 per regime for honest precision/recall/FPR estimation
    clean_windows = _build_windows(base_rows[:2200], window_size=200, step=120)[:15]

    def perturb_window(win: list[dict[str, Any]], fn: Any) -> list[dict[str, Any]]:
        return [fn(dict(r), i) for i, r in enumerate(win)]

    # Regime 1: Healthy noisy baseline (H0 true -> measures FPR)
    noisy_h0 = [
        perturb_window(
            w,
            lambda r, _: {
                **r,
                "nswprice": r["nswprice"] + float(rng.normal(0, 0.05 * fstats["nswprice"]["std"])),
                "nswdemand": r["nswdemand"] + float(rng.normal(0, 0.05 * fstats["nswdemand"]["std"])),
            },
        )
        for w in clean_windows
    ]

    # Regime 2: Seasonal / Recurring regime shift (evening_peak only -> H0 for novel drift!)
    peak_rows = [r for r in base_rows if period_to_regime(float(r["period"])) == "evening_peak"]
    seasonal_windows = _build_windows(peak_rows, window_size=200, step=80)[:12]

    # Regime 3-5: Sudden shifts across magnitudes (0.5σ, 1.0σ, 2.0σ on nswprice)
    def make_sudden(sigma: float) -> list[list[dict[str, Any]]]:
        delta = sigma * fstats["nswprice"]["std"]
        return [perturb_window(w, lambda r, _: {**r, "nswprice": r["nswprice"] + delta}) for w in clean_windows]

    sudden_05 = make_sudden(0.5)
    sudden_10 = make_sudden(1.0)
    sudden_20 = make_sudden(2.0)

    # Regime 6: Pure Multivariate Correlation Break (marginals 100% preserved!)
    mv_windows = []
    for w in clean_windows:
        cols_perm = {
            c: rng.permutation([r[c] for r in w]) for c in ("nswdemand", "vicdemand", "transfer")
        }
        mv_windows.append(
            [{**r, **{c: float(cols_perm[c][i]) for c in cols_perm}} for i, r in enumerate(w)]
        )

    # Regime 7: Real historical ELEC2 1998 deregulation price shift
    real_nat_windows = _build_windows(nat_rows[:2200], window_size=200, step=120)[:15]

    regimes = {
        "healthy_noisy_H0": (noisy_h0, False),
        "seasonal_regime_H0": (seasonal_windows, False),
        "sudden_0.5sigma": (sudden_05, True),
        "sudden_1.0sigma": (sudden_10, True),
        "sudden_2.0sigma": (sudden_20, True),
        "multivariate_corr_only": (mv_windows, True),
        "real_elec2_1998_shift": (real_nat_windows, True),
    }

    method_names = [
        "KS (raw p<0.05)",
        "KS + BH-FDR (q<0.01)",
        "PSI (>0.25)",
        "Wasserstein-1 (>0.35)",
        "StreamGuard (FDR+Effect+Regime)",
        "PCA Recon Error (MV)",
        "RBF-Kernel MMD (MV)",
        "Domain Classifier AUC (MV)",
    ]

    regime_rates: dict[str, dict[str, float]] = {m: {} for m in method_names}
    timing_samples: dict[str, list[float]] = {m: [] for m in method_names}
    counts: dict[str, dict[str, int]] = {m: {"tp": 0, "fp": 0, "tn": 0, "fn": 0} for m in method_names}

    for reg_name, (wins, is_positive) in regimes.items():
        hits = {m: 0 for m in method_names}
        for w in wins:
            al, tm = _eval_window_methods(w, det, X_ref, X_ref_cont, profile)
            for m in method_names:
                timing_samples[m].append(tm[m])
                if al[m]:
                    hits[m] += 1
                if is_positive:
                    if al[m]:
                        counts[m]["tp"] += 1
                    else:
                        counts[m]["fn"] += 1
                else:
                    if al[m]:
                        counts[m]["fp"] += 1
                    else:
                        counts[m]["tn"] += 1
        for m in method_names:
            regime_rates[m][reg_name] = round(hits[m] / max(len(wins), 1), 4)

    summary_window: dict[str, dict[str, Any]] = {}
    for m in method_names:
        c = counts[m]
        prec = c["tp"] / max(c["tp"] + c["fp"], 1)
        rec = c["tp"] / max(c["tp"] + c["fn"], 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        fpr_h0 = regime_rates[m]["healthy_noisy_H0"]
        fpr_seas = regime_rates[m]["seasonal_regime_H0"]
        summary_window[m] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "fpr_healthy_noisy": fpr_h0,
            "fpr_seasonal": fpr_seas,
            "recall_0.5sigma": regime_rates[m]["sudden_0.5sigma"],
            "recall_1.0sigma": regime_rates[m]["sudden_1.0sigma"],
            "recall_2.0sigma": regime_rates[m]["sudden_2.0sigma"],
            "recall_mv_corr_only": regime_rates[m]["multivariate_corr_only"],
            "recall_real_elec2": regime_rates[m]["real_elec2_1998_shift"],
            "mean_ms_per_window": round(float(np.mean(timing_samples[m])), 3),
        }

    # Streaming detector comparison (Detection Delay on Sudden +1.5σ and Gradual 0->+2.0σ over 1500 samples)
    onset = 800
    sudden_seq = [dict(r) for r in base_rows[:2000]]
    for i in range(onset, len(sudden_seq)):
        sudden_seq[i]["nswprice"] = float(sudden_seq[i]["nswprice"]) + 1.5 * fstats["nswprice"]["std"]

    gradual_seq = [dict(r) for r in base_rows[:2400]]
    for i in range(onset, len(gradual_seq)):
        prog = (i - onset) / (len(gradual_seq) - onset)
        gradual_seq[i]["nswprice"] = float(gradual_seq[i]["nswprice"]) + prog * 2.0 * fstats["nswprice"]["std"]

    streaming_results = {
        "sudden_1.5sigma": _eval_streaming_on_sequence(sudden_seq, profile, onset_idx=onset),
        "gradual_0_to_2.0sigma": _eval_streaming_on_sequence(gradual_seq, profile, onset_idx=onset),
    }

    output = {
        "window_size": 200,
        "window_methods": summary_window,
        "streaming_methods": streaming_results,
    }

    res_dir = settings.artifacts_dir / "results"
    chart_dir = settings.artifacts_dir / "charts"
    res_dir.mkdir(parents=True, exist_ok=True)
    chart_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "detector_evaluation.json").write_text(json.dumps(output, indent=2))

    # Plot publication-quality 3-panel comparison chart
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=8)
        ax.title.set_color("#f8fafc")
        ax.xaxis.label.set_color("#cbd5e1")
        ax.yaxis.label.set_color("#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#334155")

    short_labels = [
        "KS raw", "KS+FDR", "PSI", "W1", "StreamGuard", "PCA (MV)", "MMD (MV)", "DomClf (MV)"
    ]
    x = np.arange(len(method_names))

    # Panel 1: Precision / Recall / FPR(Healthy) / FPR(Seasonal)
    w_bar = 0.22
    axes[0].bar(x - w_bar, [summary_window[m]["f1"] for m in method_names], width=w_bar, label="Overall F1", color="#38bdf8")
    axes[0].bar(x, [summary_window[m]["fpr_healthy_noisy"] for m in method_names], width=w_bar, label="FPR (Noisy H0)", color="#f87171")
    axes[0].bar(x + w_bar, [summary_window[m]["fpr_seasonal"] for m in method_names], width=w_bar, label="FPR (Seasonal)", color="#fbbf24")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels, rotation=30, ha="right")
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("Rate / Score")
    axes[0].set_title("F1 vs False-Positive Rate (Noisy & Seasonal)")
    axes[0].legend(facecolor="#0f172a", labelcolor="#e2e8f0", fontsize=7.5)
    axes[0].grid(axis="y", alpha=0.2, color="#94a3b8")

    # Panel 2: Sensitivity across Drift Magnitudes + Multivariate Correlation-Only
    mags = ["0.5σ", "1.0σ", "2.0σ", "MV Corr", "Real 1998"]
    sel_methods = [
        ("KS + BH-FDR (q<0.01)", "#94a3b8", "--"),
        ("PSI (>0.25)", "#a78bfa", "-."),
        ("StreamGuard (FDR+Effect+Regime)", "#2dd4bf", "-"),
        ("PCA Recon Error (MV)", "#fbbf24", "-"),
        ("RBF-Kernel MMD (MV)", "#f472b6", "-"),
    ]
    for m_name, color, ls in sel_methods:
        s = summary_window[m_name]
        vals = [s["recall_0.5sigma"], s["recall_1.0sigma"], s["recall_2.0sigma"], s["recall_mv_corr_only"], s["recall_real_elec2"]]
        axes[1].plot(mags, vals, marker="o", linewidth=2.0, linestyle=ls, color=color, label=m_name.split(" (")[0])
    axes[1].set_ylim(-0.05, 1.12)
    axes[1].set_ylabel("Detection Recall")
    axes[1].set_title("Sensitivity by Drift Type & Magnitude")
    axes[1].legend(facecolor="#0f172a", labelcolor="#e2e8f0", fontsize=7.5, loc="lower right")
    axes[1].grid(alpha=0.2, color="#94a3b8")

    # Panel 3: Computational Overhead (ms/window, log scale)
    ms_vals = [summary_window[m]["mean_ms_per_window"] for m in method_names]
    colors = ["#38bdf8" if v < 5.0 else ("#fbbf24" if v < 15.0 else "#f87171") for v in ms_vals]
    bars = axes[2].barh(short_labels, ms_vals, color=colors)
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Compute Time (ms / 200-sample window, log)")
    axes[2].set_title("Detector Computational Overhead")
    for bar, v in zip(bars, ms_vals):
        axes[2].text(v * 1.12, bar.get_y() + bar.get_height() / 2, f"{v:.2f}ms", va="center", color="#e2e8f0", fontsize=8)
    axes[2].grid(axis="x", alpha=0.2, color="#94a3b8")

    fig.tight_layout()
    fig.savefig(chart_dir / "detector_comparison.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    print(json.dumps(output, indent=2))
    return output


if __name__ == "__main__":
    run_evaluation()
