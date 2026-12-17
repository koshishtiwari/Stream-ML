"""Empirical evaluation of label-free performance estimation (CBPE, ATC, Entropy) & fundamental limitations."""

from __future__ import annotations

import json
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from streamguard.common.config import FEATURE_COLUMNS, Settings
from streamguard.detectors.performance import estimate_atc, estimate_cbpe, estimate_entropy_proxy
from streamguard.models.dataset import extract_feature_matrix, get_elec2_splits
from streamguard.models.train import train_all_models


def run_estimator_evaluation() -> dict[str, Any]:
    settings = Settings()
    profile = train_all_models(settings, force=False)
    splits = get_elec2_splits(settings)
    champion = joblib.load(settings.models_dir / "champion.joblib")
    fstats = profile["feature_stats"]

    base_acc = float(profile["models"]["champion"]["accuracy"])
    base_ent = float(profile["models"]["champion"]["mean_entropy"])
    atc_t = float(profile["models"]["champion"]["atc_threshold"])

    X_base = extract_feature_matrix(splits.stream, FEATURE_COLUMNS)
    y_base = splits.stream["target"].to_numpy(dtype=int)
    X_nat = extract_feature_matrix(splits.natural_drift, FEATURE_COLUMNS)
    y_nat = splits.natural_drift["target"].to_numpy(dtype=int)

    # Raw uncalibrated probabilities for comparison (demonstrating why isotonic calibration matters!)
    def get_raw_probs(X: np.ndarray) -> np.ndarray:
        return np.clip(champion.estimator.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)

    def shift_cols(X: np.ndarray, sig_price: float, sig_dem: float = 0.0) -> np.ndarray:
        out = X.copy()
        out[:, FEATURE_COLUMNS.index("nswprice")] += sig_price * fstats["nswprice"]["std"]
        out[:, FEATURE_COLUMNS.index("nswdemand")] += sig_dem * fstats["nswdemand"]["std"]
        return out

    # Corrupt 30% vicdemand with median-imputed NaNs + extreme vicprice
    rng = np.random.default_rng(42)
    X_pipe = X_base.copy()
    mask_nan = rng.random(len(X_pipe)) < 0.35
    X_pipe[mask_nan, FEATURE_COLUMNS.index("vicdemand")] = np.nan
    X_pipe[mask_nan, FEATURE_COLUMNS.index("nswprice")] = np.nan

    scenarios: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "In-Distribution (Clean)": (X_base, y_base),
        "Mild Covariate (+0.75σ)": (shift_cols(X_base, 0.75, 0.5), y_base),
        "Moderate Covariate (+1.5σ)": (shift_cols(X_base, 1.5, 1.0), y_base),
        "Severe Covariate (+3.0σ)": (shift_cols(X_base, 3.0, 2.0), y_base),
        "Real ELEC2 1998 Shift": (X_nat[:3000], y_nat[:3000]),
        "Pipeline Corruption (35% NaN)": (X_pipe, y_base),
        "Pure Concept Drift (P(Y|X) Flip)": (X_base, 1 - y_base),
    }

    results: dict[str, Any] = {}
    win = 300

    for name, (X, y) in scenarios.items():
        cal_probs = champion.predict_proba_array(X)
        raw_probs = get_raw_probs(
            np.where(np.isfinite(X), X, np.asarray(profile["medians"]))
        )

        # Evaluate across non-overlapping 300-sample windows to measure MAE & bias honestly
        cbpe_errs, raw_cbpe_errs, atc_errs, ent_errs = [], [], [], []
        real_accs, cbpe_accs, raw_accs, atc_accs, ent_accs = [], [], [], [], []
        real_f1s, cbpe_f1s = [], []

        for start in range(0, len(y) - win + 1, win):
            cp = cal_probs[start : start + win]
            rp = raw_probs[start : start + win]
            yt = y[start : start + win]
            yp = (cp >= 0.5).astype(int)

            r_acc = float(accuracy_score(yt, yp))
            r_f1 = float(f1_score(yt, yp, zero_division=0))
            c_est = estimate_cbpe(cp)
            r_est = estimate_cbpe(rp)
            a_acc = estimate_atc(cp, atc_t)
            e_est = estimate_entropy_proxy(cp, base_ent, base_acc)

            real_accs.append(r_acc)
            cbpe_accs.append(c_est["accuracy"])
            raw_accs.append(r_est["accuracy"])
            atc_accs.append(a_acc)
            ent_accs.append(e_est["proxy_accuracy"])
            real_f1s.append(r_f1)
            cbpe_f1s.append(c_est["f1"])

            cbpe_errs.append(abs(c_est["accuracy"] - r_acc))
            raw_cbpe_errs.append(abs(r_est["accuracy"] - r_acc))
            atc_errs.append(abs(a_acc - r_acc))
            ent_errs.append(abs(e_est["proxy_accuracy"] - r_acc))

        results[name] = {
            "n_windows": len(real_accs),
            "realized_accuracy": round(float(np.mean(real_accs)), 4),
            "cbpe_calibrated_accuracy": round(float(np.mean(cbpe_accs)), 4),
            "cbpe_uncalibrated_accuracy": round(float(np.mean(raw_accs)), 4),
            "atc_accuracy": round(float(np.mean(atc_accs)), 4),
            "entropy_proxy_accuracy": round(float(np.mean(ent_accs)), 4),
            "mae_cbpe_calibrated": round(float(np.mean(cbpe_errs)), 4),
            "mae_cbpe_uncalibrated": round(float(np.mean(raw_cbpe_errs)), 4),
            "mae_atc": round(float(np.mean(atc_errs)), 4),
            "mae_entropy_proxy": round(float(np.mean(ent_errs)), 4),
            "realized_f1": round(float(np.mean(real_f1s)), 4),
            "cbpe_f1": round(float(np.mean(cbpe_f1s)), 4),
            "mae_cbpe_f1": round(float(np.mean(np.abs(np.array(cbpe_f1s) - np.array(real_f1s)))), 4),
        }

    res_dir = settings.artifacts_dir / "results"
    chart_dir = settings.artifacts_dir / "charts"
    res_dir.mkdir(parents=True, exist_ok=True)
    chart_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "estimator_evaluation.json").write_text(json.dumps(results, indent=2))

    # Plot 2-panel performance estimation comparison & fundamental limitation chart
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=8)
        ax.title.set_color("#f8fafc")
        ax.xaxis.label.set_color("#cbd5e1")
        ax.yaxis.label.set_color("#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#334155")

    names = list(results.keys())
    short = ["Clean", "+0.75σ", "+1.5σ", "+3.0σ", "Real 1998", "35% NaN", "Concept\nDrift"]
    x = np.arange(len(names))
    w = 0.19

    axes[0].bar(x - 1.5 * w, [results[k]["realized_accuracy"] for k in names], width=w, label="Realized (True Labels)", color="#f8fafc")
    axes[0].bar(x - 0.5 * w, [results[k]["cbpe_calibrated_accuracy"] for k in names], width=w, label="CBPE (Calibrated)", color="#2dd4bf")
    axes[0].bar(x + 0.5 * w, [results[k]["atc_accuracy"] for k in names], width=w, label="ATC (ICLR '22)", color="#38bdf8")
    axes[0].bar(x + 1.5 * w, [results[k]["entropy_proxy_accuracy"] for k in names], width=w, label="Entropy Proxy", color="#a78bfa")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Label-Free Estimated vs Realized Accuracy Across Regimes")
    axes[0].legend(facecolor="#0f172a", labelcolor="#e2e8f0", fontsize=8)
    axes[0].grid(axis="y", alpha=0.2, color="#94a3b8")

    # Highlight the Concept Drift failure zone
    axes[0].axvspan(len(names) - 1.48, len(names) - 0.52, color="#ef4444", alpha=0.14)
    axes[0].text(len(names) - 1, 0.94, "Label-Free\nBlind Spot!", ha="center", color="#fca5a5", fontsize=8, fontweight="bold")

    axes[1].bar(x - 1.5 * w, [results[k]["mae_cbpe_calibrated"] for k in names], width=w, label="CBPE (Calibrated)", color="#2dd4bf")
    axes[1].bar(x - 0.5 * w, [results[k]["mae_cbpe_uncalibrated"] for k in names], width=w, label="CBPE (Uncalibrated)", color="#fbbf24")
    axes[1].bar(x + 0.5 * w, [results[k]["mae_atc"] for k in names], width=w, label="ATC", color="#38bdf8")
    axes[1].bar(x + 1.5 * w, [results[k]["mae_entropy_proxy"] for k in names], width=w, label="Entropy Proxy", color="#a78bfa")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short)
    axes[1].set_ylabel("Mean Absolute Error (|Est - Realized|)")
    axes[1].set_title("Estimation Error (MAE): Calibration Impact & Concept Drift Limit")
    axes[1].legend(facecolor="#0f172a", labelcolor="#e2e8f0", fontsize=8)
    axes[1].grid(axis="y", alpha=0.2, color="#94a3b8")

    fig.tight_layout()
    fig.savefig(chart_dir / "performance_estimation.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run_estimator_evaluation()
