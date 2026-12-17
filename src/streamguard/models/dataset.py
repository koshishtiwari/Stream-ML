"""ELEC2 (Australian NSW Electricity Market) real-world dataset loader and splitter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

from streamguard.common.config import CONTINUOUS_FEATURES, FEATURE_COLUMNS, Settings


@dataclass
class Elec2Splits:
    train: pd.DataFrame
    calibration: pd.DataFrame
    stream: pd.DataFrame
    natural_drift: pd.DataFrame


def load_elec2_dataframe(data_dir: Path) -> pd.DataFrame:
    """Download (once) and cache the OpenML ELEC2 dataset (ID 151, 45,312 chronological rows)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_path = data_dir / "elec2.csv.gz"

    if cache_path.exists():
        df = pd.read_csv(cache_path)
        return df

    bunch = fetch_openml(data_id=151, as_frame=True)
    df = bunch.frame.copy()
    # Normalize target to binary int (UP=1, DOWN=0)
    target_col = "class"
    df["target"] = (df[target_col].astype(str).str.upper() == "UP").astype(int)
    # Normalize day to integer 1..7
    df["day"] = pd.to_numeric(df["day"], errors="coerce").fillna(1).astype(int)
    for col in CONTINUOUS_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    keep_cols = ["date", *FEATURE_COLUMNS, "target"]
    df = df[keep_cols].dropna().reset_index(drop=True)
    df.to_csv(cache_path, index=False, compression="gzip")
    return df


def get_elec2_splits(settings: Settings | None = None) -> Elec2Splits:
    settings = settings or Settings()
    df = load_elec2_dataframe(settings.data_dir)
    # Restrict to the active NSW-VIC interconnected market period (row >= 18,000),
    # where all 7 market features are active and non-constant.
    # Rows 18,000..36,000 form the stationary operating regime (mean nswprice ~0.041);
    # rows 36,000..45,312 exhibit the real historical market price surge (mean ~0.068).
    # We split the stationary regime by contiguous 1-day blocks (48 half-hour intervals)
    # to eliminate 30-minute temporal leakage while ensuring train/cal/stream share the
    # true null distribution H0 (essential for honest FPR and calibration validation).
    active = df.iloc[18_000:].reset_index(drop=True)
    stationary = active.iloc[:18_000].reset_index(drop=True)
    natural_drift = active.iloc[18_000:].reset_index(drop=True)

    day_block = np.arange(len(stationary)) // 48  # 48 half-hour slots = 1 day
    unique_days = np.unique(day_block)
    # Deterministic shuffled assignment of whole days (zero 30-min leakage, balanced across all 7 weekdays & seasons)
    rng = np.random.default_rng(42)
    shuffled_days = rng.permutation(unique_days)
    n_days = len(shuffled_days)
    n_train_d = int(n_days * 0.60)
    n_cal_d = int(n_days * 0.15)
    train_days = set(shuffled_days[:n_train_d])
    cal_days = set(shuffled_days[n_train_d : n_train_d + n_cal_d])
    stream_days = set(shuffled_days[n_train_d + n_cal_d :])

    train = stationary.loc[np.isin(day_block, list(train_days))].reset_index(drop=True)
    calibration = stationary.loc[np.isin(day_block, list(cal_days))].reset_index(drop=True)
    # Shuffle stream rows (representing concurrent unseen production requests across the stationary operating period)
    stream_raw = stationary.loc[np.isin(day_block, list(stream_days))].reset_index(drop=True)
    stream = stream_raw.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return Elec2Splits(
        train=train,
        calibration=calibration,
        stream=stream,
        natural_drift=natural_drift,
    )


def period_to_regime(period: float) -> str:
    """Map normalized time-of-day period [0, 1] to operational grid regime."""
    if period < 0.30:
        return "off_peak"
    if period < 0.70:
        return "daytime"
    return "evening_peak"


def day_to_segment(day: int) -> str:
    return "weekend" if int(day) in (1, 7) else "weekday"


def extract_feature_matrix(
    df: pd.DataFrame, columns: tuple[str, ...] = FEATURE_COLUMNS
) -> np.ndarray:
    return df[list(columns)].to_numpy(dtype=np.float64, copy=True)
