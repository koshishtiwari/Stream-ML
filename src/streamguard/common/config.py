"""Central configuration for StreamGuard services."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Settings:
    # Storage & messaging
    redis_url: str = field(default_factory=lambda: os.getenv("REDIS_URL", "redis://localhost:6379/0"))
    artifacts_dir: Path = field(
        default_factory=lambda: Path(os.getenv("ARTIFACTS_DIR", str(ROOT_DIR / "artifacts")))
    )
    db_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("SQLITE_DB_PATH", str(ROOT_DIR / "artifacts" / "runtime" / "streamguard.db"))
        )
    )

    # Redis keys / streams
    predictions_stream: str = "ml:predictions"
    labels_stream: str = "ml:labels"
    routing_key: str = "ml:routing_policy"
    fault_config_key: str = "ml:fault_config"
    monitor_group: str = "streamguard_monitors"
    stream_maxlen: int = 50_000

    # Service endpoints
    serving_host: str = field(default_factory=lambda: os.getenv("SERVING_HOST", "0.0.0.0"))
    serving_port: int = field(default_factory=lambda: int(os.getenv("SERVING_PORT", "8000")))
    monitor_host: str = field(default_factory=lambda: os.getenv("MONITOR_HOST", "0.0.0.0"))
    monitor_port: int = field(default_factory=lambda: int(os.getenv("MONITOR_PORT", "8001")))

    # Observability toggle (for overhead benchmarking)
    telemetry_enabled: bool = field(
        default_factory=lambda: os.getenv("TELEMETRY_ENABLED", "true").lower() == "true"
    )

    # Detection windows & thresholds
    short_window_size: int = field(default_factory=lambda: int(os.getenv("SHORT_WINDOW_SIZE", "200")))
    long_window_size: int = field(default_factory=lambda: int(os.getenv("LONG_WINDOW_SIZE", "800")))
    eval_interval_s: float = field(default_factory=lambda: float(os.getenv("EVAL_INTERVAL_S", "1.0")))
    min_samples_for_eval: int = field(default_factory=lambda: int(os.getenv("MIN_SAMPLES_FOR_EVAL", "150")))

    # SLOs
    slo_p95_latency_ms: float = field(default_factory=lambda: float(os.getenv("SLO_P95_LATENCY_MS", "15.0")))
    slo_p99_latency_ms: float = field(default_factory=lambda: float(os.getenv("SLO_P99_LATENCY_MS", "30.0")))
    slo_error_rate: float = field(default_factory=lambda: float(os.getenv("SLO_ERROR_RATE", "0.01")))
    slo_min_accuracy: float = field(default_factory=lambda: float(os.getenv("SLO_MIN_ACCURACY", "0.70")))

    # Remediation safeguards
    cooldown_seconds: float = field(default_factory=lambda: float(os.getenv("REMEDIATION_COOLDOWN_S", "8.0")))
    verification_window_s: float = field(default_factory=lambda: float(os.getenv("VERIFICATION_WINDOW_S", "8.0")))
    max_transitions_per_window: int = field(default_factory=lambda: int(os.getenv("MAX_TRANSITIONS_PER_WINDOW", "4")))
    flap_window_s: float = field(default_factory=lambda: float(os.getenv("FLAP_WINDOW_S", "60.0")))
    confirmation_ticks: int = field(default_factory=lambda: int(os.getenv("CONFIRMATION_TICKS", "2")))

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def data_dir(self) -> Path:
        return self.artifacts_dir / "data"


FEATURE_COLUMNS: tuple[str, ...] = (
    "period",
    "nswprice",
    "nswdemand",
    "vicprice",
    "vicdemand",
    "transfer",
    "day",
)

CONTINUOUS_FEATURES: tuple[str, ...] = (
    "period",
    "nswprice",
    "nswdemand",
    "vicprice",
    "vicdemand",
    "transfer",
)

CATEGORICAL_FEATURES: tuple[str, ...] = ("day",)

# Stable core features used by the fast fallback model (resilient to VIC/transfer pipeline faults)
CORE_FALLBACK_FEATURES: tuple[str, ...] = (
    "period",
    "nswprice",
    "nswdemand",
    "day",
)


def get_settings() -> Settings:
    return Settings()
