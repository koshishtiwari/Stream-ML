"""Shared Pydantic schemas for inference, telemetry, RCA, and remediation."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    request_id: str | None = None
    features: dict[str, float | int | str | None]
    timestamp: float | None = None
    force_model: str | None = None


class StageLatencies(BaseModel):
    validation_ms: float
    feature_prep_ms: float
    inference_ms: float
    telemetry_enqueue_ms: float
    total_ms: float


class PredictResponse(BaseModel):
    request_id: str
    model_version: str
    prediction: int
    probability: float
    stage_latencies_ms: StageLatencies
    degraded_mode: bool = False
    timestamp: float


class LabelEvent(BaseModel):
    request_id: str
    true_label: int
    timestamp: float | None = None


class LabelBatchRequest(BaseModel):
    labels: list[LabelEvent]


class RoutingPolicy(BaseModel):
    weights: dict[str, float] = Field(default_factory=lambda: {"champion": 1.0})
    feature_fallback_mode: bool = False
    canary_model: str | None = None
    canary_stage: int = 0  # 0=none, 1=20%, 2=50%, 3=100%
    version: int = 1
    updated_at: float = 0.0
    reason: str = "initial_default"


class FaultConfig(BaseModel):
    """Runtime fault injection settings on the serving plane (for chaos testing)."""

    extra_latency_ms: float = 0.0
    latency_target_stage: str = "inference"  # validation | feature_prep | inference
    latency_target_model: str = "champion"  # model name or "all"
    error_rate: float = 0.0
    error_target_model: str = "champion"


class IncidentType(str, Enum):
    FEATURE_PIPELINE_FAILURE = "feature_pipeline_failure"
    SUDDEN_DATA_DRIFT = "sudden_data_drift"
    GRADUAL_DATA_DRIFT = "gradual_data_drift"
    MULTIVARIATE_DRIFT = "multivariate_drift"
    RECURRING_REGIME_SHIFT = "recurring_regime_shift"
    CONCEPT_DRIFT = "concept_drift"
    LATENCY_REGRESSION = "latency_regression"
    CHALLENGER_DEGRADATION = "challenger_degradation"
    ERROR_RATE_SPIKE = "error_rate_spike"


class Severity(str, Enum):
    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class IncidentStatus(str, Enum):
    OPEN = "OPEN"
    MITIGATING = "MITIGATING"
    VERIFYING = "VERIFYING"
    RESOLVED = "RESOLVED"
    ESCALATED = "ESCALATED"
    SUPPRESSED = "SUPPRESSED"


class FeatureAttribution(BaseModel):
    feature: str
    drift_score: float
    metric: str
    model_importance: float
    impact_score: float
    null_rate: float = 0.0
    oor_rate: float = 0.0
    stuck_rate: float = 0.0
    detail: str = ""


class SegmentAttribution(BaseModel):
    segment_column: str
    segment_value: str
    sample_count: int
    metric_name: str
    segment_value_metric: float
    baseline_metric: float
    delta: float
    share_of_anomalies: float = 0.0


class ComponentAttribution(BaseModel):
    component: str
    metric_name: str
    current_value: float
    baseline_value: float
    delta_pct: float
    detail: str = ""


class RootCauseReport(BaseModel):
    incident_id: str
    incident_type: IncidentType
    severity: Severity
    status: IncidentStatus
    detected_at: float
    estimated_onset_at: float
    detection_delay_s: float
    what_changed: str
    responsible_features: list[FeatureAttribution] = Field(default_factory=list)
    responsible_segments: list[SegmentAttribution] = Field(default_factory=list)
    responsible_components: list[ComponentAttribution] = Field(default_factory=list)
    impact_summary: dict[str, Any] = Field(default_factory=dict)
    evidence: dict[str, Any] = Field(default_factory=dict)
    recommended_action: str
    remediation_taken: str | None = None
    verification_result: dict[str, Any] | None = None
    resolved_at: float | None = None
    mttr_s: float | None = None


class AuditLogEntry(BaseModel):
    timestamp: float
    action: str
    incident_id: str | None = None
    from_weights: dict[str, float] = Field(default_factory=dict)
    to_weights: dict[str, float] = Field(default_factory=dict)
    reason: str
    outcome: str = "APPLIED"
