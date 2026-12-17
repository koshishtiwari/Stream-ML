"""Monitor, Drift/Performance Detection, RCA, and Autonomous Remediation Control Plane service."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import Any

import httpx
import joblib
import numpy as np
import redis.asyncio as aioredis
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel

from streamguard.common.config import FEATURE_COLUMNS, get_settings
from streamguard.common.schemas import IncidentStatus, RoutingPolicy
from streamguard.detectors.data_drift import DataDriftDetector, DataDriftResult
from streamguard.detectors.latency import STAGES, LatencySLOMonitor, LatencySLOSnapshot
from streamguard.detectors.performance import PerformanceMonitor, PerformanceSnapshot
from streamguard.models.train import train_all_models
from streamguard.monitor.storage import IncidentStore
from streamguard.monitor.ui import CONSOLE_HTML
from streamguard.rca.analyzer import RootCauseAnalyzer
from streamguard.remediation.controller import RemediationController

logger = logging.getLogger("streamguard.monitor")

# Prometheus metrics exported by Monitor Control Plane
MONITOR_LAG_MS = Histogram(
    "streamguard_monitoring_lag_ms",
    "End-to-end telemetry ingestion lag from prediction to monitor in ms",
    buckets=(5, 15, 30, 60, 100, 200, 500, 1000, 2500),
)
FEATURE_PSI_GAUGE = Gauge("streamguard_feature_psi", "Per-feature PSI drift score", ["feature"])
FEATURE_W1_GAUGE = Gauge(
    "streamguard_feature_wasserstein_norm", "Normalized Wasserstein distance per feature", ["feature"]
)
FEATURE_NULL_GAUGE = Gauge("streamguard_feature_null_rate", "Null/NaN rate per feature", ["feature"])
FEATURE_OOR_GAUGE = Gauge("streamguard_feature_oor_rate", "Out-of-range rate per feature", ["feature"])
PCA_RECON_Z_GAUGE = Gauge("streamguard_multivariate_pca_z", "Multivariate PCA reconstruction error z-score")
MMD_Z_GAUGE = Gauge("streamguard_multivariate_mmd_z", "Multivariate RBF-MMD z-score")
CBPE_ACC_GAUGE = Gauge("streamguard_cbpe_estimated_accuracy", "Label-free CBPE estimated accuracy")
CBPE_F1_GAUGE = Gauge("streamguard_cbpe_estimated_f1", "Label-free CBPE estimated F1")
CBPE_AUC_GAUGE = Gauge("streamguard_cbpe_estimated_roc_auc", "Label-free CBPE estimated ROC-AUC")
ATC_ACC_GAUGE = Gauge("streamguard_atc_estimated_accuracy", "Label-free ATC estimated accuracy")
REALIZED_ACC_GAUGE = Gauge("streamguard_realized_accuracy", "Realized accuracy from delayed ground-truth labels", ["model"])
REALIZED_F1_GAUGE = Gauge("streamguard_realized_f1", "Realized F1 from delayed ground-truth labels", ["model"])
ESTIMATION_GAP_GAUGE = Gauge("streamguard_estimation_gap_accuracy", "CBPE estimated minus realized accuracy")
LATENCY_P50_GAUGE = Gauge("streamguard_monitor_latency_p50_ms", "Rolling p50 inference latency (ms)")
LATENCY_P95_GAUGE = Gauge("streamguard_monitor_latency_p95_ms", "Rolling p95 inference latency (ms)")
LATENCY_P99_GAUGE = Gauge("streamguard_monitor_latency_p99_ms", "Rolling p99 inference latency (ms)")
STAGE_P95_GAUGE = Gauge("streamguard_monitor_stage_p95_ms", "Rolling p95 latency per stage (ms)", ["stage"])
SLO_BURN_GAUGE = Gauge("streamguard_slo_burn_rate", "Latency SLO error-budget burn rate", ["window"])
ERROR_RATE_GAUGE = Gauge("streamguard_monitor_error_rate", "Rolling inference error rate")
ROUTING_WEIGHT_CTRL = Gauge("streamguard_control_routing_weight", "Control-plane target routing weight", ["model"])
CIRCUIT_OPEN_GAUGE = Gauge("streamguard_circuit_breaker_open", "1 if autonomous remediation circuit breaker is open")
INCIDENTS_COUNTER = Counter("streamguard_incidents_total", "Total detected incidents", ["incident_type", "severity"])
REMEDIATIONS_COUNTER = Counter("streamguard_remediations_total", "Total autonomous remediations", ["action", "outcome"])
MTTR_HIST = Histogram("streamguard_incident_mttr_seconds", "Mean time to recovery in seconds", buckets=(2, 5, 10, 15, 25, 40, 60, 120))


class CanaryRequest(BaseModel):
    model_name: str
    initial_weight: float = 0.25


class MonitorService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.serving_url = os.getenv("SERVING_URL", f"http://localhost:{self.settings.serving_port}")
        self.profile = train_all_models(self.settings, force=False)
        ref_npz = np.load(self.settings.models_dir / "reference_arrays.npz", allow_pickle=True)
        pca_bundle = joblib.load(self.settings.models_dir / "pca_drift.joblib")

        self.drift_detector = DataDriftDetector(
            profile=self.profile,
            X_ref=ref_npz["X_ref"],
            X_ref_cont=ref_npz["X_ref_cont"],
            recon_err_ref=ref_npz["recon_err_ref"],
            pca_bundle=pca_bundle,
        )
        champ_m = self.profile["models"]["champion"]
        self.perf_monitor = PerformanceMonitor(
            baseline_accuracy=float(champ_m["accuracy"]),
            baseline_entropy=float(champ_m["mean_entropy"]),
            atc_threshold=float(champ_m["atc_threshold"]),
        )
        self.latency_monitor = LatencySLOMonitor(
            slo_p95_ms=self.settings.slo_p95_latency_ms,
            slo_p99_ms=self.settings.slo_p99_latency_ms,
            slo_error_rate=self.settings.slo_error_rate,
        )
        self.rca = RootCauseAnalyzer(self.profile, self.latency_monitor._baseline_stage_p95)
        self.store = IncidentStore(self.settings.db_path)

        self.redis: aioredis.Redis | None = None
        self.recent_events: deque[dict[str, Any]] = deque(maxlen=self.settings.long_window_size)
        self.events_ingested: int = 0
        self.labels_ingested: int = 0
        self.last_drift: DataDriftResult | None = None
        self.last_perf: PerformanceSnapshot | None = None
        self.last_latency: LatencySLOSnapshot | None = None
        self._pending_policy_push: RoutingPolicy | None = None
        self._pending_reload_model: str | None = None
        self._tasks: list[asyncio.Task[Any]] = []
        self._loop: asyncio.AbstractEventLoop | None = None

        self.controller = RemediationController(
            settings=self.settings,
            profile=self.profile,
            rca=self.rca,
            apply_routing_cb=self._schedule_policy_push,
            notify_model_reload_cb=self._schedule_model_reload,
        )

    def _schedule_policy_push(self, policy: RoutingPolicy) -> None:
        self._pending_policy_push = policy
        for m_name, w in policy.weights.items():
            ROUTING_WEIGHT_CTRL.labels(model=m_name).set(w)

    def _schedule_model_reload(self, model_name: str) -> None:
        self._pending_reload_model = model_name

    async def _flush_control_actions(self) -> None:
        if self._pending_reload_model is not None:
            model_name = self._pending_reload_model
            self._pending_reload_model = None
            try:
                async with httpx.AsyncClient(timeout=3.0) as client:
                    await client.post(f"{self.serving_url}/admin/reload")
                logger.info("Triggered Serving Gateway reload for %s", model_name)
            except Exception as exc:
                logger.warning("Failed to notify serving reload: %s", exc)

        if self._pending_policy_push is not None and self.redis is not None:
            pol = self._pending_policy_push
            self._pending_policy_push = None
            await self.redis.set(self.settings.routing_key, pol.model_dump_json())

    async def _ensure_groups(self) -> None:
        if self.redis is None:
            return
        for stream in (self.settings.predictions_stream, self.settings.labels_stream):
            try:
                await self.redis.xgroup_create(
                    name=stream,
                    groupname=self.settings.monitor_group,
                    id="$",
                    mkstream=True,
                )
            except Exception as exc:
                if "BUSYGROUP" not in str(exc):
                    logger.warning("Group create note on %s: %s", stream, exc)

    async def _consume_loop(self) -> None:
        consumer_name = f"mon-{os.getpid()}"
        while True:
            try:
                if self.redis is None:
                    await asyncio.sleep(0.5)
                    continue
                res = await self.redis.xreadgroup(
                    groupname=self.settings.monitor_group,
                    consumername=consumer_name,
                    streams={
                        self.settings.predictions_stream: ">",
                        self.settings.labels_stream: ">",
                    },
                    count=250,
                    block=200,
                )
                if not res:
                    continue
                now = time.time()
                for stream_name, entries in res:
                    ack_ids = []
                    for msg_id, fields in entries:
                        ack_ids.append(msg_id)
                        payload = json.loads(fields["payload"])
                        if stream_name == self.settings.predictions_stream:
                            self.events_ingested += 1
                            lag_ms = max(0.0, (now - float(payload["timestamp"])) * 1000.0)
                            MONITOR_LAG_MS.observe(lag_ms)
                            self.recent_events.append(payload)
                            self.latency_monitor.record(payload)
                            if not payload.get("is_error", False):
                                self.drift_detector.update_streaming(payload["features"])
                                self.perf_monitor.record_prediction(payload)
                        else:
                            self.labels_ingested += 1
                            self.perf_monitor.record_label(
                                request_id=payload["request_id"],
                                true_label=int(payload["true_label"]),
                                label_ts=float(payload.get("timestamp", now)),
                            )
                    if ack_ids:
                        await self.redis.xack(stream_name, self.settings.monitor_group, *ack_ids)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Consumer loop error: %s", exc)
                await asyncio.sleep(0.5)

    def _export_prometheus(
        self,
        drift: DataDriftResult | None,
        perf: PerformanceSnapshot | None,
        latency: LatencySLOSnapshot | None,
    ) -> None:
        if drift is not None:
            for col in FEATURE_COLUMNS:
                u = drift.univariate.get(col, {})
                q = drift.quality.get(col, {})
                FEATURE_PSI_GAUGE.labels(feature=col).set(u.get("psi", 0.0))
                FEATURE_W1_GAUGE.labels(feature=col).set(u.get("wasserstein_norm", 0.0))
                FEATURE_NULL_GAUGE.labels(feature=col).set(q.get("null_rate", 0.0))
                FEATURE_OOR_GAUGE.labels(feature=col).set(q.get("oor_rate", 0.0))
            PCA_RECON_Z_GAUGE.set(drift.multivariate.get("pca_recon_z", 0.0))
            MMD_Z_GAUGE.set(drift.multivariate.get("mmd_z", 0.0))

        if perf is not None:
            CBPE_ACC_GAUGE.set(perf.estimated_cbpe.get("accuracy", 0.0))
            CBPE_F1_GAUGE.set(perf.estimated_cbpe.get("f1", 0.0))
            CBPE_AUC_GAUGE.set(perf.estimated_cbpe.get("roc_auc", 0.5))
            ATC_ACC_GAUGE.set(perf.estimated_atc_accuracy)
            if perf.realized_global is not None:
                REALIZED_ACC_GAUGE.labels(model="global").set(perf.realized_global["accuracy"])
                REALIZED_F1_GAUGE.labels(model="global").set(perf.realized_global["f1"])
            for m_name, m_val in perf.realized_by_model.items():
                REALIZED_ACC_GAUGE.labels(model=m_name).set(m_val["accuracy"])
                REALIZED_F1_GAUGE.labels(model=m_name).set(m_val["f1"])
            if perf.estimation_gap_accuracy is not None:
                ESTIMATION_GAP_GAUGE.set(perf.estimation_gap_accuracy)

        if latency is not None:
            LATENCY_P50_GAUGE.set(latency.global_p50_ms)
            LATENCY_P95_GAUGE.set(latency.global_p95_ms)
            LATENCY_P99_GAUGE.set(latency.global_p99_ms)
            SLO_BURN_GAUGE.labels(window="fast").set(latency.fast_burn_rate)
            SLO_BURN_GAUGE.labels(window="slow").set(latency.slow_burn_rate)
            ERROR_RATE_GAUGE.set(latency.error_rate)
            for st in STAGES:
                STAGE_P95_GAUGE.labels(stage=st).set(latency.by_stage_p95.get(st, 0.0))

        CIRCUIT_OPEN_GAUGE.set(1.0 if self.controller.circuit_open else 0.0)
        all_models = set(["champion", "fallback_robust", "challenger_bad"] + list(self.controller.policy.weights.keys()))
        for m in all_models:
            ROUTING_WEIGHT_CTRL.labels(model=m).set(self.controller.policy.weights.get(m, 0.0))

    async def _eval_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(self.settings.eval_interval_s)
                now = time.time()
                latency = self.latency_monitor.evaluate(now)
                self.last_latency = latency

                # Only evaluate statistical drift/CBPE once enough fresh non-error events exist
                non_err = [e for e in self.recent_events if not e.get("is_error", False)]
                short_ev = non_err[-self.settings.short_window_size :]

                drift: DataDriftResult | None = None
                perf: PerformanceSnapshot | None = None
                if len(short_ev) >= self.settings.min_samples_for_eval:
                    raw_feats = [e["features"] for e in short_ev]
                    drift = self.drift_detector.evaluate_window(raw_feats, timestamp=now, compute_mmd=True)
                    probs = np.array([float(e["probability"]) for e in short_ev], dtype=np.float64)
                    primary = max(self.controller.policy.weights, key=self.controller.policy.weights.get)  # type: ignore[arg-type]
                    perf = self.perf_monitor.evaluate(probs, timestamp=now, active_primary_model=primary)
                    self.last_drift = drift
                    self.last_perf = perf

                self._export_prometheus(drift, perf, latency)

                # Step the autonomous remediation control plane
                updated_incs, audits = self.controller.step(
                    now=now,
                    drift=drift,
                    perf=perf,
                    latency=latency,
                    recent_events=list(self.recent_events),
                    labeled_obs=self.perf_monitor.get_labeled_window(),
                    retrain_buffer=self.perf_monitor.get_retrain_buffer(),
                    latency_since_fn=self.latency_monitor.metrics_since,
                )
                for inc in updated_incs:
                    self.store.upsert_incident(inc)
                    if inc.status in (IncidentStatus.OPEN, IncidentStatus.VERIFYING, IncidentStatus.SUPPRESSED):
                        INCIDENTS_COUNTER.labels(
                            incident_type=inc.incident_type.value, severity=inc.severity.value
                        ).inc()
                    if inc.status == IncidentStatus.RESOLVED and inc.mttr_s is not None:
                        MTTR_HIST.observe(inc.mttr_s)
                for a in audits:
                    self.store.add_audit(a)
                    REMEDIATIONS_COUNTER.labels(action=a.action, outcome=a.outcome).inc()

                await self._flush_control_actions()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.exception("Evaluation loop error: %s", exc)
                await asyncio.sleep(0.5)

    async def reset_state(self, clear_history: bool = False) -> RoutingPolicy:
        now = time.time()
        self.recent_events.clear()
        self.drift_detector.reset_streaming()
        self.perf_monitor.reset_for_model(None)
        self.latency_monitor.reset()
        self.last_drift = None
        self.last_perf = None
        self.last_latency = None
        policy, entry = self.controller.reset(now)
        if clear_history:
            self.store.clear_all()
        self.store.add_audit(entry)
        await self._flush_control_actions()
        return policy


monitor = MonitorService()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        monitor.redis = aioredis.from_url(monitor.settings.redis_url, decode_responses=True)
        await monitor.redis.ping()
        await monitor._ensure_groups()
        await monitor.redis.set(
            monitor.settings.routing_key, monitor.controller.policy.model_dump_json()
        )
    except Exception as exc:
        logger.warning("Monitor Redis connection warning: %s", exc)
        monitor.redis = None

    monitor._tasks = [
        asyncio.create_task(monitor._consume_loop()),
        asyncio.create_task(monitor._eval_loop()),
    ]
    try:
        yield
    finally:
        for t in monitor._tasks:
            t.cancel()
        if monitor.redis is not None:
            await monitor.redis.aclose()
        monitor.store.close()


app = FastAPI(title="StreamGuard Monitor & Control Plane", version="0.1.0", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
async def console() -> str:
    return CONSOLE_HTML


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "redis_connected": monitor.redis is not None,
        "events_ingested": monitor.events_ingested,
        "labels_ingested": monitor.labels_ingested,
    }


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/api/state")
async def api_state() -> dict[str, Any]:
    return {
        "timestamp": time.time(),
        "events_ingested": monitor.events_ingested,
        "labels_ingested": monitor.labels_ingested,
        "window_size": len(monitor.recent_events),
        "routing": monitor.controller.policy.model_dump(),
        "circuit_open": monitor.controller.circuit_open,
        "circuit_reason": monitor.controller.circuit_reason,
        "drift": {
            "univariate": monitor.last_drift.univariate,
            "quality": monitor.last_drift.quality,
            "multivariate": monitor.last_drift.multivariate,
            "drifted_features": monitor.last_drift.drifted_features,
            "corrupted_features": monitor.last_drift.corrupted_features,
            "regime_info": monitor.last_drift.regime_info,
            "is_data_drift": monitor.last_drift.is_data_drift,
            "is_pipeline_failure": monitor.last_drift.is_pipeline_failure,
            "is_recurring_regime": monitor.last_drift.is_recurring_regime,
        }
        if monitor.last_drift
        else None,
        "performance": {
            "estimated_cbpe": monitor.last_perf.estimated_cbpe,
            "estimated_atc_accuracy": monitor.last_perf.estimated_atc_accuracy,
            "entropy_proxy": monitor.last_perf.entropy_proxy,
            "realized_global": monitor.last_perf.realized_global,
            "realized_by_model": monitor.last_perf.realized_by_model,
            "estimation_gap_accuracy": monitor.last_perf.estimation_gap_accuracy,
            "is_concept_drift": monitor.last_perf.is_concept_drift,
            "labeled_count_window": monitor.last_perf.labeled_count_window,
            "mean_label_delay_s": monitor.last_perf.mean_label_delay_s,
        }
        if monitor.last_perf
        else None,
        "latency": {
            "rps": monitor.last_latency.rps,
            "global_p50_ms": monitor.last_latency.global_p50_ms,
            "global_p95_ms": monitor.last_latency.global_p95_ms,
            "global_p99_ms": monitor.last_latency.global_p99_ms,
            "error_rate": monitor.last_latency.error_rate,
            "fast_burn_rate": monitor.last_latency.fast_burn_rate,
            "slow_burn_rate": monitor.last_latency.slow_burn_rate,
            "by_model": monitor.last_latency.by_model,
            "by_stage_p95": monitor.last_latency.by_stage_p95,
            "culprit_model": monitor.last_latency.culprit_model,
            "culprit_stage": monitor.last_latency.culprit_stage,
        }
        if monitor.last_latency
        else None,
    }


@app.get("/api/incidents")
async def api_incidents(limit: int = 50) -> list[dict[str, Any]]:
    return monitor.store.list_incidents(limit=limit)


@app.get("/api/incidents/{incident_id}")
async def api_incident_detail(incident_id: str) -> dict[str, Any]:
    inc = monitor.store.get_incident(incident_id)
    if inc is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    return inc


@app.get("/api/audit")
async def api_audit(limit: int = 100) -> list[dict[str, Any]]:
    return monitor.store.list_audit(limit=limit)


@app.post("/api/canary/start")
async def api_start_canary(req: CanaryRequest) -> RoutingPolicy:
    policy, entry = monitor.controller.start_canary(req.model_name, req.initial_weight)
    monitor.store.add_audit(entry)
    await monitor._flush_control_actions()
    return policy


@app.post("/api/reset")
async def api_reset(clear_history: bool = False) -> RoutingPolicy:
    return await monitor.reset_state(clear_history=clear_history)
