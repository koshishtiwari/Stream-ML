"""High-throughput Inference Gateway with stage-level instrumentation and non-blocking Redis Streams telemetry."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import joblib
import numpy as np
import redis.asyncio as aioredis
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from streamguard.common.config import FEATURE_COLUMNS, get_settings
from streamguard.common.schemas import (
    FaultConfig,
    LabelBatchRequest,
    PredictRequest,
    PredictResponse,
    RoutingPolicy,
    StageLatencies,
)
from streamguard.models.train import train_all_models
from streamguard.models.wrapper import CalibratedModel

logger = logging.getLogger("streamguard.serving")

# Prometheus metrics exposed by Serving Gateway
REQ_COUNTER = Counter(
    "streamguard_requests_total",
    "Total inference requests served",
    ["model", "status"],
)
STAGE_LATENCY = Histogram(
    "streamguard_stage_latency_ms",
    "Inference pipeline stage latency in milliseconds",
    ["model", "stage"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 25.0, 50.0, 100.0, 250.0),
)
TOTAL_LATENCY = Histogram(
    "streamguard_inference_latency_ms",
    "End-to-end inference latency in milliseconds",
    ["model"],
    buckets=(0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 25.0, 40.0, 75.0, 150.0, 300.0),
)
ROUTING_WEIGHT_GAUGE = Gauge(
    "streamguard_serving_routing_weight",
    "Active traffic routing weight in Serving Gateway",
    ["model"],
)
TELEMETRY_DROPPED = Counter(
    "streamguard_telemetry_dropped_total",
    "Telemetry events dropped due to queue backpressure",
)
TELEMETRY_QUEUE_DEPTH = Gauge(
    "streamguard_telemetry_queue_depth",
    "Current async telemetry buffer depth",
)


class ServingState:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.models: dict[str, CalibratedModel] = {}
        self.policy = RoutingPolicy(weights={"champion": 1.0}, updated_at=time.time())
        self.faults = FaultConfig()
        self.telemetry_enabled: bool = self.settings.telemetry_enabled
        self.redis: aioredis.Redis | None = None
        self.pred_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=10_000)
        self.label_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=10_000)
        self._tasks: list[asyncio.Task[Any]] = []

    def load_models(self) -> list[str]:
        train_all_models(self.settings, force=False)
        loaded: list[str] = []
        for path in sorted(self.settings.models_dir.glob("*.joblib")):
            if path.stem == "pca_drift":
                continue
            model = joblib.load(path)
            if isinstance(model, CalibratedModel):
                self.models[path.stem] = model
                loaded.append(path.stem)
        return loaded

    def ensure_model_loaded(self, model_name: str) -> bool:
        if model_name in self.models:
            return True
        path = self.settings.models_dir / f"{model_name}.joblib"
        if path.exists():
            model = joblib.load(path)
            if isinstance(model, CalibratedModel):
                self.models[model_name] = model
                return True
        return False

    def select_model(self, force_model: str | None = None) -> str:
        if force_model and self.ensure_model_loaded(force_model):
            return force_model
        weights = self.policy.weights
        valid_items = [(m, w) for m, w in weights.items() if w > 0 and self.ensure_model_loaded(m)]
        if not valid_items:
            return "champion" if "champion" in self.models else next(iter(self.models))
        names, probs = zip(*valid_items)
        total = sum(probs)
        r = random.random() * total
        acc = 0.0
        for name, w in zip(names, probs):
            acc += w
            if r <= acc:
                return name
        return names[-1]

    async def _flush_loop(self) -> None:
        """Non-blocking background batch flusher to Redis Streams (minimizes hot-path overhead)."""
        while True:
            try:
                await asyncio.sleep(0.04)
                TELEMETRY_QUEUE_DEPTH.set(self.pred_queue.qsize())
                if self.redis is None:
                    continue

                pred_batch: list[dict[str, Any]] = []
                while len(pred_batch) < 100 and not self.pred_queue.empty():
                    pred_batch.append(self.pred_queue.get_nowait())

                label_batch: list[dict[str, Any]] = []
                while len(label_batch) < 200 and not self.label_queue.empty():
                    label_batch.append(self.label_queue.get_nowait())

                if not pred_batch and not label_batch:
                    continue

                pipe = self.redis.pipeline(transaction=False)
                for ev in pred_batch:
                    pipe.xadd(
                        self.settings.predictions_stream,
                        {"payload": json.dumps(ev)},
                        maxlen=self.settings.stream_maxlen,
                        approximate=True,
                    )
                for ev in label_batch:
                    pipe.xadd(
                        self.settings.labels_stream,
                        {"payload": json.dumps(ev)},
                        maxlen=self.settings.stream_maxlen,
                        approximate=True,
                    )
                await pipe.execute()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Telemetry flush warning: %s", exc)
                await asyncio.sleep(0.25)

    async def _policy_sync_loop(self) -> None:
        """Hot-reload routing policy and fault config from Redis every 250ms (zero hot-path RTT)."""
        while True:
            try:
                await asyncio.sleep(0.25)
                if self.redis is None:
                    continue
                raw_pol = await self.redis.get(self.settings.routing_key)
                if raw_pol:
                    new_pol = RoutingPolicy.model_validate_json(raw_pol)
                    if new_pol.version != self.policy.version or new_pol.weights != self.policy.weights:
                        for m in new_pol.weights:
                            self.ensure_model_loaded(m)
                        self.policy = new_pol
                raw_fault = await self.redis.get(self.settings.fault_config_key)
                if raw_fault:
                    self.faults = FaultConfig.model_validate_json(raw_fault)

                # Update Prometheus routing weight gauges
                for m_name in set(list(self.models.keys()) + list(self.policy.weights.keys())):
                    ROUTING_WEIGHT_GAUGE.labels(model=m_name).set(self.policy.weights.get(m_name, 0.0))
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Policy sync warning: %s", exc)
                await asyncio.sleep(0.5)


state = ServingState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    loaded = state.load_models()
    logger.info("Serving Gateway loaded models: %s", loaded)
    try:
        state.redis = aioredis.from_url(state.settings.redis_url, decode_responses=True)
        await state.redis.ping()
        # Publish initial routing policy if none exists
        if not await state.redis.exists(state.settings.routing_key):
            await state.redis.set(state.settings.routing_key, state.policy.model_dump_json())
    except Exception as exc:
        logger.warning("Redis unavailable at startup (%s); running without remote sync", exc)
        state.redis = None

    state._tasks = [
        asyncio.create_task(state._flush_loop()),
        asyncio.create_task(state._policy_sync_loop()),
    ]
    try:
        yield
    finally:
        for t in state._tasks:
            t.cancel()
        if state.redis is not None:
            await state.redis.aclose()


app = FastAPI(title="StreamGuard Inference Gateway", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "models": sorted(state.models.keys()),
        "routing": state.policy.model_dump(),
        "telemetry_enabled": state.telemetry_enabled,
        "redis_connected": state.redis is not None,
    }


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/routing")
async def get_routing() -> RoutingPolicy:
    return state.policy


@app.post("/admin/faults")
async def set_faults(cfg: FaultConfig) -> FaultConfig:
    state.faults = cfg
    if state.redis is not None:
        await state.redis.set(state.settings.fault_config_key, cfg.model_dump_json())
    return cfg


@app.post("/admin/reload")
async def reload_models() -> dict[str, Any]:
    loaded = state.load_models()
    return {"loaded_models": loaded}


@app.post("/admin/telemetry")
async def set_telemetry(enabled: bool) -> dict[str, bool]:
    state.telemetry_enabled = enabled
    return {"telemetry_enabled": state.telemetry_enabled}


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest) -> PredictResponse:
    t_start = time.perf_counter_ns()
    req_id = req.request_id or uuid.uuid4().hex
    now = req.timestamp or time.time()

    # Stage 1: Validation & routing selection
    t_val0 = time.perf_counter_ns()
    if not isinstance(req.features, dict) or len(req.features) == 0:
        REQ_COUNTER.labels(model="unknown", status="400").inc()
        raise HTTPException(status_code=400, detail="Empty feature payload")
    model_name = state.select_model(req.force_model)
    model = state.models[model_name]

    # Optional chaos latency injection on validation stage
    if (
        state.faults.extra_latency_ms > 0
        and state.faults.latency_target_stage == "validation"
        and state.faults.latency_target_model in (model_name, "all")
    ):
        await asyncio.sleep(state.faults.extra_latency_ms / 1000.0)
    validation_ms = (time.perf_counter_ns() - t_val0) / 1e6

    # Optional chaos error injection
    if (
        state.faults.error_rate > 0
        and state.faults.error_target_model in (model_name, "all")
        and random.random() < state.faults.error_rate
    ):
        total_ms = (time.perf_counter_ns() - t_start) / 1e6
        REQ_COUNTER.labels(model=model_name, status="500").inc()
        if state.telemetry_enabled:
            err_ev = {
                "request_id": req_id,
                "timestamp": now,
                "model_version": model_name,
                "prediction": 0,
                "probability": 0.5,
                "features": req.features,
                "is_error": True,
                "stage_latencies_ms": {
                    "validation_ms": round(validation_ms, 4),
                    "feature_prep_ms": 0.0,
                    "inference_ms": 0.0,
                    "telemetry_enqueue_ms": 0.0,
                    "total_ms": round(total_ms, 4),
                },
            }
            try:
                state.pred_queue.put_nowait(err_ev)
            except asyncio.QueueFull:
                TELEMETRY_DROPPED.inc()
        raise HTTPException(status_code=500, detail=f"Injected inference failure on {model_name}")

    # Stage 2: Feature preparation (imputation + optional clipping)
    t_prep0 = time.perf_counter_ns()
    vec, missing_cnt, clipped_cnt = model.prepare_vector(req.features)
    if (
        state.faults.extra_latency_ms > 0
        and state.faults.latency_target_stage == "feature_prep"
        and state.faults.latency_target_model in (model_name, "all")
    ):
        await asyncio.sleep(state.faults.extra_latency_ms / 1000.0)
    feature_prep_ms = (time.perf_counter_ns() - t_prep0) / 1e6

    # Stage 3: Model inference
    t_inf0 = time.perf_counter_ns()
    pred, prob = model.predict_one(vec)
    if (
        state.faults.extra_latency_ms > 0
        and state.faults.latency_target_stage == "inference"
        and state.faults.latency_target_model in (model_name, "all")
    ):
        await asyncio.sleep(state.faults.extra_latency_ms / 1000.0)
    inference_ms = (time.perf_counter_ns() - t_inf0) / 1e6

    # Stage 4: Non-blocking telemetry enqueue
    t_tel0 = time.perf_counter_ns()
    pre_total_ms = (t_tel0 - t_start) / 1e6
    if state.telemetry_enabled:
        # Sanitize NaN/Inf to None so JSON serialization is strictly RFC 8259 compliant
        clean_feats = {}
        for col in FEATURE_COLUMNS:
            v = req.features.get(col)
            if isinstance(v, float) and not np.isfinite(v):
                clean_feats[col] = None
            else:
                clean_feats[col] = v
        telemetry_ev = {
            "request_id": req_id,
            "timestamp": now,
            "model_version": model_name,
            "prediction": pred,
            "probability": round(prob, 6),
            "features": clean_feats,
            "missing_count": missing_cnt,
            "clipped_count": clipped_cnt,
            "is_error": False,
            "stage_latencies_ms": {
                "validation_ms": round(validation_ms, 4),
                "feature_prep_ms": round(feature_prep_ms, 4),
                "inference_ms": round(inference_ms, 4),
                "telemetry_enqueue_ms": 0.0,
                "total_ms": round(pre_total_ms, 4),
            },
        }
        try:
            state.pred_queue.put_nowait(telemetry_ev)
        except asyncio.QueueFull:
            TELEMETRY_DROPPED.inc()
    telemetry_enqueue_ms = (time.perf_counter_ns() - t_tel0) / 1e6
    total_ms = (time.perf_counter_ns() - t_start) / 1e6

    if state.telemetry_enabled:
        telemetry_ev["stage_latencies_ms"]["telemetry_enqueue_ms"] = round(telemetry_enqueue_ms, 4)
        telemetry_ev["stage_latencies_ms"]["total_ms"] = round(total_ms, 4)

    # Record Prometheus metrics
    REQ_COUNTER.labels(model=model_name, status="200").inc()
    TOTAL_LATENCY.labels(model=model_name).observe(total_ms)
    STAGE_LATENCY.labels(model=model_name, stage="validation").observe(validation_ms)
    STAGE_LATENCY.labels(model=model_name, stage="feature_prep").observe(feature_prep_ms)
    STAGE_LATENCY.labels(model=model_name, stage="inference").observe(inference_ms)
    STAGE_LATENCY.labels(model=model_name, stage="telemetry_enqueue").observe(telemetry_enqueue_ms)

    return PredictResponse(
        request_id=req_id,
        model_version=model_name,
        prediction=pred,
        probability=round(prob, 6),
        stage_latencies_ms=StageLatencies(
            validation_ms=round(validation_ms, 4),
            feature_prep_ms=round(feature_prep_ms, 4),
            inference_ms=round(inference_ms, 4),
            telemetry_enqueue_ms=round(telemetry_enqueue_ms, 4),
            total_ms=round(total_ms, 4),
        ),
        degraded_mode=state.policy.feature_fallback_mode,
        timestamp=now,
    )


@app.post("/labels")
async def ingest_labels(batch: LabelBatchRequest) -> dict[str, int]:
    now = time.time()
    accepted = 0
    for item in batch.labels:
        ev = {
            "request_id": item.request_id,
            "true_label": int(item.true_label),
            "timestamp": item.timestamp or now,
        }
        try:
            state.label_queue.put_nowait(ev)
            accepted += 1
        except asyncio.QueueFull:
            TELEMETRY_DROPPED.inc()
    return {"accepted": accepted}
