"""Live platform performance, observability overhead, scalability, and resource benchmark."""

from __future__ import annotations

import concurrent.futures
import http.client
import json
import re
import subprocess
import time
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from streamguard.common.config import FEATURE_COLUMNS, Settings
from streamguard.detectors.data_drift import DataDriftDetector
from streamguard.models.dataset import get_elec2_splits
from streamguard.models.train import train_all_models


def _run_load(
    host: str,
    port: int,
    bodies: list[bytes],
    concurrency: int,
    duration_s: float = 5.0,
) -> dict[str, Any]:
    """Threaded HTTP keep-alive load generator (avoids single-event-loop httpx client bottlenecks)."""
    n_b = len(bodies)
    hdrs = {"Content-Type": "application/json"}
    stop_at = time.perf_counter() + duration_s

    def worker(worker_id: int) -> tuple[list[float], list[float], list[float], int]:
        conn = http.client.HTTPConnection(host, port, timeout=10.0)
        lats: list[float] = []
        inf_lats: list[float] = []
        enq_lats: list[float] = []
        errs = 0
        i = worker_id * 17
        while time.perf_counter() < stop_at:
            t0 = time.perf_counter()
            try:
                conn.request("POST", "/predict", body=bodies[i % n_b], headers=hdrs)
                resp = conn.getresponse()
                raw = resp.read()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status == 200:
                    data = json.loads(raw)
                    lats.append(dt_ms)
                    st = data["stage_latencies_ms"]
                    inf_lats.append(float(st["inference_ms"]))
                    enq_lats.append(float(st["telemetry_enqueue_ms"]))
                else:
                    errs += 1
            except Exception:
                errs += 1
                try:
                    conn.close()
                except Exception:
                    pass
                conn = http.client.HTTPConnection(host, port, timeout=10.0)
            i += 1
        conn.close()
        return lats, inf_lats, enq_lats, errs

    t_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        results = list(ex.map(worker, range(concurrency)))
    actual_dur = time.perf_counter() - t_start

    latencies: list[float] = []
    stage_infer: list[float] = []
    stage_enqueue: list[float] = []
    errors = 0
    for lats, infs, enqs, errs in results:
        latencies.extend(lats)
        stage_infer.extend(infs)
        stage_enqueue.extend(enqs)
        errors += errs

    arr = np.asarray(latencies, dtype=np.float64)
    return {
        "concurrency": concurrency,
        "requests": len(latencies),
        "errors": errors,
        "duration_s": round(actual_dur, 3),
        "rps": round(len(latencies) / max(actual_dur, 1e-6), 1),
        "p50_ms": round(float(np.percentile(arr, 50)), 2) if len(arr) else 0.0,
        "p95_ms": round(float(np.percentile(arr, 95)), 2) if len(arr) else 0.0,
        "p99_ms": round(float(np.percentile(arr, 99)), 2) if len(arr) else 0.0,
        "mean_inference_ms": round(float(np.mean(stage_infer)), 3) if stage_infer else 0.0,
        "mean_telemetry_enqueue_ms": round(float(np.mean(stage_enqueue)), 4) if stage_enqueue else 0.0,
    }


def _http_post(host: str, port: int, path: str, payload: dict[str, Any] | None = None) -> None:
    conn = http.client.HTTPConnection(host, port, timeout=10.0)
    body = json.dumps(payload).encode() if payload is not None else b""
    hdrs = {"Content-Type": "application/json"} if payload is not None else {}
    conn.request("POST", path, body=body, headers=hdrs)
    conn.getresponse().read()
    conn.close()


def _http_get_text(host: str, port: int, path: str) -> str:
    conn = http.client.HTTPConnection(host, port, timeout=10.0)
    conn.request("GET", path)
    resp = conn.getresponse()
    txt = resp.read().decode()
    conn.close()
    return txt


def _parse_prom_histogram_quantile(metrics_text: str, metric_name: str, q: float) -> float | None:
    buckets: list[tuple[float, float]] = []
    pattern = re.compile(rf'^{re.escape(metric_name)}_bucket\{{.*le="([^"]+)"\}}\s+([0-9eE.+\-]+)$')
    for line in metrics_text.splitlines():
        m = pattern.match(line.strip())
        if m:
            le_str, val_str = m.groups()
            le = float("inf") if le_str == "+Inf" else float(le_str)
            buckets.append((le, float(val_str)))
    if not buckets:
        return None
    buckets.sort(key=lambda x: x[0])
    total = buckets[-1][1]
    if total <= 0:
        return None
    target = q * total
    prev_le, prev_cnt = 0.0, 0.0
    for le, cnt in buckets:
        if cnt >= target:
            if le == float("inf"):
                return prev_le
            frac = (target - prev_cnt) / max(cnt - prev_cnt, 1e-9)
            return round(prev_le + frac * (le - prev_le), 2)
        prev_le, prev_cnt = le, cnt
    return None


def _capture_docker_stats() -> list[dict[str, str]]:
    try:
        out = subprocess.check_output(
            [
                "docker",
                "stats",
                "--no-stream",
                "--format",
                "{{.Name}}|{{.CPUPerc}}|{{.MemUsage}}|{{.MemPerc}}",
            ],
            text=True,
            timeout=10,
        )
        rows = []
        for line in out.strip().splitlines():
            parts = line.split("|")
            if len(parts) == 4 and "stream" in parts[0].lower():
                rows.append(
                    {
                        "container": parts[0],
                        "cpu_pct": parts[1],
                        "mem_usage": parts[2],
                        "mem_pct": parts[3],
                    }
                )
        return rows
    except Exception as exc:
        return [{"error": str(exc)}]


def _benchmark_detector_scalability(settings: Settings) -> list[dict[str, Any]]:
    profile = train_all_models(settings, force=False)
    ref_npz = np.load(settings.models_dir / "reference_arrays.npz", allow_pickle=True)
    pca_bundle = joblib.load(settings.models_dir / "pca_drift.joblib")
    splits = get_elec2_splits(settings)
    rows = splits.stream[list(FEATURE_COLUMNS)].to_dict(orient="records")

    det = DataDriftDetector(
        profile=profile,
        X_ref=ref_npz["X_ref"],
        X_ref_cont=ref_npz["X_ref_cont"],
        recon_err_ref=ref_npz["recon_err_ref"],
        pca_bundle=pca_bundle,
    )

    scalability = []
    for win_size in (100, 200, 500, 1000, 2000):
        sample = rows[:win_size]
        t_no_mmd = []
        for _ in range(10):
            t0 = time.perf_counter()
            det.evaluate_window(sample, timestamp=0.0, compute_mmd=False)
            t_no_mmd.append((time.perf_counter() - t0) * 1000.0)
        t_with_mmd = []
        for _ in range(10):
            t0 = time.perf_counter()
            det.evaluate_window(sample, timestamp=0.0, compute_mmd=True)
            t_with_mmd.append((time.perf_counter() - t0) * 1000.0)

        scalability.append(
            {
                "window_size": win_size,
                "ms_without_mmd": round(float(np.median(t_no_mmd)), 2),
                "ms_with_mmd": round(float(np.median(t_with_mmd)), 2),
            }
        )
    return scalability


def run_benchmarks(
    serving_host: str = "localhost",
    serving_port: int = 8000,
    monitor_host: str = "localhost",
    monitor_port: int = 8001,
) -> dict[str, Any]:
    settings = Settings()
    splits = get_elec2_splits(settings)
    payloads = splits.stream[list(FEATURE_COLUMNS)].iloc[:500].to_dict(orient="records")
    bodies = [json.dumps({"features": p}).encode() for p in payloads]

    # Reset faults and routing cleanly to 100% champion
    _http_post(
        serving_host,
        serving_port,
        "/admin/faults",
        {
            "extra_latency_ms": 0.0,
            "latency_target_stage": "inference",
            "latency_target_model": "champion",
            "error_rate": 0.0,
            "error_target_model": "champion",
        },
    )
    _http_post(monitor_host, monitor_port, "/api/reset")
    time.sleep(1.0)

    # Warm-up
    _run_load(serving_host, serving_port, bodies, concurrency=4, duration_s=2.0)

    # 1. Observability Overhead A/B Test (Telemetry OFF vs ON)
    overhead_ab: list[dict[str, Any]] = []
    for conc in (1, 8, 16):
        _http_post(serving_host, serving_port, "/admin/telemetry?enabled=false")
        time.sleep(0.3)
        res_off = _run_load(serving_host, serving_port, bodies, concurrency=conc, duration_s=5.0)

        _http_post(serving_host, serving_port, "/admin/telemetry?enabled=true")
        time.sleep(0.3)
        res_on = _run_load(serving_host, serving_port, bodies, concurrency=conc, duration_s=5.0)

        rps_overhead = (res_off["rps"] - res_on["rps"]) / max(res_off["rps"], 1e-6) * 100.0
        p95_delta_ms = res_on["p95_ms"] - res_off["p95_ms"]
        overhead_ab.append(
            {
                "concurrency": conc,
                "telemetry_off": res_off,
                "telemetry_on": res_on,
                "rps_overhead_pct": round(rps_overhead, 2),
                "p95_delta_ms": round(p95_delta_ms, 2),
            }
        )

    # 2. Scalability Concurrency Sweep (Telemetry ON)
    _http_post(serving_host, serving_port, "/admin/telemetry?enabled=true")
    concurrency_sweep: list[dict[str, Any]] = []
    for conc in (1, 4, 8, 16, 32, 64):
        res = _run_load(serving_host, serving_port, bodies, concurrency=conc, duration_s=5.0)
        concurrency_sweep.append(res)

    time.sleep(1.5)
    m_metrics = _http_get_text(monitor_host, monitor_port, "/metrics")
    lag_p50 = _parse_prom_histogram_quantile(m_metrics, "streamguard_monitoring_lag_ms", 0.50)
    lag_p95 = _parse_prom_histogram_quantile(m_metrics, "streamguard_monitoring_lag_ms", 0.95)

    docker_resources = _capture_docker_stats()
    detector_scaling = _benchmark_detector_scalability(settings)

    output = {
        "hardware": "Apple M4 (10-core, 16GB RAM, OrbStack Linux/ARM64 Docker)",
        "observability_overhead_ab": overhead_ab,
        "concurrency_sweep": concurrency_sweep,
        "monitoring_ingestion_lag_ms": {"p50": lag_p50, "p95": lag_p95},
        "detector_scalability": detector_scaling,
        "container_resources": docker_resources,
    }

    res_dir = settings.artifacts_dir / "results"
    chart_dir = settings.artifacts_dir / "charts"
    res_dir.mkdir(parents=True, exist_ok=True)
    chart_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "platform_benchmarks.json").write_text(json.dumps(output, indent=2))

    # Plot 3-panel benchmark chart
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=8)
        ax.title.set_color("#f8fafc")
        ax.xaxis.label.set_color("#cbd5e1")
        ax.yaxis.label.set_color("#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#334155")

    concs = [r["concurrency"] for r in concurrency_sweep]
    rpss = [r["rps"] for r in concurrency_sweep]
    p95s = [r["p95_ms"] for r in concurrency_sweep]
    p50s = [r["p50_ms"] for r in concurrency_sweep]

    ax1 = axes[0]
    ax1.plot(concs, rpss, marker="o", color="#38bdf8", linewidth=2.2, label="Throughput (RPS)")
    ax1.set_xlabel("Concurrent Clients")
    ax1.set_ylabel("Throughput (RPS)", color="#38bdf8")
    ax1.set_title("Serving Scalability (Telemetry ON)")
    ax1.grid(alpha=0.2, color="#94a3b8")
    ax1_r = ax1.twinx()
    ax1_r.plot(concs, p95s, marker="s", color="#fbbf24", linestyle="--", linewidth=2.0, label="p95 Latency (ms)")
    ax1_r.plot(concs, p50s, marker="^", color="#2dd4bf", linestyle=":", linewidth=1.8, label="p50 Latency (ms)")
    ax1_r.set_ylabel("Latency (ms)", color="#fbbf24")
    ax1_r.tick_params(colors="#fbbf24", labelsize=8)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, facecolor="#0f172a", labelcolor="#e2e8f0", fontsize=7.5, loc="upper left")

    ab_c = [str(r["concurrency"]) for r in overhead_ab]
    x = np.arange(len(ab_c))
    w = 0.35
    axes[1].bar(x - w / 2, [r["telemetry_off"]["rps"] for r in overhead_ab], width=w, label="Observability OFF", color="#94a3b8")
    axes[1].bar(x + w / 2, [r["telemetry_on"]["rps"] for r in overhead_ab], width=w, label="Observability ON", color="#2dd4bf")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"c={c}" for c in ab_c])
    axes[1].set_ylabel("Sustained Throughput (RPS)")
    axes[1].set_title("Observability Overhead (Async Redis Streams)")
    axes[1].legend(facecolor="#0f172a", labelcolor="#e2e8f0", fontsize=8)
    axes[1].grid(axis="y", alpha=0.2, color="#94a3b8")

    ws = [r["window_size"] for r in detector_scaling]
    axes[2].plot(ws, [r["ms_without_mmd"] for r in detector_scaling], marker="o", color="#2dd4bf", linewidth=2.2, label="Univariate + PCA Recon")
    axes[2].plot(ws, [r["ms_with_mmd"] for r in detector_scaling], marker="s", color="#f472b6", linewidth=2.2, label="+ RBF-Kernel MMD (cap=250)")
    axes[2].set_xlabel("Evaluation Window Size (samples)")
    axes[2].set_ylabel("Median Compute Time (ms)")
    axes[2].set_title("Monitor Engine Scaling vs Window Size")
    axes[2].legend(facecolor="#0f172a", labelcolor="#e2e8f0", fontsize=8)
    axes[2].grid(alpha=0.2, color="#94a3b8")

    fig.tight_layout()
    fig.savefig(chart_dir / "platform_benchmarks.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    print(json.dumps(output, indent=2))
    return output


if __name__ == "__main__":
    run_benchmarks()
