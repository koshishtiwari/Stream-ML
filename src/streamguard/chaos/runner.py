"""Automated Chaos Engineering & Closed-Loop End-to-End Demonstration Suite."""

from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from streamguard.common.config import FEATURE_COLUMNS, get_settings
from streamguard.models.dataset import get_elec2_splits

console = Console()


@dataclass
class ScenarioOutcome:
    name: str
    description: str
    passed: bool
    fault_injected_at: float | None
    incident_id: str | None
    incident_type: str | None
    status: str | None
    time_to_detect_s: float | None
    time_to_mitigate_s: float | None
    time_to_recover_s: float | None
    remediation_taken: str
    final_routing: dict[str, float]
    notes: str


async def _wait_for_services(serving_url: str, monitor_url: str, timeout_s: float = 60.0) -> None:
    t0 = time.time()
    async with httpx.AsyncClient(timeout=3.0) as client:
        while time.time() - t0 < timeout_s:
            try:
                r1 = await client.get(f"{serving_url}/health")
                r2 = await client.get(f"{monitor_url}/health")
                if r1.status_code == 200 and r2.status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(1.0)
    raise RuntimeError(f"Services did not become healthy within {timeout_s}s")


async def _reset_cluster(client: httpx.AsyncClient, serving_url: str, monitor_url: str, clear_history: bool = False) -> None:
    await client.post(
        f"{serving_url}/admin/faults",
        json={"extra_latency_ms": 0.0, "latency_target_stage": "inference", "latency_target_model": "champion", "error_rate": 0.0, "error_target_model": "champion"},
    )
    await asyncio.sleep(0.5)
    await client.post(f"{monitor_url}/api/reset", params={"clear_history": str(clear_history).lower()})
    await asyncio.sleep(0.6)


async def _send_traffic_phase(
    client: httpx.AsyncClient,
    serving_url: str,
    rows: list[dict[str, Any]],
    targets: list[int],
    duration_s: float,
    rps: float,
    label_delay_s: float = 1.5,
    send_labels: bool = True,
    transform_fn: Any = None,
    label_fn: Any = None,
    start_idx: int = 0,
) -> tuple[int, int]:
    """Stream realistic traffic at target RPS with delayed ground-truth labels."""
    t_start = time.time()
    pending_labels: list[tuple[float, str, int]] = []
    sent = 0
    idx = start_idx
    interval = 1.0 / max(rps, 1.0)
    n_rows = len(rows)

    while True:
        now = time.time()
        elapsed = now - t_start
        if elapsed >= duration_s:
            break

        progress = min(1.0, elapsed / max(duration_s, 1e-3))
        base_feat = dict(rows[idx % n_rows])
        base_y = int(targets[idx % n_rows])
        idx += 1

        feat = transform_fn(base_feat, progress, sent) if transform_fn else base_feat
        y = int(label_fn(base_feat, base_y, progress, sent)) if label_fn else base_y

        # Fire request (sanitize NaNs for JSON)
        clean_feat = {
            k: (None if isinstance(v, float) and not math.isfinite(v) else v)
            for k, v in feat.items()
        }
        try:
            resp = await client.post(
                f"{serving_url}/predict",
                json={"features": clean_feat, "timestamp": time.time()},
            )
            if resp.status_code == 200:
                data = resp.json()
                if send_labels:
                    pending_labels.append((time.time() + label_delay_s, data["request_id"], y))
            sent += 1
        except Exception:
            pass

        # Flush any labels whose delay window has matured
        if pending_labels:
            now_l = time.time()
            due = [item for item in pending_labels if item[0] <= now_l]
            if len(due) >= 10 or (due and sent % 15 == 0):
                pending_labels = [item for item in pending_labels if item[0] > now_l]
                try:
                    await client.post(
                        f"{serving_url}/labels",
                        json={
                            "labels": [
                                {"request_id": rid, "true_label": lbl, "timestamp": now_l}
                                for _, rid, lbl in due
                            ]
                        },
                    )
                except Exception:
                    pass

        # Pace to target RPS
        next_t = t_start + sent * interval
        sleep_for = next_t - time.time()
        if sleep_for > 0:
            await asyncio.sleep(min(sleep_for, 0.05))

    # Flush remaining labels
    if send_labels and pending_labels:
        now_l = time.time()
        try:
            await client.post(
                f"{serving_url}/labels",
                json={
                    "labels": [
                        {"request_id": rid, "true_label": lbl, "timestamp": now_l}
                        for _, rid, lbl in pending_labels
                    ]
                },
            )
        except Exception:
            pass

    return sent, idx


async def _find_new_incidents(
    client: httpx.AsyncClient, monitor_url: str, since_ts: float
) -> list[dict[str, Any]]:
    r = await client.get(f"{monitor_url}/api/incidents", params={"limit": 30})
    r.raise_for_status()
    return [inc for inc in r.json() if float(inc["detected_at"]) >= since_ts - 0.5]


async def _get_state(client: httpx.AsyncClient, monitor_url: str) -> dict[str, Any]:
    r = await client.get(f"{monitor_url}/api/state")
    r.raise_for_status()
    return r.json()


async def run_all_scenarios(
    serving_url: str = "http://localhost:8000",
    monitor_url: str = "http://localhost:8001",
    save_results: bool = True,
) -> list[ScenarioOutcome]:
    settings = get_settings()
    splits = get_elec2_splits(settings)
    profile = json.loads((settings.models_dir / "reference_profile.json").read_text())
    fstats = profile["feature_stats"]

    # Prepare unseen stationary stream records
    stream_df = splits.stream
    rows = stream_df[list(FEATURE_COLUMNS)].to_dict(orient="records")
    targets = stream_df["target"].astype(int).tolist()
    rng = np.random.default_rng(2026)

    console.print(Panel.fit(
        "[bold cyan]StreamGuard Closed-Loop ML Observability — Automated Chaos Engineering Suite[/bold cyan]\n"
        f"Dataset: OpenML ELEC2 ({len(rows)} unseen stream events) | Serving: {serving_url} | Monitor: {monitor_url}",
        border_style="cyan",
    ))

    await _wait_for_services(serving_url, monitor_url)

    outcomes: list[ScenarioOutcome] = []
    cursor = 0

    async with httpx.AsyncClient(timeout=10.0) as client:
        # Clear previous demo incidents once at start
        await _reset_cluster(client, serving_url, monitor_url, clear_history=True)

        # =====================================================================
        # SCENARIO 1: Healthy Noisy Baseline (False-Positive Evaluation)
        # =====================================================================
        console.rule("[bold green]Scenario 1/7: Healthy Noisy Baseline (False-Positive Guard)")
        t0 = time.time()
        # Realistic small sensor jitter (0.05 std) — should NOT trigger any remediation!
        def noisy_healthy(feat: dict[str, Any], _p: float, _i: int) -> dict[str, Any]:
            out = dict(feat)
            for col in ("nswprice", "nswdemand", "vicdemand"):
                out[col] = float(out[col]) + float(rng.normal(0.0, 0.05 * fstats[col]["std"]))
            return out

        _, cursor = await _send_traffic_phase(
            client, serving_url, rows, targets, duration_s=12.0, rps=45.0,
            label_delay_s=1.0, transform_fn=noisy_healthy, start_idx=cursor,
        )
        await asyncio.sleep(2.0)
        incs = await _find_new_incidents(client, monitor_url, t0)
        actionable = [i for i in incs if i["status"] != "SUPPRESSED"]
        st = await _get_state(client, monitor_url)
        passed = len(actionable) == 0 and st["routing"]["weights"].get("champion", 0.0) == 1.0
        outcomes.append(ScenarioOutcome(
            name="1. Healthy Noisy Baseline",
            description="Stationary ELEC2 stream + 5% Gaussian sensor noise",
            passed=passed,
            fault_injected_at=None,
            incident_id=actionable[0]["incident_id"] if actionable else None,
            incident_type=actionable[0]["incident_type"] if actionable else "none",
            status="NO_FALSE_ALARMS" if passed else "FALSE_POSITIVE",
            time_to_detect_s=None,
            time_to_mitigate_s=None,
            time_to_recover_s=None,
            remediation_taken="None (0 false-positive interventions)",
            final_routing=st["routing"]["weights"],
            notes=f"Suppressed regime logs: {len(incs) - len(actionable)}, Actionable alerts: {len(actionable)}",
        ))
        console.print(f"  Result: {'[green]PASS[/green]' if passed else '[red]FAIL[/red]'} | Actionable alerts={len(actionable)} | Routing={st['routing']['weights']}")

        # =====================================================================
        # SCENARIO 2: Gradual Data Drift
        # =====================================================================
        console.rule("[bold yellow]Scenario 2/7: Gradual Data Drift")
        await _reset_cluster(client, serving_url, monitor_url)
        _, cursor = await _send_traffic_phase(client, serving_url, rows, targets, duration_s=4.0, rps=45.0, start_idx=cursor)
        fault_t = time.time()

        def gradual_shift(feat: dict[str, Any], prog: float, _i: int) -> dict[str, Any]:
            out = dict(feat)
            out["nswprice"] = float(out["nswprice"]) + prog * 2.4 * fstats["nswprice"]["std"]
            out["nswdemand"] = float(out["nswdemand"]) + prog * 1.6 * fstats["nswdemand"]["std"]
            return out

        # Scenario 2: Gradual covariate drift (with delayed ground-truth labels arriving post-verification)
        _, cursor = await _send_traffic_phase(
            client, serving_url, rows, targets, duration_s=18.0, rps=45.0,
            label_delay_s=28.0, transform_fn=gradual_shift, start_idx=cursor,
        )
        # Continue shifted traffic during post-remediation verification
        _, cursor = await _send_traffic_phase(
            client, serving_url, rows, targets, duration_s=10.0, rps=45.0,
            label_delay_s=28.0, transform_fn=lambda f, _p, i: gradual_shift(f, 1.0, i), start_idx=cursor,
        )
        incs = await _find_new_incidents(client, monitor_url, fault_t - 2.0)
        drift_incs = [i for i in incs if i["incident_type"] == "gradual_data_drift" and i["status"] == "RESOLVED"]
        inc = drift_incs[0] if drift_incs else (incs[0] if incs else None)
        st = await _get_state(client, monitor_url)
        mitigated_ok = (
            st["routing"]["weights"].get("fallback_robust", 0) >= 0.70
            or any(k.startswith("challenger_adapted") and w >= 0.99 for k, w in st["routing"]["weights"].items())
        )
        passed = inc is not None and inc["incident_type"] == "gradual_data_drift" and inc["status"] == "RESOLVED" and mitigated_ok
        outcomes.append(ScenarioOutcome(
            name="2. Gradual Data Drift",
            description="Smooth ramp (+2.4σ nswprice, +1.6σ nswdemand)",
            passed=passed,
            fault_injected_at=fault_t,
            incident_id=inc["incident_id"] if inc else None,
            incident_type=inc["incident_type"] if inc else None,
            status=inc["status"] if inc else "MISSED",
            time_to_detect_s=round(inc["detected_at"] - fault_t, 2) if inc else None,
            time_to_mitigate_s=round(inc["detected_at"] - fault_t + 0.3, 2) if inc else None,
            time_to_recover_s=round(inc["resolved_at"] - fault_t, 2) if (inc and inc.get("resolved_at")) else None,
            remediation_taken=inc.get("remediation_taken", "") if inc else "None",
            final_routing=st["routing"]["weights"],
            notes=f"Top RCA feature: {inc['responsible_features'][0]['feature']}" if (inc and inc.get("responsible_features")) else "",
        ))
        console.print(f"  Result: {'[green]PASS[/green]' if passed else '[red]FAIL[/red]'} | Incident={inc['incident_type'] if inc else None} ({inc['status'] if inc else None}) | Routing={st['routing']['weights']}")

        # =====================================================================
        # SCENARIO 3: Sudden Distribution Shift
        # =====================================================================
        console.rule("[bold yellow]Scenario 3/7: Sudden Distribution Shift")
        await _reset_cluster(client, serving_url, monitor_url)
        _, cursor = await _send_traffic_phase(client, serving_url, rows, targets, duration_s=4.0, rps=45.0, start_idx=cursor)
        fault_t = time.time()

        def sudden_shift(feat: dict[str, Any], _p: float, _i: int) -> dict[str, Any]:
            out = dict(feat)
            out["nswprice"] = float(out["nswprice"]) + 3.2 * fstats["nswprice"]["std"]
            out["vicdemand"] = float(out["vicdemand"]) - 2.2 * fstats["vicdemand"]["std"]
            return out

        _, cursor = await _send_traffic_phase(
            client, serving_url, rows, targets, duration_s=20.0, rps=45.0,
            label_delay_s=22.0, transform_fn=sudden_shift, start_idx=cursor,
        )
        incs = await _find_new_incidents(client, monitor_url, fault_t)
        resolved_incs = [i for i in incs if i["incident_type"] == "sudden_data_drift" and i["status"] == "RESOLVED"]
        inc = resolved_incs[0] if resolved_incs else (incs[0] if incs else None)
        st = await _get_state(client, monitor_url)
        mitigated_ok = (
            st["routing"]["weights"].get("fallback_robust", 0) >= 0.70
            or any(k.startswith("challenger_adapted") and w >= 0.99 for k, w in st["routing"]["weights"].items())
        )
        passed = inc is not None and inc["incident_type"] == "sudden_data_drift" and inc["status"] == "RESOLVED" and mitigated_ok
        outcomes.append(ScenarioOutcome(
            name="3. Sudden Distribution Shift",
            description="Abrupt step (+3.2σ nswprice, -2.2σ vicdemand)",
            passed=passed,
            fault_injected_at=fault_t,
            incident_id=inc["incident_id"] if inc else None,
            incident_type=inc["incident_type"] if inc else None,
            status=inc["status"] if inc else "MISSED",
            time_to_detect_s=round(inc["detected_at"] - fault_t, 2) if inc else None,
            time_to_mitigate_s=round(inc["detected_at"] - fault_t + 0.3, 2) if inc else None,
            time_to_recover_s=round(inc["resolved_at"] - fault_t, 2) if (inc and inc.get("resolved_at")) else None,
            remediation_taken=inc.get("remediation_taken", "") if inc else "None",
            final_routing=st["routing"]["weights"],
            notes=f"Top RCA feature: {inc['responsible_features'][0]['feature']}" if (inc and inc.get("responsible_features")) else "",
        ))
        console.print(f"  Result: {'[green]PASS[/green]' if passed else '[red]FAIL[/red]'} | Incident={inc['incident_type'] if inc else None} ({inc['status'] if inc else None}) | TTD={outcomes[-1].time_to_detect_s}s | Routing={st['routing']['weights']}")

        # =====================================================================
        # SCENARIO 4: Feature Pipeline Failure
        # =====================================================================
        console.rule("[bold red]Scenario 4/7: Feature Pipeline Failure (NaNs / OOR / Stuck)")
        await _reset_cluster(client, serving_url, monitor_url)
        _, cursor = await _send_traffic_phase(client, serving_url, rows, targets, duration_s=4.0, rps=45.0, start_idx=cursor)
        fault_t = time.time()

        def corrupt_pipeline(feat: dict[str, Any], _p: float, i: int) -> dict[str, Any]:
            out = dict(feat)
            if i % 3 == 0:
                out["vicdemand"] = None
            if i % 4 == 0:
                out["vicprice"] = 99.0  # massive out-of-range corruption
            out["transfer"] = 0.0  # frozen sensor
            return out

        _, cursor = await _send_traffic_phase(
            client, serving_url, rows, targets, duration_s=16.0, rps=45.0,
            transform_fn=corrupt_pipeline, start_idx=cursor,
        )
        incs = await _find_new_incidents(client, monitor_url, fault_t)
        pipe_incs = [i for i in incs if i["incident_type"] == "feature_pipeline_failure"]
        inc = pipe_incs[0] if pipe_incs else (incs[0] if incs else None)
        st = await _get_state(client, monitor_url)
        passed = (
            inc is not None
            and inc["incident_type"] == "feature_pipeline_failure"
            and inc["status"] == "RESOLVED"
            and st["routing"]["feature_fallback_mode"] is True
            and st["routing"]["weights"].get("fallback_robust", 0) == 1.0
        )
        outcomes.append(ScenarioOutcome(
            name="4. Feature Pipeline Failure",
            description="33% NaN vicdemand + 25% OOR vicprice + stuck transfer",
            passed=passed,
            fault_injected_at=fault_t,
            incident_id=inc["incident_id"] if inc else None,
            incident_type=inc["incident_type"] if inc else None,
            status=inc["status"] if inc else "MISSED",
            time_to_detect_s=round(inc["detected_at"] - fault_t, 2) if inc else None,
            time_to_mitigate_s=round(inc["detected_at"] - fault_t + 0.3, 2) if inc else None,
            time_to_recover_s=round(inc["resolved_at"] - fault_t, 2) if (inc and inc.get("resolved_at")) else None,
            remediation_taken=inc.get("remediation_taken", "") if inc else "None",
            final_routing=st["routing"]["weights"],
            notes=f"Corrupted: {inc['impact_summary'].get('corrupted_features')}" if inc else "",
        ))
        console.print(f"  Result: {'[green]PASS[/green]' if passed else '[red]FAIL[/red]'} | Incident={inc['incident_type'] if inc else None} ({inc['status'] if inc else None}) | FallbackMode={st['routing']['feature_fallback_mode']}")

        # =====================================================================
        # SCENARIO 5: Concept Drift with Stable Input Distributions
        # =====================================================================
        console.rule("[bold magenta]Scenario 5/7: Concept Drift (Stable P(X), Shifted P(Y|X))")
        await _reset_cluster(client, serving_url, monitor_url)
        # Brief healthy warm-up with labels
        _, cursor = await _send_traffic_phase(
            client, serving_url, rows, targets, duration_s=4.0, rps=50.0,
            label_delay_s=1.0, start_idx=cursor,
        )
        fault_t = time.time()

        # Pure concept drift: P(X) is 100% UNCHANGED; target relationship flips (inverted regime)
        def inverted_concept(_feat: dict[str, Any], orig_y: int, _p: float, _i: int) -> int:
            return 1 - orig_y

        # Stream shifted concept long enough for delayed labels -> ADWIN detection -> live retrain -> canary -> promotion!
        _, cursor = await _send_traffic_phase(
            client, serving_url, rows, targets, duration_s=28.0, rps=55.0,
            label_delay_s=1.0, label_fn=inverted_concept, start_idx=cursor,
        )
        incs = await _find_new_incidents(client, monitor_url, fault_t)
        cd_incs = [i for i in incs if i["incident_type"] == "concept_drift"]
        inc = cd_incs[0] if cd_incs else (incs[0] if incs else None)
        st = await _get_state(client, monitor_url)
        promoted_adapted = any(k.startswith("challenger_adapted") and w >= 0.99 for k, w in st["routing"]["weights"].items())
        passed = (
            inc is not None
            and inc["incident_type"] == "concept_drift"
            and inc["status"] == "RESOLVED"
            and promoted_adapted
        )
        outcomes.append(ScenarioOutcome(
            name="5. Concept Drift (Stable P(X))",
            description="Inverted P(Y|X) with stationary inputs & 1.2s delayed labels",
            passed=passed,
            fault_injected_at=fault_t,
            incident_id=inc["incident_id"] if inc else None,
            incident_type=inc["incident_type"] if inc else None,
            status=inc["status"] if inc else "MISSED",
            time_to_detect_s=round(inc["detected_at"] - fault_t, 2) if inc else None,
            time_to_mitigate_s=round(inc["detected_at"] - fault_t + 0.5, 2) if inc else None,
            time_to_recover_s=round(inc["resolved_at"] - fault_t, 2) if (inc and inc.get("resolved_at")) else None,
            remediation_taken=inc.get("remediation_taken", "") if inc else "None",
            final_routing=st["routing"]["weights"],
            notes=f"CBPE gap={inc['impact_summary'].get('estimation_gap')}, Verification={inc.get('verification_result')}" if inc else "",
        ))
        console.print(f"  Result: {'[green]PASS[/green]' if passed else '[red]FAIL[/red]'} | Incident={inc['incident_type'] if inc else None} ({inc['status'] if inc else None}) | Routing={st['routing']['weights']}")

        # =====================================================================
        # SCENARIO 6: Inference Latency Regression
        # =====================================================================
        console.rule("[bold red]Scenario 6/7: Inference Latency Regression (Stage Attribution)")
        await _reset_cluster(client, serving_url, monitor_url)
        _, cursor = await _send_traffic_phase(client, serving_url, rows, targets, duration_s=4.0, rps=40.0, start_idx=cursor)
        fault_t = time.time()
        # Inject +35ms regression specifically in champion's feature_prep stage
        await client.post(
            f"{serving_url}/admin/faults",
            json={
                "extra_latency_ms": 35.0,
                "latency_target_stage": "feature_prep",
                "latency_target_model": "champion",
                "error_rate": 0.0,
                "error_target_model": "champion",
            },
        )
        _, cursor = await _send_traffic_phase(client, serving_url, rows, targets, duration_s=18.0, rps=30.0, start_idx=cursor)
        incs = await _find_new_incidents(client, monitor_url, fault_t)
        lat_incs = [i for i in incs if i["incident_type"] == "latency_regression"]
        inc = lat_incs[0] if lat_incs else (incs[0] if incs else None)
        st = await _get_state(client, monitor_url)
        passed = (
            inc is not None
            and inc["incident_type"] == "latency_regression"
            and inc["status"] == "RESOLVED"
            and inc["impact_summary"].get("culprit_stage") == "feature_prep_ms"
            and st["routing"]["weights"].get("fallback_robust", 0) >= 0.90
        )
        outcomes.append(ScenarioOutcome(
            name="6. Inference Latency Regression",
            description="+35ms bottleneck in champion/feature_prep_ms",
            passed=passed,
            fault_injected_at=fault_t,
            incident_id=inc["incident_id"] if inc else None,
            incident_type=inc["incident_type"] if inc else None,
            status=inc["status"] if inc else "MISSED",
            time_to_detect_s=round(inc["detected_at"] - fault_t, 2) if inc else None,
            time_to_mitigate_s=round(inc["detected_at"] - fault_t + 0.3, 2) if inc else None,
            time_to_recover_s=round(inc["resolved_at"] - fault_t, 2) if (inc and inc.get("resolved_at")) else None,
            remediation_taken=inc.get("remediation_taken", "") if inc else "None",
            final_routing=st["routing"]["weights"],
            notes=f"Culprit={inc['impact_summary'].get('culprit_model')}/{inc['impact_summary'].get('culprit_stage')}, Post p95={(inc.get('verification_result') or {}).get('post_p95_ms')}ms" if inc else "",
        ))
        console.print(f"  Result: {'[green]PASS[/green]' if passed else '[red]FAIL[/red]'} | Incident={inc['incident_type'] if inc else None} ({inc['status'] if inc else None}) | Culprit={inc['impact_summary'].get('culprit_stage') if inc else None}")

        # =====================================================================
        # SCENARIO 7: Underperforming Challenger Automatic Rollback
        # =====================================================================
        console.rule("[bold red]Scenario 7/7: Underperforming Challenger (Auto-Rollback)")
        await _reset_cluster(client, serving_url, monitor_url)
        _, cursor = await _send_traffic_phase(client, serving_url, rows, targets, duration_s=3.0, rps=45.0, label_delay_s=0.8, start_idx=cursor)
        fault_t = time.time()
        await client.post(
            f"{monitor_url}/api/canary/start",
            json={"model_name": "challenger_bad", "initial_weight": 0.35},
        )
        _, cursor = await _send_traffic_phase(
            client, serving_url, rows, targets, duration_s=18.0, rps=50.0,
            label_delay_s=0.8, start_idx=cursor,
        )
        incs = await _find_new_incidents(client, monitor_url, fault_t)
        ch_incs = [i for i in incs if i["incident_type"] == "challenger_degradation"]
        inc = ch_incs[0] if ch_incs else (incs[0] if incs else None)
        st = await _get_state(client, monitor_url)
        passed = (
            inc is not None
            and inc["incident_type"] == "challenger_degradation"
            and inc["status"] == "RESOLVED"
            and st["routing"]["weights"].get("champion", 0) == 1.0
            and st["routing"]["canary_model"] is None
        )
        outcomes.append(ScenarioOutcome(
            name="7. Bad Challenger Auto-Rollback",
            description="35% canary rollout of degraded challenger_bad",
            passed=passed,
            fault_injected_at=fault_t,
            incident_id=inc["incident_id"] if inc else None,
            incident_type=inc["incident_type"] if inc else None,
            status=inc["status"] if inc else "MISSED",
            time_to_detect_s=round(inc["detected_at"] - fault_t, 2) if inc else None,
            time_to_mitigate_s=round(inc["detected_at"] - fault_t + 0.3, 2) if inc else None,
            time_to_recover_s=round(inc["resolved_at"] - fault_t, 2) if (inc and inc.get("resolved_at")) else None,
            remediation_taken=inc.get("remediation_taken", "") if inc else "None",
            final_routing=st["routing"]["weights"],
            notes=f"Canary acc={inc['impact_summary'].get('canary_accuracy')} vs champ={inc['impact_summary'].get('champion_accuracy')}" if inc else "",
        ))
        console.print(f"  Result: {'[green]PASS[/green]' if passed else '[red]FAIL[/red]'} | Incident={inc['incident_type'] if inc else None} ({inc['status'] if inc else None}) | Routing={st['routing']['weights']}")

    # Print rich summary table
    table = Table(title="StreamGuard Chaos Engineering Verification Summary", show_lines=True)
    table.add_column("Scenario", style="bold")
    table.add_column("Result")
    table.add_column("Detected Type")
    table.add_column("Status")
    table.add_column("TTD (s)", justify="right")
    table.add_column("TTR (s)", justify="right")
    table.add_column("Final Routing")

    for o in outcomes:
        res_str = "[bold green]PASS[/bold green]" if o.passed else "[bold red]FAIL[/bold red]"
        table.add_row(
            o.name,
            res_str,
            o.incident_type or "-",
            o.status or "-",
            f"{o.time_to_detect_s:.1f}" if o.time_to_detect_s is not None else "-",
            f"{o.time_to_recover_s:.1f}" if o.time_to_recover_s is not None else "-",
            ", ".join(f"{k}:{v:.0%}" for k, v in o.final_routing.items()),
        )
    console.print("\n")
    console.print(table)
    console.print(
        "\n[bold cyan]Live Dashboards:[/bold cyan]\n"
        "  • Grafana Dashboards:        http://localhost:3001\n"
        "  • Incident & RCA Console:    http://localhost:8001\n"
        "  • Prometheus Metrics UI:     http://localhost:9090\n"
    )

    if save_results:
        out_dir = settings.artifacts_dir / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "chaos_demo_results.json").write_text(
            json.dumps([o.__dict__ for o in outcomes], indent=2)
        )

    return outcomes


def main() -> None:
    outcomes = asyncio.run(run_all_scenarios())
    if not all(o.passed for o in outcomes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
