# StreamGuard

**Closed-loop ML observability, automated root-cause analysis, and safeguarded
autonomous remediation.**

Monitors live inference traffic on **OpenML ELEC2**, detects drift and
stage-level SLO regressions, localizes root causes, and autonomously executes
verified mitigations with zero-configuration local deployment.

- **Serving Gateway (`:8000`):** FastAPI inference with per-stage timing and
  `12µs` non-blocking Redis Streams telemetry.
- **Detection & RCA (`:8001`):** BH-FDR KS/PSI/W1, PCA/MMD, River
  ADWIN/Page-Hinkley, CBPE/ATC + delayed ground truth, and CUSUM changepoint
  attribution.
- **Closed-Loop Control:** Safeguarded traffic shifting, feature-fallback mode,
  post-onset retraining, and canary auto-rollback persisted in SQLite WAL.
- **Observability:** Prometheus (`:9090`), 3 provisioned Grafana dashboards
  (`:3001`), and a live Incident & RCA Inspector (`:8001`).

## Empirical Research

### 1. Drift Detection: Accuracy, False Positives & Compute Cost

![Drift Detector Comparison](artifacts/charts/detector_comparison.png)

- **Why multi-signal beats single tests:** Raw `KS (p < 0.05)` produced a
  **60.0% FPR** on noisy stationary data and **100% FPR** on normal diurnal
  evening-peak traffic. Gating on **Benjamini-Hochberg FDR (`q < 0.01`) + effect
  size (`PSI > 0.25`) + regime-stratified baselines** plus **PCA/MMD** yields
  **1.000 Precision / 0.987 Recall / 0.993 F1** and **0.0% FPR** across both
  noisy and seasonal baselines
  ([evaluate_detectors.py](experiments/evaluate_detectors.py)).
- **Streaming delay (samples post-onset, 0 false alarms):** `PageHinkley`
  detects `+1.5σ` sudden shifts in **5 samples** (`0.10ms/200`) and `0→2σ`
  gradual ramps in **170 samples**; `ADWIN` detects in **31** and **287**
  samples; `KSWIN` lags at **387** / **207** samples with 2 pre-onset false
  alarms (`69.5ms/200`).

### 2. Label-Free Performance Estimation & Where It Breaks

![Label-Free Performance Estimation](artifacts/charts/performance_estimation.png)

- **When it works:** Isotonic calibration cuts CBPE error by **2.5×**
  in-distribution (**`0.0137` MAE** vs `0.0344` uncalibrated; `0.0187` for ATC)
  and stays accurate under 35% median-imputed pipeline NaNs (**`0.0358` MAE**).
- **Fundamental limitation:** All label-free estimators assume **$P(Y \mid X)$
  invariance** and calibrated confidence in-support. Under **pure concept drift
  (`P(Y|X)` flip)**, realized accuracy fell to **24.0%** while CBPE (`75.6%`),
  ATC (`77.0%`), and Entropy (`76.5%`) remained blind (**`0.5159` MAE**). On
  **real 1998 ELEC2 deregulation drift**, tree extrapolation + `P(Y|X)` shift
  caused `0.2094` MAE (`83.0%` est vs `63.9%` realized). StreamGuard monitors
  the **`CBPE − Realized` divergence** once delayed labels arrive to trigger
  concept-drift retraining
  ([evaluate_estimators.py](experiments/evaluate_estimators.py)).

---

## System Benchmarks

![Platform Benchmarks](artifacts/charts/platform_benchmarks.png)

Measured on **Apple M4 (10-core, 16 GB RAM, OrbStack Linux/ARM64 Docker)**
([benchmark_platform.py](experiments/benchmark_platform.py),
[results](artifacts/results/platform_benchmarks.json)):

- **Throughput & Latency (single Uvicorn worker, `champion` HistGB, Telemetry
  ON):**
  - `c=1`: **499.7 RPS**, `p50 = 1.86ms`, `p95 = 2.70ms`, `p99 = 3.82ms`
  - `c=4`: **592.5 RPS**, `p50 = 5.72ms`, `p95 = 11.39ms` (under `15ms` SLO)
  - `c=8..32`: plateaus at **~600 RPS** due to single-worker `1.4ms` CPU
    inference queueing; `fallback_robust` (`LogisticRegression`) sustains
    **1,357 RPS** at `c=32`.
  - _(Note: Fixing Docker Linux/ARM64 OpenMP thread-pool thrashing via
    `OMP_NUM_THREADS=1` reduced single-row HistGB inference from `124.2ms` →
    `1.94ms`, a **64× speedup**.)_
- **Observability Overhead:** Non-blocking queue enqueue takes **12–15 µs/req**
  (`0.68%` RPS delta at `c=8`, `9.51%` at `c=16`), with **`41.6ms` median**
  end-to-end monitoring ingestion lag.
- **Detector Compute Scaling:** `10.4ms` (`n=200`) to `25.5ms` (`n=2000`) for
  univariate + PCA; `+2–3ms` with subsampled RBF-MMD (`cap=250`).
- **Total Stack Footprint:** **467.7 MiB RAM** across all 5 containers
  (`monitor 195.6 MiB`, `serving 140.2 MiB`, `grafana 58.2 MiB`,
  `redis 41.4 MiB`, `prometheus 32.3 MiB`).

## End-to-End Chaos Verification (7/7 Passing)

Executed live against the 5-container Docker stack using unseen stationary ELEC2
traffic (`4,512` intervals split by whole 48-slot days to eliminate
autocorrelation leakage; [runner.py](src/streamguard/chaos/runner.py),
[results](artifacts/results/chaos_demo_results.json)):

| Chaos Scenario                       | Detected Incident          |   TTD   |   MTTR   | Autonomous Action & Verified Outcome                                                                    |
| :----------------------------------- | :------------------------- | :-----: | :------: | :------------------------------------------------------------------------------------------------------ |
| **1. Healthy Noisy Baseline**        | `none`                     |    —    |    —     | `0` false alarms (`champion: 100%`)                                                                     |
| **2. Gradual Data Drift**            | `gradual_data_drift`       | `4.33s` | `10.52s` | Shifted `75%` → `fallback_robust` (`nswprice` attributed)                                               |
| **3. Sudden Distribution Shift**     | `sudden_data_drift`        | `2.36s` | `8.59s`  | Shifted `90%` → `fallback_robust` (`nswprice` attributed)                                               |
| **4. Feature Pipeline Failure**      | `feature_pipeline_failure` | `0.92s` | `7.13s`  | Enabled `feature_fallback_mode`, `100%` → `fallback_robust`                                             |
| **5. Concept Drift (Stable $P(X)$)** | `concept_drift`            | `5.74s` | `12.11s` | Retrained `challenger_adapted_v2` post-onset (`78.5%` val) → `50%` canary (`69.7%` vs `43.0%`) → `100%` |
| **6. Latency Regression (+35ms)**    | `latency_regression`       | `1.55s` | `7.73s`  | Localized `champion/feature_prep_ms`; shifted `98%` → `fallback_robust` (`p95 = 1.71ms`)                |
| **7. Bad Challenger Rollout**        | `challenger_degradation`   | `3.00s` | `9.18s`  | Aborted `challenger_bad` (`60.0%` vs `77.0%`) → rolled back to `champion: 100%`                         |

## Quickstart

Requires **Python 3.12+**, [`uv`](https://docs.astral.sh/uv/), **Docker
Compose**, and `make`.

```bash
make demo       # Setup, build & start 5-container stack, run 7-scenario chaos verification
make evaluate   # Run drift detector & label-free estimator experiments (generates charts)
make benchmark  # Run live throughput, latency, observability overhead & scaling benchmarks
make test       # Run pytest unit & component suite
make down       # Tear down containers and volumes
```

| UI / Endpoint                          | URL                            |
| :------------------------------------- | :----------------------------- |
| **Incident & RCA Inspector**           | `http://localhost:8001`        |
| **Grafana** (3 provisioned dashboards) | `http://localhost:3001`        |
| **Prometheus**                         | `http://localhost:9090`        |
| **Serving Gateway**                    | `http://localhost:8000/health` |

## Codebase & Design Docs

- **Architecture & Trade-offs:** [DECISIONS.md](DECISIONS.md)
- **Footprint:** `3,956` lines of core runtime Python (`6,412` total including
  tests, experiments, chaos runner, and IaC/dashboards):
  - `src/streamguard/serving/` (`420` LOC) · `src/streamguard/detectors/` (`993`
    LOC) · `src/streamguard/rca/` (`514` LOC)
  - `src/streamguard/remediation/` (`881` LOC) · `src/streamguard/monitor/`
    (`743` LOC) · `src/streamguard/models/` (`544` LOC)
  - `src/streamguard/common/` (`258` LOC) · `src/streamguard/chaos/` + `tests/`
    (`728` LOC) · `experiments/` (`933` LOC) · `infra/` (`398` LOC)
