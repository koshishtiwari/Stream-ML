# Architectural Decisions & Engineering Trade-Offs (`DECISIONS.md`)

This document records the significant architectural decisions, evaluated alternatives, challenged assumptions, and empirical trade-offs made while designing and building **StreamGuard**.

---

## 1. Reuse vs. Build: Technology Stack Selection

| Layer | Chosen Solution | Alternatives Considered | Why This Won |
| :--- | :--- | :--- | :--- |
| **Event Transport & State Sync** | **Redis 7 Streams** (`XADD` / `XREADGROUP`) + Redis KV | Apache Kafka + ZooKeeper/KRaft; in-process queues | Kafka adds ~1.5–2.5 GiB RAM and multi-minute startup overhead on a single host. Redis Streams provides consumer-group semantics, bounded `MAXLEN ~ 50000` retention, and sub-millisecond pipelined writes in **41 MiB RAM**. |
| **Time-Series & Dashboards** | **Prometheus + Grafana** (provisioned JSON dashboards) | Custom React + TimescaleDB; Evidently UI | Battle-tested SRE stack with native histogram quantiles, scrape-based decoupling, and zero custom charting code to maintain. |
| **Incident & Audit Persistence** | **SQLite in WAL mode** (`streamguard.db`) | PostgreSQL; MongoDB | Zero-ops embedded storage; WAL mode allows concurrent reads from the Incident Console while the Monitor writes incident lifecycles and audit entries in <1 ms. |
| **Streaming Drift Algorithms** | **River** (`ADWIN`, `PageHinkley`, `KSWIN`) | Custom CUSUM / sliding-window re-implementations | Mature, mathematically grounded streaming detectors (`O(log W)` memory for ADWIN, `O(1)` for Page-Hinkley). |
| **Batch Statistical Tests & ML** | **SciPy / scikit-learn** (`ks_2samp`, `wasserstein_distance`, `PCA`, `HistGradientBoostingClassifier`, `IsotonicRegression`) | NannyML monolith; Alibi-Detect + TensorFlow/PyTorch | NannyML pulls heavy pandas/analytics dependencies on every tick and lacks low-latency streaming control-plane primitives; implementing exact CBPE (`O(n log n)` NumPy) and ATC in 65 lines gave us full control, 10x lower latency, and direct integration with our live label buffer. |
| **RCA & Incident Inspector UI** | **Single-file HTML/JS console** (`ui.py`, 166 lines) served by FastAPI | Separate Next.js/React frontend container | Grafana excels at metrics/time-series, while structured RCA trees (feature attributions, subgroup slices, component deltas, verification JSON) belong in a lightweight JSON-backed inspector without Node buildchains. |

---

## 2. Challenging Initial Assumptions

### Assumption 1: *"CBPE can reliably replace delayed ground-truth labels under arbitrary drift."*
- **Challenge & Empirical Finding:** Our experiments on OpenML ELEC2 (`experiments/evaluate_estimators.py`) show that **calibrated CBPE** is remarkably accurate in-distribution (**MAE = 1.37%**, vs 3.44% uncalibrated) and under median-imputed pipeline NaNs (**MAE = 3.58%**). However:
  1. Under **pure concept drift (`P(Y|X)` flip)**, realized accuracy collapsed to **24.0%**, while CBPE estimated **75.6%** (51.6 percentage-point blind spot).
  2. Even on **real historical ELEC2 1998 market deregulation drift**, CBPE overestimated accuracy (**83.0%** vs **63.9%** realized, MAE = **20.9%**) because market deregulation altered `P(Y|X)` *and* pushed inputs into tree leaves where isotonic calibration overconfidently saturated near `1.0`.
- **Design Impact:** StreamGuard treats CBPE/ATC strictly as **leading covariate-shift estimators** that assume `P(Y|X)` invariance, never as a substitute for delayed ground truth. In fact, the **divergence `(CBPE_est - realized_acc)`** is actively used as a diagnostic signature to separate concept drift from pure covariate shift.

### Assumption 2: *"Standard `ks_2samp` (`p < 0.05`) is sufficient for univariate feature drift."*
- **Challenge & Empirical Finding:** Evaluating 7 features simultaneously without multiple-testing correction yielded a **60% false-positive rate** on a healthy noisy ELEC2 baseline (`experiments/evaluate_detectors.py`). Furthermore, with `N >= 200`, tiny non-actionable jitter triggers `p < 0.01` even after Benjamini-Hochberg FDR (**13.3% FPR** for `KS + BH-FDR`).
- **Design Impact:** StreamGuard gates univariate feature drift on **both** statistical significance (**BH-FDR `q < 0.01`**) **and** practical effect size (**`PSI > 0.25` or `(W1/scale > 0.35 and PSI > 0.15)`**), dropping healthy-noisy FPR to **0.0%**.

### Assumption 3: *"Any shift away from the global training distribution requires remediation."*
- **Challenge & Empirical Finding:** Electricity demand and prices shift strongly between `off_peak`, `daytime`, and `evening_peak` periods. Global PSI/KS/MMD detectors flagged **100% of normal evening-peak traffic as drifted** (`fpr_seasonal = 1.0`).
- **Design Impact:** StreamGuard builds **regime-stratified reference profiles** (`off_peak`, `daytime`, `evening_peak`). When `>= 70%` of a window falls into a known operational regime and within-regime max PSI `< 0.22` (with PCA z `< 1.2`), the shift is classified as a **recurring regime shift**, logged as `INFO / SUPPRESSED`, and remediation is suppressed (**0.0% seasonal FPR**).

### Assumption 4: *"Hot-path inference inside Docker only needs standard scikit-learn defaults."*
- **Challenge & Empirical Finding:** During our first live chaos run, StreamGuard's own stage-level RCA (`model:champion/inference_ms`) flagged a real production failure: single-row `HistGradientBoostingClassifier` inference inside Linux/ARM64 Docker averaged **124.2 ms** due to OpenMP thread-pool spin/contention across 10 cores. Setting `OMP_NUM_THREADS=1` / `OPENBLAS_NUM_THREADS=1` cut inference latency to **1.94 ms** (**64× speedup**).

---

## 3. Core Architecture & Control-Plane Decisions

### Asynchronous Non-Blocking Telemetry Path
- **Decision:** The Serving Gateway (`serving/app.py`) never performs synchronous Redis I/O or statistical tests on the `/predict` hot path. Instead, it pushes compact JSON telemetry dicts into an in-memory bounded `asyncio.Queue` (`maxsize=10,000`) flushed every 40 ms in batches of up to 100 via pipelined `XADD`.
- **Trade-off:** Under extreme sustained overload (`>10,000` queued events), StreamGuard sheds telemetry (`streamguard_telemetry_dropped_total`) rather than blocking or OOM-crashing inference serving.
- **Measured Result:** Enqueue overhead is **11–15 µs** (`0.011–0.015 ms`), sustaining ~590–600 RPS per Uvicorn worker with `41.6 ms` median monitoring lag.

### Single-Row Wrapper vs. Pandas DataFrames on the Serving Path
- **Decision:** `CalibratedModel` (`models/wrapper.py`) extracts a 7-element `np.float64` vector directly from the request JSON dictionary and calls `predict_proba` on a `(1, 7)` NumPy array, avoiding `pandas.DataFrame` construction per request.
- **Trade-off:** Feature schemas must remain fixed at model export time (`FEATURE_COLUMNS`), requiring an explicit `/admin/reload` when a newly retrained challenger is persisted.

### Why Multi-Window SRE Burn Rates for Latency SLOs
- **Decision:** Rather than alerting on a single p95 threshold crossing (which fires on transient GC/network spikes), `LatencySLOMonitor` computes fast (`8 s`) and slow (`25 s`) SLO error-budget burn rates (`allowed_breach = 5%` above `15 ms`), triggering only when `fast_burn >= 3.0 AND slow_burn >= 1.5` (or severe `p95 >= 27 ms`).
- **Post-Mitigation Verification Bug Caught & Fixed:** Rolling windows initially caused false verification failures because pre-mitigation `37 ms` requests lingered in the 8-second window. Adding `metrics_since(mitigation_ts + 0.5s)` isolated strictly post-mitigation latency (`p95 = 1.71 ms`).

### Closed-Loop Remediation Safeguards & Retraining Design
- **Decision:** Every autonomous action passes through:
  1. **Confirmation hysteresis** (`CONFIRMATION_TICKS = 2` for drift/latency; `1` for critical pipeline/error spikes).
  2. **Cooldown & oscillation circuit breaker** (`max_transitions_per_window = 4` within `60 s` latches the control plane and escalates).
  3. **Post-onset label slicing for concept-drift retraining:** Using the CUSUM changepoint `estimated_onset_at` to filter `retrain_buffer` strictly to post-drift labels, preventing pre-drift labels from poisoning the adapted challenger.
  4. **Two-stage validation gate:** Newly retrained models must beat the degraded champion by `>= +5%` on a chronological 25% held-out validation slice before entering a live 50% canary, and must verify `>= +6%` accuracy gain live before 100% promotion (otherwise rolling back to `fallback_robust`).
- **Limitation / Trade-off:** Autonomous retraining assumes delayed ground-truth labels arrive within the sliding buffer horizon (`retrain_buffer_size = 2,500`) and exhibit binary separability. If labels never arrive, StreamGuard limits itself to safe traffic redistribution (`fallback_robust`) and explicit escalation.
