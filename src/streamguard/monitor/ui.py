"""Lean single-file HTML/CSS/JS Incident & RCA Inspector UI served by the Monitor service."""

CONSOLE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>StreamGuard — Closed-Loop ML Observability & RCA Console</title>
<style>
  :root {
    --bg: #0b101b; --surface: #121a2b; --surface2: #192338; --border: #25324d;
    --text: #e6edf7; --muted: #8ea0be; --accent: #4f9cf9; --ok: #2dd4bf;
    --warn: #fbbf24; --crit: #f87171; --info: #a78bfa;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace; background: var(--bg); color: var(--text); font-size: 13px; }
  header { display: flex; justify-content: space-between; align-items: center; padding: 14px 24px; background: var(--surface); border-bottom: 1px solid var(--border); }
  header h1 { margin: 0; font-size: 16px; letter-spacing: 0.4px; }
  .links a { color: var(--accent); text-decoration: none; margin-left: 16px; font-weight: 600; }
  .links button { margin-left: 14px; background: var(--surface2); color: var(--text); border: 1px solid var(--border); padding: 6px 12px; border-radius: 6px; cursor: pointer; }
  .links button:hover { border-color: var(--accent); }
  main { padding: 20px 24px; max-width: 1440px; margin: 0 auto; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 20px; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
  .card h3 { margin: 0 0 8px 0; font-size: 11px; text-transform: uppercase; color: var(--muted); letter-spacing: 0.7px; }
  .metric { font-size: 24px; font-weight: 700; }
  .sub { font-size: 11px; color: var(--muted); margin-top: 4px; }
  .cols { display: grid; grid-template-columns: 1.5fr 1fr; gap: 18px; }
  @media (max-width: 980px) { .cols { grid-template-columns: 1fr; } }
  .section-title { font-size: 13px; text-transform: uppercase; letter-spacing: 0.7px; color: var(--muted); margin: 0 0 10px 0; }
  .incident { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; margin-bottom: 12px; }
  .inc-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }
  .sev-CRITICAL { background: rgba(248,113,113,.2); color: var(--crit); }
  .sev-HIGH { background: rgba(251,191,36,.2); color: var(--warn); }
  .sev-MEDIUM { background: rgba(79,156,249,.2); color: var(--accent); }
  .sev-INFO, .sev-LOW { background: rgba(167,139,250,.2); color: var(--info); }
  .st-RESOLVED { background: rgba(45,212,191,.18); color: var(--ok); }
  .st-VERIFYING, .st-MITIGATING { background: rgba(251,191,36,.18); color: var(--warn); }
  .st-OPEN, .st-ESCALATED { background: rgba(248,113,113,.2); color: var(--crit); }
  .st-SUPPRESSED { background: rgba(142,160,190,.2); color: var(--muted); }
  .what { margin: 10px 0; line-height: 1.45; color: #dbe7fb; }
  .meta-row { display: flex; flex-wrap: wrap; gap: 16px; font-size: 11px; color: var(--muted); margin-bottom: 8px; }
  .rca-box { background: var(--surface2); border-radius: 8px; padding: 10px 12px; margin-top: 8px; font-size: 12px; }
  .rca-box strong { color: var(--accent); }
  table { width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 6px; }
  th, td { text-align: left; padding: 5px 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; }
  .audit-item { padding: 8px 0; border-bottom: 1px solid var(--border); font-size: 12px; }
  .audit-item:last-child { border-bottom: none; }
  .ok { color: var(--ok); } .warn { color: var(--warn); } .crit { color: var(--crit); }
</style>
</head>
<body>
<header>
  <h1>StreamGuard — Closed-Loop ML Observability &amp; RCA Console</h1>
  <div class="links">
    <a href="http://localhost:3001" target="_blank">Grafana Dashboards ↗</a>
    <a href="/metrics" target="_blank">Prometheus /metrics ↗</a>
    <button onclick="resetSystem()">Reset Routing</button>
  </div>
</header>
<main>
  <div class="grid" id="kpi-grid"></div>
  <div class="cols">
    <div>
      <h2 class="section-title">Incidents &amp; Automated Root-Cause Reports</h2>
      <div id="incidents-list"><div class="card">Waiting for telemetry...</div></div>
    </div>
    <div>
      <h2 class="section-title">Active Routing &amp; Autonomous Audit Log</h2>
      <div class="card" id="routing-card" style="margin-bottom:14px;"></div>
      <div class="card" id="audit-list"></div>
    </div>
  </div>
</main>
<script>
const fmtTs = ts => ts ? new Date(ts * 1000).toLocaleTimeString() : '-';
const fmtPct = v => (v === null || v === undefined) ? '—' : (v * 100).toFixed(1) + '%';

async function resetSystem() {
  await fetch('/api/reset', { method: 'POST' });
  refresh();
}

async function refresh() {
  try {
    const [stRes, incRes, audRes] = await Promise.all([
      fetch('/api/state'), fetch('/api/incidents?limit=20'), fetch('/api/audit?limit=30')
    ]);
    const st = await stRes.json();
    const incs = await incRes.json();
    const aud = await audRes.json();

    const lat = st.latency || {};
    const perf = st.performance || {};
    const dr = st.drift || {};
    const cbpeAcc = perf.estimated_cbpe ? perf.estimated_cbpe.accuracy : null;
    const realAcc = perf.realized_global ? perf.realized_global.accuracy : null;
    const p95 = lat.global_p95_ms ?? 0;
    const p95Class = p95 > 15 ? 'crit' : 'ok';
    const cbClass = st.circuit_open ? 'crit' : 'ok';

    document.getElementById('kpi-grid').innerHTML = `
      <div class="card"><h3>Throughput / Window</h3><div class="metric">${(lat.rps || 0).toFixed(1)} rps</div><div class="sub">Ingested: ${st.events_ingested || 0} preds / ${st.labels_ingested || 0} labels</div></div>
      <div class="card"><h3>Latency p95 / p99</h3><div class="metric ${p95Class}">${p95.toFixed(1)} ms</div><div class="sub">p99: ${(lat.global_p99_ms || 0).toFixed(1)} ms | Burn: ${(lat.fast_burn_rate || 0).toFixed(1)}x</div></div>
      <div class="card"><h3>CBPE Est. vs Realized Acc</h3><div class="metric">${fmtPct(cbpeAcc)} / ${fmtPct(realAcc)}</div><div class="sub">Gap: ${perf.estimation_gap_accuracy != null ? (perf.estimation_gap_accuracy * 100).toFixed(1) + '%' : 'awaiting labels'}</div></div>
      <div class="card"><h3>Multivariate Drift (PCA z)</h3><div class="metric">${dr.multivariate ? dr.multivariate.pca_recon_z.toFixed(2) : '0.00'}</div><div class="sub">MMD z: ${dr.multivariate ? dr.multivariate.mmd_z.toFixed(2) : '0.00'} | Drifted feats: ${(dr.drifted_features || []).length}</div></div>
      <div class="card"><h3>Control Plane Guard</h3><div class="metric ${cbClass}">${st.circuit_open ? 'CIRCUIT OPEN' : 'CLOSED-LOOP'}</div><div class="sub">${st.routing?.feature_fallback_mode ? 'Feature Fallback ACTIVE' : 'Standard Feature Path'}</div></div>
    `;

    const weights = st.routing?.weights || {};
    document.getElementById('routing-card').innerHTML = `
      <h3>Active Routing Policy (v${st.routing?.version || 1})</h3>
      <div style="margin-bottom:8px;">${Object.entries(weights).map(([m, w]) => `<span class="badge sev-MEDIUM" style="margin-right:6px;">${m}: ${(w*100).toFixed(0)}%</span>`).join('')}</div>
      <div class="sub">Reason: ${st.routing?.reason || '-'} | Canary: ${st.routing?.canary_model || 'none'}</div>
    `;

    document.getElementById('incidents-list').innerHTML = incs.length === 0
      ? '<div class="card">No incidents detected. System healthy.</div>'
      : incs.map(inc => `
        <div class="incident">
          <div class="inc-head">
            <div><strong>${inc.incident_id}</strong> &nbsp;<span class="badge sev-${inc.severity}">${inc.severity}</span> <span class="badge st-${inc.status}">${inc.status}</span> &nbsp;<code>${inc.incident_type}</code></div>
            <div class="sub">Onset: ${fmtTs(inc.estimated_onset_at)} → Detected: ${fmtTs(inc.detected_at)} (delay ${inc.detection_delay_s}s)${inc.mttr_s != null ? ` · MTTR ${inc.mttr_s}s` : ''}</div>
          </div>
          <div class="what">${inc.what_changed}</div>
          ${inc.responsible_features?.length ? `
            <div class="rca-box"><strong>Responsible Features</strong>
              <table><tr><th>Feature</th><th>Metric</th><th>Score</th><th>Importance</th><th>Detail</th></tr>
              ${inc.responsible_features.map(f => `<tr><td>${f.feature}</td><td>${f.metric}</td><td>${f.drift_score}</td><td>${f.model_importance}</td><td>${f.detail}</td></tr>`).join('')}
              </table>
            </div>` : ''}
          ${inc.responsible_components?.length ? `
            <div class="rca-box"><strong>Responsible Components</strong>
              <table><tr><th>Component</th><th>Metric</th><th>Current</th><th>Baseline</th><th>Delta</th></tr>
              ${inc.responsible_components.map(c => `<tr><td>${c.component}</td><td>${c.metric_name}</td><td>${c.current_value}</td><td>${c.baseline_value}</td><td>${c.delta_pct > 0 ? '+' : ''}${c.delta_pct}%</td></tr>`).join('')}
              </table>
            </div>` : ''}
          ${inc.responsible_segments?.length ? `
            <div class="rca-box"><strong>Top Affected Segments</strong>: ${inc.responsible_segments.slice(0, 3).map(s => `<code>${s.segment_column}=${s.segment_value}</code> (${s.metric_name}=${s.segment_value_metric}, Δ=${s.delta})`).join(' · ')}</div>` : ''}
          <div class="rca-box">
            <strong>Remediation Taken:</strong> ${inc.remediation_taken || inc.recommended_action}<br/>
            ${inc.verification_result ? `<strong>Verification:</strong> <code>${JSON.stringify(inc.verification_result)}</code>` : ''}
          </div>
        </div>
      `).join('');

    document.getElementById('audit-list').innerHTML = `<h3>Autonomous Action Audit Log</h3>` + (aud.length === 0
      ? '<div class="sub">No actions logged yet.</div>'
      : aud.slice(0, 15).map(a => `
        <div class="audit-item">
          <div><strong>${a.action}</strong> <span class="badge st-${a.outcome === 'RESOLVED' || a.outcome === 'APPLIED' ? 'RESOLVED' : 'OPEN'}">${a.outcome}</span> <span class="sub">${fmtTs(a.timestamp)}</span></div>
          <div class="sub">${a.reason}</div>
        </div>
      `).join(''));
  } catch (e) {
    console.error(e);
  }
}
refresh();
setInterval(refresh, 2000);
</script>
</body>
</html>
"""
