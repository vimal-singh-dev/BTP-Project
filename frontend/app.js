const $ = selector => document.querySelector(selector);

let history = [];
let activeFault = null;
let tauAlert = null;
let selectedAssessmentId = null;
let ws = null;
let refreshTimer = null;

async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`);
  return data;
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[ch]);
}

// ---------- Stream B Telemetry & WebSocket ----------
async function refreshTelemetry() {
  try {
    const data = await request('/api/telemetry');
    history = data.items || [];
    activeFault = data.active_fault;
    tauAlert = data.tau_alert;
    $('#fault').value = activeFault || 'clear';
    updateTelemetryUI(data.alerts || []);
  } catch (err) {
    $('#last-updated').textContent = 'API unavailable';
    $('#live-dot').style.background = '#c95946';
    $('#chart-empty').textContent = 'Unable to load telemetry. Check API connection.';
    $('#chart-empty').style.display = 'grid';
  }
}

function updateTelemetryUI(alerts) {
  const latest = history.at(-1);
  $('#last-updated').textContent = latest
    ? `Updated ${new Date(latest.recorded_at).toLocaleTimeString()}`
    : 'Waiting for readings';
  $('#live-dot').style.background = latest?.alert_triggered ? '#c95946' : '#2bd4a7';

  const cards = [
    { key: 'temperature_c', label: 'Temperature', unit: '°C', sym: '°C', cls: 'temp-symbol', digits: 3, range: [36.75, 37.25], rangeTxt: '36.75–37.25 °C' },
    { key: 'co2_percent', label: 'Carbon dioxide', unit: '%', sym: 'CO₂', cls: 'co2-symbol', digits: 3, range: [5.5, 6.5], rangeTxt: '5.5–6.5 %' },
    { key: 'o2_percent', label: 'Oxygen', unit: '%', sym: 'O₂', cls: 'o2-symbol', digits: 3, range: [4.5, 5.5], rangeTxt: '4.5–5.5 %' },
    { key: 'anomaly_score', label: 'Stream B Score (eₖ)', unit: '', sym: 'AE', cls: 'hum-symbol', digits: 4, range: [0, tauAlert ?? 99], rangeTxt: tauAlert != null ? `τ = ${tauAlert.toFixed(4)}` : '—' },
  ];

  $('#metrics').innerHTML = cards.map(c => {
    const val = latest?.[c.key];
    const out = val != null && (val < c.range[0] || val > c.range[1]);
    const disp = val == null ? '—' : `${Number(val).toFixed(c.digits)}${c.unit ? ` <small>${c.unit}</small>` : ''}`;
    return `<article class="metric-card">
      <div class="metric-top"><span class="metric-name">${c.label}</span><span class="metric-symbol ${c.cls}">${c.sym}</span></div>
      <strong class="metric-value ${out ? 'out-of-range' : ''}">${disp}</strong>
      <div class="metric-foot"><span>${out ? 'Anomaly / Out of range' : 'Nominal'}</span><span>${c.rangeTxt}</span></div>
    </article>`;
  }).join('');

  renderAlerts(alerts);
  $('#reading-count').textContent = history.length;
  drawTelemetryChart();
}

function renderAlerts(alerts) {
  $('#alert-count').textContent = alerts.length;
  if (!alerts.length) {
    $('#alerts').innerHTML = '<div class="empty-state"><span class="empty-icon">✓</span><div><strong>All clear</strong><p>No anomalies recorded.</p></div></div>';
    return;
  }
  $('#alerts').innerHTML = alerts.slice(0, 12).map(a =>
    `<div class="alert-row"><span class="alert-marker"></span><div><strong>${escapeHtml(a.alert || 'Anomaly')}</strong><small>T=${a.temperature_c}°C · CO₂=${a.co2_percent}% · eₖ=${Number(a.anomaly_score || 0).toFixed(4)}</small></div><time>${new Date(a.recorded_at).toLocaleTimeString()}</time></div>`
  ).join('');
}

function drawTelemetryChart() {
  const canvas = $('#chart');
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * ratio);
  canvas.height = Math.round(rect.height * ratio);
  const ctx = canvas.getContext('2d');
  ctx.scale(ratio, ratio);
  const width = rect.width, height = rect.height;
  const left = 36, right = 12, top = 12, bottom = 20;
  ctx.clearRect(0, 0, width, height);

  for (let i = 0; i < 5; i++) {
    const y = top + i * (height - top - bottom) / 4;
    ctx.strokeStyle = '#edf0f0'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(width - right, y); ctx.stroke();
  }
  $('#chart-empty').style.display = history.length ? 'none' : 'grid';
  if (!history.length) return;

  const maxAe = Math.max((tauAlert || 1.0) * 1.8, ...history.map(p => Number(p.anomaly_score || 0)), 1.2);
  const series = [
    { key: 'temperature_c', color: '#168b78', min: 36.5, max: 37.6 },
    { key: 'co2_percent', color: '#df914b', min: 4.0, max: 7.2 },
    { key: 'o2_percent', color: '#587ab6', min: 4.0, max: 6.2 },
    { key: 'anomaly_score', color: '#9b4dca', min: 0.0, max: maxAe },
  ];

  for (const s of series) {
    ctx.strokeStyle = s.color; ctx.lineWidth = 2; ctx.lineJoin = 'round'; ctx.beginPath();
    history.forEach((pt, idx) => {
      const x = left + idx * (width - left - right) / Math.max(history.length - 1, 1);
      const val = Number(pt[s.key] ?? 0);
      const y = top + (s.max - val) / (s.max - s.min) * (height - top - bottom);
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  // Draw tau_alert dashed threshold line
  if (tauAlert != null) {
    const yTau = top + (maxAe - tauAlert) / maxAe * (height - top - bottom);
    ctx.save();
    ctx.strokeStyle = '#c95946';
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(left, yTau);
    ctx.lineTo(width - right, yTau);
    ctx.stroke();
    ctx.fillStyle = '#c95946';
    ctx.font = '10px "DM Mono", monospace';
    ctx.fillText(`τ=${tauAlert.toFixed(3)}`, left + 4, Math.max(12, yTau - 4));
    ctx.restore();
  }
}

function connectWebSocket() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  ws = new WebSocket(`${proto}//${location.host}/ws/v1/incubators/alerts`);
  ws.onmessage = () => refreshTelemetry();
  ws.onclose = () => {
    setTimeout(connectWebSocket, 4000);
  };
}

$('#fault').addEventListener('change', async event => {
  const select = event.currentTarget;
  select.disabled = true;
  try {
    await request(`/api/fault/${encodeURIComponent(select.value)}`, { method: 'POST' });
    await refreshTelemetry();
  } catch (err) {
    select.value = activeFault || 'clear';
  } finally {
    select.disabled = false;
  }
});

// ---------- Stream A: Upload, Queue, XAI & Sign-off ----------
$('#image-file').addEventListener('change', event => {
  const f = event.currentTarget.files[0];
  $('#file-name').textContent = f ? f.name : 'No file selected';
  $('#upload-status').textContent = '';
  $('#upload-status').classList.remove('error');
});

$('#upload').addEventListener('submit', async event => {
  event.preventDefault();
  const form = event.currentTarget;
  const file = $('#image-file').files[0];
  if (!file) return;
  const statusEl = $('#upload-status');
  statusEl.classList.remove('error');
  const btn = $('#upload-button');
  btn.disabled = true;
  btn.querySelector('span').textContent = 'Running Stream A…';
  statusEl.textContent = 'Preprocessing ROI + CLAHE + ONNX inference + Grad-CAM…';

  try {
    const res = await request('/api/v1/embryos/analyze', { method: 'POST', body: new FormData(form) });
    statusEl.textContent = `Assessed ${res.embryo_well_id}: Gardner ${res.gardner_score} · p_imp ${(res.implantation_p * 100).toFixed(1)}% · ${res.latency_ms} ms`;
    await refreshQueue();
    await loadXai(res.assessment_id);
  } catch (err) {
    statusEl.textContent = err.message;
    statusEl.classList.add('error');
  } finally {
    btn.disabled = false;
    btn.querySelector('span').textContent = 'Run Stream A AI';
  }
});

async function refreshQueue() {
  const cycle = ($('#cycle-hash').value || 'cycle-demo-01').trim();
  try {
    const data = await request(`/api/v1/cycles/${encodeURIComponent(cycle)}/rank`);
    const rows = data.embryos || [];
    const tbody = $('#queue-body');
    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="5" class="muted-cell">No embryos assessed for this cycle yet.</td></tr>';
      return;
    }
    tbody.innerHTML = rows.map(r => {
      const status = r.review_decision || 'pending';
      const badgeCls = status === 'approved' ? 'badge-approved' : status === 'overridden' ? 'badge-overridden' : 'badge-pending';
      const selCls = r.assessment_id === selectedAssessmentId ? 'selected' : '';
      return `<tr class="${selCls}" data-id="${escapeHtml(r.assessment_id)}">
        <td><strong>${escapeHtml(r.embryo_well_id)}</strong></td>
        <td><b>${escapeHtml(r.review_override_grade || r.gardner_score)}</b></td>
        <td>${(r.implantation_p * 100).toFixed(1)}%</td>
        <td>${r.milestones?.tB ?? '—'}</td>
        <td><span class="badge-status ${badgeCls}">${escapeHtml(status)}</span></td>
      </tr>`;
    }).join('');

    tbody.querySelectorAll('tr[data-id]').forEach(tr => {
      tr.addEventListener('click', () => loadXai(tr.dataset.id));
    });
  } catch (err) {
    console.error(err);
  }
}

$('#refresh-queue').addEventListener('click', refreshQueue);

async function loadXai(assessmentId) {
  try {
    const x = await request(`/api/v1/embryos/${encodeURIComponent(assessmentId)}/xai`);
    selectedAssessmentId = assessmentId;
    $('#signoff-btn').disabled = false;
    $('#xai-gardner-pill').textContent = `Gardner ${x.gardner_score}`;
    $('#xai-grade').textContent = x.review_override_grade || x.gardner_score;
    $('#xai-imp').textContent = `${(x.implantation_p * 100).toFixed(1)}%`;
    $('#xai-meta').textContent = `${x.is_blurry ? 'BLUR' : 'Sharp'} (${x.blur_score})`;

    if (x.original_png_b64) {
      $('#xai-orig').src = x.original_png_b64;
      $('#xai-orig').style.display = 'block';
      $('#xai-empty').style.display = 'none';
    }
    if (x.gradcam_png_b64) {
      $('#xai-cam').src = x.gradcam_png_b64;
      $('#xai-cam').style.display = $('#cam-toggle').checked ? 'block' : 'none';
      $('#xai-cam').style.opacity = $('#cam-opacity').value;
    }

    const mk = x.milestones || {};
    $('#mk-grid').innerHTML = ['t2', 't4', 't8', 'tM', 'tB'].map(k =>
      `<div><span>${k}</span><b>${mk[k] != null ? `${mk[k]}h` : '—'}</b></div>`
    ).join('');

    drawAttentionChart(x.attn_weights || []);
    $('#signoff-status').textContent = x.review_decision
      ? `Signed off (${x.review_decision}) by ${x.reviewed_by} at ${new Date(x.reviewed_at).toLocaleTimeString()}`
      : 'Awaiting embryologist clinical sign-off.';
    await refreshQueue();
  } catch (err) {
    console.error(err);
  }
}

function drawAttentionChart(weights) {
  const canvas = $('#attn-chart');
  const rect = canvas.getBoundingClientRect();
  if (!rect.width) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * ratio);
  canvas.height = Math.round(72 * ratio);
  const ctx = canvas.getContext('2d');
  ctx.scale(ratio, ratio);
  const w = rect.width, h = 72;
  ctx.clearRect(0, 0, w, h);
  if (!weights.length) return;
  const maxW = Math.max(...weights, 0.01);
  const barW = (w - 16) / weights.length;
  weights.forEach((val, i) => {
    const bh = (val / maxW) * (h - 18);
    ctx.fillStyle = '#168b78';
    ctx.fillRect(8 + i * barW + 2, h - 10 - bh, Math.max(4, barW - 4), bh);
  });
}

$('#cam-toggle').addEventListener('change', e => {
  if ($('#xai-cam').src) $('#xai-cam').style.display = e.currentTarget.checked ? 'block' : 'none';
});
$('#cam-opacity').addEventListener('input', e => {
  $('#xai-cam').style.opacity = e.currentTarget.value;
});

$('#signoff-form').addEventListener('submit', async event => {
  event.preventDefault();
  if (!selectedAssessmentId) return;
  const payload = {
    reviewer: $('#reviewer-name').value,
    decision: $('#signoff-decision').value,
    override_grade: $('#override-grade').value.trim() || null,
    note: $('#signoff-note').value.trim(),
  };
  try {
    const res = await request(`/api/v1/embryos/${encodeURIComponent(selectedAssessmentId)}/signoff`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    $('#signoff-status').textContent = `Saved ${res.review_decision} by ${res.reviewed_by} to immutable audit log.`;
    await refreshQueue();
  } catch (err) {
    $('#signoff-status').textContent = err.message;
  }
});

// ---------- Health & Benchmarks ----------
async function loadHealthAndBenchmarks() {
  try {
    const health = await request('/api/health');
    const m = health.models || {};
    $('#stream-a-badge').textContent = m.stream_a_ready ? `${m.stream_a_mode}` : 'Stream A Loading';
    $('#model-status-sub').textContent = m.stream_a_ready && m.stream_b_ready ? 'Stream A & B Ready' : 'Partial Readiness';
  } catch (_) {}

  try {
    const bm = await request('/api/v1/models/metrics');
    const cards = [];
    if (bm.stream_b) {
      const sb = bm.stream_b;
      cards.push(`<div class="bench-card"><h4>Stream B · LSTM Autoencoder</h4>
        <div class="bench-kv"><span>Overall PR-AUC</span><b>${sb.overall_pr_auc}</b></div>
        <div class="bench-kv"><span>Overall ROC-AUC</span><b>${sb.overall_roc_auc}</b></div>
        <div class="bench-kv"><span>False Alarm Rate</span><b>${sb.nominal_false_alarm_rate_pct}%</b></div>
        <div class="bench-kv"><span>P99 Latency</span><b>${sb.p99_inference_latency_ms} ms</b></div>
      </div>`);
    }
    const sa = bm.stream_a_stage2 || bm.stream_a_stage1;
    if (sa) {
      const g = sa.consortium_gold_300 || sa.patient_grouped_val || {};
      cards.push(`<div class="bench-card"><h4>Stream A · ${bm.stream_a_stage2 ? 'CNN–Bi-LSTM' : 'EfficientNet-B3'}</h4>
        <div class="bench-kv"><span>Gold-300 Macro-F1</span><b>${g.mean_macro_f1 ?? '—'}</b></div>
        <div class="bench-kv"><span>EXP QWK (κw)</span><b>${g.exp_qwk ?? '—'}</b></div>
        <div class="bench-kv"><span>Implantation AUC</span><b>${g.imp_auc_roc ?? '—'}</b></div>
        <div class="bench-kv"><span>Implantation ECE</span><b>${g.imp_ece ?? '—'}</b></div>
      </div>`);
    }
    $('#benchmarks-body').innerHTML = cards.length ? cards.join('') : 'No evaluation reports found yet.';
  } catch (_) {
    $('#benchmarks-body').textContent = 'Unable to load evaluation reports.';
  }
}

window.addEventListener('resize', drawTelemetryChart);
refreshTelemetry();
refreshQueue();
loadHealthAndBenchmarks();
connectWebSocket();
refreshTimer = window.setInterval(refreshTelemetry, 2000);
window.addEventListener('pagehide', () => window.clearInterval(refreshTimer));
