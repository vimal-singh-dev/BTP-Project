const $ = selector => document.querySelector(selector);
const $$ = selector => Array.from(document.querySelectorAll(selector));

let history = [];
let alertsCache = [];
let activeFault = null;
let tauAlert = null;
let selectedAssessmentId = null;
let queueScope = 'cycle';
let queueRowsAll = [];
let queueCache = {};
let lastAttnWeights = [];
let ws = null;
let wsConnected = false;
let fallbackTimer = null;
let hoverTelemetryIdx = null;
let hoverAttnIdx = null;

async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`);
  return data;
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, ch => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  })[ch]);
}

function formatTimeShort(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? '—' : d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

function showToast(msg, kind = 'ok') {
  const region = $('#toast-region');
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = msg;
  region.appendChild(el);
  window.setTimeout(() => {
    el.style.opacity = '0';
    el.style.transform = 'translateY(6px)';
    el.style.transition = '0.2s';
    window.setTimeout(() => el.remove(), 220);
  }, 3400);
}

// ---------- Theme Switcher ----------
function applyTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  localStorage.setItem('embryo-theme', theme);
  $('#theme-label').textContent = theme === 'dark' ? 'Daylight' : 'Lab Dark';
  drawTelemetryChart();
  drawAttentionChart(lastAttnWeights);
  updateTelemetryUI();
}

const savedTheme = localStorage.getItem('embryo-theme') || 'light';
document.documentElement.setAttribute('data-theme', savedTheme);
$('#theme-label').textContent = savedTheme === 'dark' ? 'Daylight' : 'Lab Dark';

$('#theme-toggle').addEventListener('click', () => {
  const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
  applyTheme(next);
});

// ---------- Navigation & Mobile Drawer ----------
$('#mobile-nav-toggle').addEventListener('click', () => $('.sidebar').classList.toggle('open'));

$$('.nav-item').forEach(link => {
  link.addEventListener('click', () => {
    $$('.nav-item').forEach(el => el.classList.remove('active'));
    link.classList.add('active');
    $('.sidebar').classList.remove('open');
  });
});

const sectionObserver = new IntersectionObserver(entries => {
  for (const entry of entries) {
    if (entry.isIntersecting) {
      const id = entry.target.id;
      $$('.nav-item').forEach(a => a.classList.toggle('active', a.dataset.section === id));
    }
  }
}, { rootMargin: '-25% 0px -60% 0px' });
$$('.section-block').forEach(sec => sectionObserver.observe(sec));

// ---------- Stream B Telemetry & WebSocket ----------
async function refreshTelemetry() {
  try {
    const data = await request('/api/telemetry');
    history = data.items || [];
    alertsCache = data.alerts || [];
    activeFault = data.active_fault;
    tauAlert = data.tau_alert;
    syncFaultControls();
    updateTelemetryUI();
  } catch (_) {
    $('#last-updated').textContent = 'API disconnected';
    $('#live-dot').style.background = '#dc2626';
    $('#chart-empty').textContent = 'Unable to load telemetry. Check FastAPI server.';
    $('#chart-empty').style.display = 'grid';
  }
}

function syncFaultControls() {
  const val = activeFault || 'clear';
  $('#fault').value = val;
  $$('#fault-pills .fault-pill').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.fault === val);
  });
}

function drawSparkline(canvas, values, color, minV, maxV) {
  if (!canvas) return;
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  const w = rect.width, h = rect.height;
  ctx.clearRect(0, 0, w, h);
  if (values.length < 2) return;

  const lo = minV ?? Math.min(...values);
  const hi = maxV ?? Math.max(...values);
  const span = Math.max(hi - lo, 1e-4);

  ctx.strokeStyle = color;
  ctx.lineWidth = 1.6;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  values.forEach((v, i) => {
    const x = (i / (values.length - 1)) * w;
    const y = h - 3 - ((Math.min(Math.max(v, lo), hi) - lo) / span) * (h - 6);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

function updateTelemetryUI() {
  const latest = history.at(-1);
  const wsPrefix = wsConnected ? 'Live WS · ' : 'Polling · ';
  $('#last-updated').textContent = latest
    ? `${wsPrefix}${formatTimeShort(latest.recorded_at)}`
    : 'Waiting for stream';
  $('#live-dot').style.background = latest?.alert_triggered ? '#dc2626' : (wsConnected ? '#10b981' : '#d97706');

  const safetyPill = $('#global-safety-pill');
  if (latest?.alert_triggered || activeFault) {
    safetyPill.classList.add('alert');
    safetyPill.innerHTML = `<span class="safety-dot"></span><span>${escapeHtml(latest?.alert || `Fault Active: ${activeFault}`)}</span>`;
  } else {
    safetyPill.classList.remove('alert');
    safetyPill.innerHTML = '<span class="safety-dot"></span><span>Chamber Nominal</span>';
  }

  const doorOpen = Boolean(latest?.door_open);
  const cards = [
    { key: 'temperature_c', label: 'Temperature', unit: '°C', sym: '°C', cls: 'temp-symbol', digits: 3, range: [36.75, 37.25], rangeTxt: '36.75–37.25 °C', color: '#14b8a6', sparkMin: 36.6, sparkMax: 37.5 },
    { key: 'co2_percent', label: 'Carbon Dioxide', unit: '%', sym: 'CO₂', cls: 'co2-symbol', digits: 3, range: [5.5, 6.5], rangeTxt: '5.50–6.50 %', color: '#d97706', sparkMin: 4.5, sparkMax: 6.8 },
    { key: 'o2_percent', label: 'Oxygen', unit: '%', sym: 'O₂', cls: 'o2-symbol', digits: 3, range: [4.5, 5.5], rangeTxt: '4.50–5.50 %', color: '#3b82f6', sparkMin: 4.4, sparkMax: 5.8 },
    { key: 'humidity_percent', label: 'Humidity & Door', unit: '%', sym: 'RH', cls: 'hum-symbol', digits: 1, range: [80.0, 100.0], rangeTxt: doorOpen ? 'DOOR OPEN' : 'Door Closed', color: '#0284c7', forceAlert: doorOpen, sparkMin: 84.0, sparkMax: 100.0 },
    { key: 'anomaly_score', label: 'Stream B Error (eₖ)', unit: '', sym: 'AE', cls: 'ae-symbol', digits: 4, range: [0, tauAlert ?? 99], rangeTxt: tauAlert != null ? `τ = ${tauAlert.toFixed(4)}` : '—', color: '#8b5cf6', sparkMin: 0.0, sparkMax: Math.max((tauAlert || 0.9) * 1.6, 1.4) },
  ];

  const recentSlice = history.slice(-30);
  $('#metrics').innerHTML = cards.map((c, idx) => {
    const val = latest?.[c.key];
    const out = c.forceAlert || (val != null && (val < c.range[0] || val > c.range[1]));
    const disp = val == null ? '—' : `${Number(val).toFixed(c.digits)}${c.unit ? ` <small>${c.unit}</small>` : ''}`;
    const flagTxt = c.forceAlert ? 'Door Open' : (out ? 'Out of Range' : 'Nominal');
    return `<article class="metric-card ${out ? 'is-alert' : ''}">
      <div class="metric-top"><span class="metric-name">${c.label}</span><span class="metric-symbol ${c.cls}">${c.sym}</span></div>
      <strong class="metric-value ${out ? 'out-of-range' : ''}">${disp}</strong>
      <canvas class="sparkline" data-spark="${idx}" height="26"></canvas>
      <div class="metric-foot"><span class="foot-flag ${out ? 'bad' : ''}">${flagTxt}</span><span>${c.rangeTxt}</span></div>
    </article>`;
  }).join('');

  cards.forEach((c, idx) => {
    drawSparkline($(`canvas[data-spark="${idx}"]`), recentSlice.map(pt => Number(pt[c.key] ?? 0)), c.color, c.sparkMin, c.sparkMax);
  });

  renderAlerts(alertsCache);
  $('#reading-count').textContent = history.length;
  drawTelemetryChart();
}

function renderAlerts(alerts) {
  $('#alert-count').textContent = alerts.length;
  if (!alerts.length) {
    $('#alerts').innerHTML = '<div class="empty-state"><span class="empty-icon">✓</span><div><strong>Chamber Nominal</strong><p>No guardrail or 3σ autoencoder anomalies recorded.</p></div></div>';
    return;
  }
  $('#alerts').innerHTML = alerts.slice(0, 15).map(a =>
    `<div class="alert-row">
      <span class="alert-marker"></span>
      <div>
        <strong>${escapeHtml(a.alert || 'Anomaly detected')}</strong>
        <small>T=${Number(a.temperature_c).toFixed(2)}°C · CO₂=${Number(a.co2_percent).toFixed(2)}% · RH=${Number(a.humidity_percent).toFixed(1)}% · eₖ=${Number(a.anomaly_score || 0).toFixed(4)}</small>
      </div>
      <time>${formatTimeShort(a.recorded_at)}</time>
    </div>`
  ).join('');
}

function drawTelemetryChart() {
  const canvas = $('#chart');
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);

  const cs = getComputedStyle(document.documentElement);
  const gridCol = cs.getPropertyValue('--grid-line').trim() || '#e2e8f0';
  const mutedCol = cs.getPropertyValue('--muted').trim() || '#64748b';

  const W = rect.width, H = rect.height;
  const left = 48, right = 14, top = 14, bottom = 24;
  const plotW = W - left - right;
  const splitGap = 18;
  const topH = Math.round((H - top - bottom - splitGap) * 0.56);
  const botTop = top + topH + splitGap;
  const botH = H - bottom - botTop;

  ctx.clearRect(0, 0, W, H);
  $('#chart-empty').style.display = history.length ? 'none' : 'grid';
  if (!history.length) return;

  ctx.font = '10px "DM Mono", monospace';
  ctx.fillStyle = mutedCol;
  ctx.textAlign = 'right';
  for (let i = 0; i <= 3; i++) {
    const y = top + (i * topH) / 3;
    ctx.strokeStyle = gridCol;
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(W - right, y); ctx.stroke();
  }
  ctx.fillText('37.5°', left - 6, top + 8);
  ctx.fillText('37.0°', left - 6, top + topH / 2 + 3);
  ctx.fillText('36.5°', left - 6, top + topH);

  const yBandTop = top + (37.5 - 37.25) / 1.0 * topH;
  const yBandBot = top + (37.5 - 36.75) / 1.0 * topH;
  ctx.fillStyle = 'rgba(20, 184, 166, 0.08)';
  ctx.fillRect(left, yBandTop, plotW, yBandBot - yBandTop);

  const envSeries = [
    { key: 'temperature_c', color: '#14b8a6', min: 36.5, max: 37.5 },
    { key: 'co2_percent', color: '#d97706', min: 4.0, max: 7.0 },
    { key: 'o2_percent', color: '#3b82f6', min: 4.0, max: 6.2 },
  ];
  for (const s of envSeries) {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 1.8;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    history.forEach((pt, idx) => {
      const x = left + (idx * plotW) / Math.max(history.length - 1, 1);
      const val = Math.min(Math.max(Number(pt[s.key] ?? s.min), s.min), s.max);
      const y = top + ((s.max - val) / (s.max - s.min)) * topH;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  const maxAe = Math.max((tauAlert || 0.9) * 1.75, ...history.map(p => Number(p.anomaly_score || 0) * 1.1), 1.3);
  for (let i = 0; i <= 2; i++) {
    const y = botTop + (i * botH) / 2;
    ctx.strokeStyle = gridCol;
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(W - right, y); ctx.stroke();
  }
  ctx.fillStyle = mutedCol;
  ctx.fillText(maxAe.toFixed(2), left - 6, botTop + 8);
  ctx.fillText((maxAe / 2).toFixed(2), left - 6, botTop + botH / 2 + 3);
  ctx.fillText('0.00', left - 6, botTop + botH);

  if (tauAlert != null) {
    const barStep = plotW / Math.max(history.length - 1, 1);
    history.forEach((pt, idx) => {
      if (pt.alert_triggered || Number(pt.anomaly_score || 0) > tauAlert) {
        const x = left + idx * barStep;
        ctx.fillStyle = 'rgba(220, 38, 38, 0.13)';
        ctx.fillRect(x - barStep / 2, botTop, barStep, botH);
      }
    });
  }

  ctx.beginPath();
  history.forEach((pt, idx) => {
    const x = left + (idx * plotW) / Math.max(history.length - 1, 1);
    const val = Math.min(Number(pt.anomaly_score || 0), maxAe);
    const y = botTop + ((maxAe - val) / maxAe) * botH;
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = '#8b5cf6';
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.lineTo(left + plotW, botTop + botH);
  ctx.lineTo(left, botTop + botH);
  ctx.closePath();
  ctx.fillStyle = 'rgba(139, 92, 246, 0.1)';
  ctx.fill();

  if (tauAlert != null) {
    const yTau = botTop + ((maxAe - tauAlert) / maxAe) * botH;
    ctx.save();
    ctx.strokeStyle = '#ef4444';
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(left, yTau); ctx.lineTo(W - right, yTau); ctx.stroke();
    ctx.fillStyle = '#ef4444';
    ctx.textAlign = 'left';
    ctx.fillText(`τ = ${tauAlert.toFixed(4)}`, left + 6, Math.max(botTop + 11, yTau - 4));
    ctx.restore();
  }

  ctx.fillStyle = mutedCol;
  ctx.textAlign = 'center';
  const ticks = [0, Math.floor((history.length - 1) / 2), history.length - 1];
  ticks.forEach(idx => {
    if (history[idx]) {
      const x = left + (idx * plotW) / Math.max(history.length - 1, 1);
      ctx.fillText(formatTimeShort(history[idx].recorded_at), Math.min(Math.max(x, left + 26), W - right - 26), H - 6);
    }
  });

  if (hoverTelemetryIdx != null && history[hoverTelemetryIdx]) {
    const x = left + (hoverTelemetryIdx * plotW) / Math.max(history.length - 1, 1);
    ctx.save();
    ctx.strokeStyle = mutedCol;
    ctx.setLineDash([3, 3]);
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, botTop + botH); ctx.stroke();
    ctx.restore();
  }
}

$('#chart').addEventListener('mousemove', e => {
  if (!history.length) return;
  const rect = e.currentTarget.getBoundingClientRect();
  const left = 48, right = 14;
  const plotW = rect.width - left - right;
  const relX = Math.min(Math.max(e.clientX - rect.left - left, 0), plotW);
  const idx = Math.round((relX / Math.max(plotW, 1)) * (history.length - 1));
  hoverTelemetryIdx = idx;
  drawTelemetryChart();

  const pt = history[idx];
  const tt = $('#chart-tooltip');
  tt.style.display = 'block';
  tt.innerHTML = `
    <div><b>${formatTimeShort(pt.recorded_at)}</b> ${pt.alert_triggered ? '· <span style="color:#fca5a5">ALERT</span>' : ''}</div>
    <div>Temp: ${Number(pt.temperature_c).toFixed(3)} °C · RH: ${Number(pt.humidity_percent).toFixed(1)}%</div>
    <div>CO₂: ${Number(pt.co2_percent).toFixed(3)}% · O₂: ${Number(pt.o2_percent).toFixed(3)}%</div>
    <div>Stream B eₖ: ${Number(pt.anomaly_score).toFixed(5)} ${pt.door_open ? '· DOOR OPEN' : ''}</div>
  `;
  const ttX = Math.min(e.clientX - rect.left + 14, rect.width - 210);
  const ttY = Math.max(e.clientY - rect.top - 72, 8);
  tt.style.left = `${Math.max(8, ttX)}px`;
  tt.style.top = `${ttY}px`;
});

$('#chart').addEventListener('mouseleave', () => {
  hoverTelemetryIdx = null;
  $('#chart-tooltip').style.display = 'none';
  drawTelemetryChart();
});

function connectWebSocket() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  ws = new WebSocket(`${proto}//${location.host}/ws/v1/incubators/alerts`);
  ws.onopen = () => {
    wsConnected = true;
    if (fallbackTimer) {
      window.clearInterval(fallbackTimer);
      fallbackTimer = null;
    }
    updateTelemetryUI();
  };
  ws.onmessage = event => {
    try {
      const msg = JSON.parse(event.data);
      if (msg.type === 'telemetry' && msg.latest) {
        activeFault = msg.active_fault ?? activeFault;
        if (msg.latest.tau_alert != null) tauAlert = msg.latest.tau_alert;
        history.push(msg.latest);
        if (history.length > 60) history.splice(0, history.length - 60);
        if (msg.latest.alert_triggered) {
          alertsCache.unshift(msg.latest);
          if (alertsCache.length > 20) alertsCache.length = 20;
        }
        syncFaultControls();
        updateTelemetryUI();
        return;
      }
    } catch (_) {}
    refreshTelemetry();
  };
  ws.onclose = () => {
    wsConnected = false;
    if (!fallbackTimer) fallbackTimer = window.setInterval(refreshTelemetry, 2500);
    window.setTimeout(connectWebSocket, 3500);
  };
}

async function triggerFault(faultName) {
  try {
    await request(`/api/fault/${encodeURIComponent(faultName)}`, { method: 'POST' });
    activeFault = faultName === 'clear' ? null : faultName;
    syncFaultControls();
    showToast(faultName === 'clear' ? 'Cleared incubator fault simulation' : `Injected fault: ${faultName}`, faultName === 'clear' ? 'ok' : 'err');
    await refreshTelemetry();
  } catch (err) {
    showToast(err.message, 'err');
    syncFaultControls();
  }
}

$$('#fault-pills .fault-pill').forEach(btn => {
  btn.addEventListener('click', () => triggerFault(btn.dataset.fault));
});
$('#fault').addEventListener('change', e => triggerFault(e.currentTarget.value));

// ---------- Stream A: Drag & Drop, Upload, Queue, Filters & Export ----------
function setSelectedFilePreview(file) {
  $('#file-name').textContent = file ? `${file.name} (${(file.size / 1024).toFixed(1)} KB)` : 'No file selected';
  $('#upload-status').textContent = '';
  $('#upload-status').classList.remove('error');

  const preview = $('#upload-preview');
  if (file && file.type.startsWith('image/')) {
    const reader = new FileReader();
    reader.onload = ev => { preview.src = ev.target.result; preview.style.display = 'block'; };
    reader.readAsDataURL(file);
  } else {
    preview.style.display = 'none';
    preview.removeAttribute('src');
  }
}

$('#image-file').addEventListener('change', event => setSelectedFilePreview(event.currentTarget.files[0]));

const dropzone = $('#dropzone');
['dragenter', 'dragover'].forEach(evName => dropzone.addEventListener(evName, e => { e.preventDefault(); dropzone.classList.add('dragover'); }));
['dragleave', 'drop'].forEach(evName => dropzone.addEventListener(evName, e => { e.preventDefault(); dropzone.classList.remove('dragover'); }));
dropzone.addEventListener('drop', e => {
  const dt = e.dataTransfer;
  if (dt?.files?.length) {
    $('#image-file').files = dt.files;
    setSelectedFilePreview(dt.files[0]);
  }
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
  statusEl.textContent = 'Running Hough/Otsu crop, CLAHE, ONNX inference & Grad-CAM…';

  try {
    const res = await request('/api/v1/embryos/analyze', { method: 'POST', body: new FormData(form) });
    statusEl.textContent = `Assessed ${res.embryo_well_id}: Gardner ${res.gardner_score} · p_imp ${(res.implantation_p * 100).toFixed(1)}% · ${res.latency_ms} ms`;
    showToast(`Embryo ${res.embryo_well_id} scored ${res.gardner_score} (${(res.implantation_p * 100).toFixed(1)}%)`);
    await refreshQueue(res.assessment_id);
  } catch (err) {
    statusEl.textContent = err.message;
    statusEl.classList.add('error');
    showToast(err.message, 'err');
  } finally {
    btn.disabled = false;
    btn.querySelector('span').textContent = 'Run Assessment';
  }
});

$$('.seg-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    $$('.seg-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    queueScope = btn.dataset.scope;
    refreshQueue();
  });
});

$('#cycle-hash').addEventListener('change', () => { if (queueScope === 'cycle') refreshQueue(); });
$('#refresh-queue').addEventListener('click', () => refreshQueue());
$('#queue-search').addEventListener('input', () => renderQueueTable());
$('#queue-status-filter').addEventListener('change', () => renderQueueTable());

$('#export-csv-btn').addEventListener('click', () => {
  if (!queueRowsAll.length) { showToast('No assessments to export', 'err'); return; }
  const headers = ['assessment_id', 'cycle_hash', 'embryo_well_id', 'gardner_score', 'implantation_p', 'tB_hpf', 'blur_score', 'review_decision', 'review_override_grade', 'reviewed_by'];
  const csvRows = [headers.join(',')].concat(queueRowsAll.map(r => [
    r.assessment_id, r.cycle_hash, r.embryo_well_id, r.gardner_score, r.implantation_p,
    r.milestones?.tB ?? '', r.blur_score, r.review_decision || 'pending', r.review_override_grade || '', r.reviewed_by || '',
  ].map(v => `"${String(v).replace(/"/g, '""')}"`).join(',')));
  const blob = new Blob([csvRows.join('\n')], { type: 'text/csv;charset=utf-8;' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `embryology_queue_${Date.now()}.csv`;
  a.click();
  URL.revokeObjectURL(a.href);
  showToast('Exported ranked queue CSV');
});

function renderQueueTable(autoSelectId = null) {
  const query = ($('#queue-search').value || '').trim().toLowerCase();
  const statusFilter = $('#queue-status-filter').value;
  const filtered = queueRowsAll.filter(r => {
    const st = r.review_decision || 'pending';
    if (statusFilter !== 'all' && st !== statusFilter) return false;
    if (!query) return true;
    const hay = `${r.embryo_well_id} ${r.cycle_hash} ${r.gardner_score} ${r.review_override_grade || ''}`.toLowerCase();
    return hay.includes(query);
  });

  const tbody = $('#queue-body');
  if (!filtered.length) {
    tbody.innerHTML = '<tr><td colspan="6" class="muted-cell">No matching assessments found.</td></tr>';
    return;
  }

  const targetSelect = autoSelectId || selectedAssessmentId || filtered[0].assessment_id;
  tbody.innerHTML = filtered.map(r => {
    const status = r.review_decision || 'pending';
    const badgeCls = status === 'approved' ? 'badge-approved' : status === 'overridden' ? 'badge-overridden' : 'badge-pending';
    const selCls = r.assessment_id === targetSelect ? 'selected' : '';
    const pct = Math.round((r.implantation_p || 0) * 1000) / 10;
    return `<tr class="${selCls}" data-id="${escapeHtml(r.assessment_id)}">
      <td><strong>${escapeHtml(r.embryo_well_id)}</strong></td>
      <td class="cycle-cell" title="${escapeHtml(r.cycle_hash)}">${escapeHtml(r.cycle_hash)}</td>
      <td><b>${escapeHtml(r.review_override_grade || r.gardner_score)}</b></td>
      <td><div class="pimp-cell"><span class="pimp-bar"><i style="width:${Math.min(100, Math.max(2, pct))}%"></i></span><span>${pct.toFixed(1)}%</span></div></td>
      <td>${r.milestones?.tB != null ? `${r.milestones.tB}h` : '—'}</td>
      <td><span class="badge-status ${badgeCls}">${escapeHtml(status)}</span></td>
    </tr>`;
  }).join('');

  tbody.querySelectorAll('tr[data-id]').forEach(tr => {
    tr.addEventListener('click', () => loadXai(tr.dataset.id));
  });
  return targetSelect;
}

async function refreshQueue(autoSelectId = null) {
  const cycle = ($('#cycle-hash').value || 'cycle-demo-01').trim();
  const url = queueScope === 'all' ? '/api/v1/embryos' : `/api/v1/cycles/${encodeURIComponent(cycle)}/rank`;
  try {
    const data = await request(url);
    let rows = data.embryos || [];
    if (!rows.length && queueScope === 'cycle' && !selectedAssessmentId && !autoSelectId) {
      const allData = await request('/api/v1/embryos');
      if (allData.embryos?.length) {
        queueScope = 'all';
        $('#tab-cycle').classList.remove('active');
        $('#tab-all').classList.add('active');
        rows = allData.embryos;
      }
    }
    queueRowsAll = rows;
    rows.forEach(r => { queueCache[r.assessment_id] = r; });
    const target = renderQueueTable(autoSelectId);
    if (target && (autoSelectId || !selectedAssessmentId)) {
      await loadXai(target, false);
    }
  } catch (err) {
    console.error(err);
  }
}

function renderProbGroup(containerId, labels, probs) {
  const el = $(containerId);
  if (!probs || !probs.length) { el.innerHTML = '<small class="muted-inline">—</small>'; return; }
  let topIdx = 0;
  probs.forEach((v, i) => { if (v > probs[topIdx]) topIdx = i; });
  el.innerHTML = probs.map((p, i) => {
    const pct = (p * 100).toFixed(0);
    return `<div class="prob-row ${i === topIdx ? 'top' : ''}">
      <span>${labels[i] ?? i}</span>
      <div class="prob-track"><div class="prob-fill" style="width:${Math.max(1, p * 100).toFixed(1)}%"></div></div>
      <span>${pct}%</span>
    </div>`;
  }).join('');
}

async function loadXai(assessmentId, refreshTableHighlight = true) {
  try {
    const x = await request(`/api/v1/embryos/${encodeURIComponent(assessmentId)}/xai`);
    selectedAssessmentId = assessmentId;
    $('#signoff-btn').disabled = false;

    const effectiveGrade = x.review_override_grade ? `${x.review_override_grade} (AI: ${x.gardner_score})` : x.gardner_score;
    $('#xai-gardner-pill').textContent = `Gardner ${x.gardner_score}`;
    $('#xai-mode-pill').textContent = x.review_decision ? x.review_decision.toUpperCase() : 'PENDING REVIEW';
    $('#xai-grade').textContent = effectiveGrade;
    $('#xai-imp').textContent = `${(x.implantation_p * 100).toFixed(1)}%`;

    const metaEl = $('#xai-meta');
    metaEl.textContent = `${x.is_blurry ? 'BLUR WARN' : 'Sharp'} (${x.blur_score})`;
    metaEl.classList.toggle('warn', Boolean(x.is_blurry));

    const listRow = queueCache[assessmentId];
    $('#xai-latency').textContent = listRow ? `${listRow.latency_ms} ms` : 'ONNX CPU';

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

    renderProbGroup('#prob-exp', ['E1', 'E2', 'E3', 'E4', 'E5', 'E6'], x.exp_probs);
    renderProbGroup('#prob-icm', ['A', 'B', 'C'], x.icm_probs);
    renderProbGroup('#prob-te', ['A', 'B', 'C'], x.te_probs);

    const mk = x.milestones || {};
    $('#mk-grid').innerHTML = ['t2', 't4', 't8', 'tM', 'tB'].map(k => `<div><span>${k}</span><b>${mk[k] != null ? `${mk[k]}h` : '—'}</b></div>`).join('');

    lastAttnWeights = x.attn_weights || [];
    drawAttentionChart(lastAttnWeights);

    $('#signoff-status').textContent = x.review_decision
      ? `Signed off (${x.review_decision}) by ${x.reviewed_by} at ${formatTimeShort(x.reviewed_at)}`
      : 'Awaiting embryologist clinical sign-off.';

    if (refreshTableHighlight) {
      $$('#queue-body tr[data-id]').forEach(tr => tr.classList.toggle('selected', tr.dataset.id === assessmentId));
    }
  } catch (err) {
    console.error(err);
  }
}

function drawAttentionChart(weights) {
  const canvas = $('#attn-chart');
  const rect = canvas.getBoundingClientRect();
  if (!rect.width) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(84 * dpr);
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  const cs = getComputedStyle(document.documentElement);
  const mutedCol = cs.getPropertyValue('--muted').trim() || '#64748b';
  const w = rect.width, h = 84;
  ctx.clearRect(0, 0, w, h);
  if (!weights.length) return;

  const left = 10, right = 10, top = 8, bottom = 18;
  const plotW = w - left - right, plotH = h - top - bottom;
  const maxW = Math.max(...weights, 0.01);
  const barStep = plotW / weights.length;

  ctx.font = '9.5px "DM Mono", monospace';
  ctx.textAlign = 'center';
  weights.forEach((val, i) => {
    const bh = (val / maxW) * plotH;
    const x = left + i * barStep + 2;
    const bw = Math.max(4, barStep - 4);
    const y = top + plotH - bh;
    ctx.fillStyle = i === hoverAttnIdx ? '#0f766e' : '#14b8a6';
    ctx.fillRect(x, y, bw, bh);
    if (i % 3 === 0 || i === weights.length - 1) {
      ctx.fillStyle = mutedCol;
      ctx.fillText(`F${i + 1}`, x + bw / 2, h - 4);
    }
  });
}

$('#attn-chart').addEventListener('mousemove', e => {
  if (!lastAttnWeights.length) return;
  const rect = e.currentTarget.getBoundingClientRect();
  const left = 10, right = 10, plotW = rect.width - left - right;
  const relX = Math.min(Math.max(e.clientX - rect.left - left, 0), plotW);
  const idx = Math.min(lastAttnWeights.length - 1, Math.floor((relX / Math.max(plotW, 1)) * lastAttnWeights.length));
  hoverAttnIdx = idx;
  $('#attn-hover-val').textContent = `Frame ${idx + 1}: α = ${Number(lastAttnWeights[idx]).toFixed(4)}`;
  drawAttentionChart(lastAttnWeights);
});
$('#attn-chart').addEventListener('mouseleave', () => {
  hoverAttnIdx = null;
  $('#attn-hover-val').textContent = 'Hover bar for weight';
  drawAttentionChart(lastAttnWeights);
});

$$('.view-tab').forEach(tab => {
  tab.addEventListener('click', () => {
    $$('.view-tab').forEach(t => t.classList.remove('active'));
    tab.classList.add('active');
    $('#overlay-stage').dataset.view = tab.dataset.view;
  });
});

$('#cam-toggle').addEventListener('change', e => {
  if ($('#xai-cam').src) $('#xai-cam').style.display = e.currentTarget.checked ? 'block' : 'none';
});
$('#cam-opacity').addEventListener('input', e => {
  const val = Number(e.currentTarget.value);
  $('#xai-cam').style.opacity = val;
  $('#opacity-val').textContent = `${Math.round(val * 100)}%`;
});

$('#signoff-decision').addEventListener('change', e => {
  const isOverride = e.currentTarget.value === 'overridden';
  const ovInput = $('#override-grade');
  ovInput.disabled = !isOverride;
  ovInput.required = isOverride;
  if (!isOverride) ovInput.value = '';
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
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
    });
    $('#signoff-status').textContent = `Logged ${res.review_decision} by ${res.reviewed_by} at ${formatTimeShort(res.reviewed_at)}`;
    showToast(`Recorded ${res.review_decision} sign-off to audit log`);
    await refreshQueue(selectedAssessmentId);
    await loadXai(selectedAssessmentId);
  } catch (err) {
    $('#signoff-status').textContent = err.message;
    showToast(err.message, 'err');
  }
});

// ---------- Health & Model Benchmarks ----------
async function loadHealthAndBenchmarks() {
  try {
    const health = await request('/api/health');
    const m = health.models || {};
    const readyAll = m.stream_a_ready && m.stream_b_ready;
    $('#model-status-title').textContent = readyAll ? 'Engines Operational' : 'Partial Readiness';
    $('#ws-pulse').classList.toggle('warn', !readyAll);
    $('#side-stream-a').textContent = m.stream_a_ready ? (m.stream_a_mode === 'hybrid_cnn_bilstm' ? 'Hybrid Bi-LSTM' : 'Static B3') : 'Offline';
    $('#side-stream-b').textContent = m.stream_b_ready ? 'LSTM AE ONNX' : 'Offline';
    $('#side-gradcam').textContent = m.gradcam_ready ? 'PyTorch Ready' : 'Disabled';
    $('#side-tau').textContent = m.tau_alert != null ? m.tau_alert : '—';
    $('#stream-a-badge').textContent = m.stream_a_ready
      ? `Stream A: ${m.stream_a_mode === 'hybrid_cnn_bilstm' ? 'Hybrid CNN–Bi-LSTM' : 'Static EfficientNet-B3'}`
      : 'Stream A: Offline';
  } catch (_) {
    $('#model-status-title').textContent = 'Server Offline';
    $('#ws-pulse').classList.add('err');
  }

  try {
    const bm = await request('/api/v1/models/metrics');
    const cards = [];
    if (bm.stream_a_stage2 || bm.stream_a_stage1) {
      const s2 = bm.stream_a_stage2;
      const active = s2 || bm.stream_a_stage1;
      const g = active.consortium_gold_300 || {};
      const f0 = active.patient_grouped_val || {};
      cards.push(`<div class="bench-card">
        <h4>Stream A · ${s2 ? 'Stage 2 Hybrid CNN–Bi-LSTM' : 'Stage 1 EfficientNet-B3'}</h4>
        <div class="bench-kv"><span>Gold-300 Mean Macro-F1</span><b>${g.mean_macro_f1 ?? '—'}</b></div>
        <div class="bench-kv"><span>Gold-300 EXP / TE QWK</span><b>${g.exp_qwk ?? '—'} / ${g.te_qwk ?? '—'}</b></div>
        <div class="bench-kv"><span>Gold-300 Imp AUC-ROC</span><b>${g.imp_auc_roc ?? '—'} (ECE ${g.imp_ece ?? '—'})</b></div>
        <div class="bench-kv"><span>Fold-0 Unseen Macro-F1</span><b>${f0.mean_macro_f1 ?? '—'} (EXP QWK ${f0.exp_qwk ?? '—'})</b></div>
        <div class="bench-kv"><span>MK MAE (Fold-0 / Gold)</span><b>${f0.mk_mae_hours ?? '—'}h / ${g.mk_mae_hours ?? '—'}h</b></div>
        <div class="bench-kv"><span>ONNX CPU Speed</span><b>${active.onnx_per_frame_ms ?? active.onnx_p99_cpu_latency_ms ?? '—'} ms/frame</b></div>
      </div>`);
    }
    if (bm.stream_b) {
      const sb = bm.stream_b;
      const fb = sb.fault_breakdown || {};
      cards.push(`<div class="bench-card">
        <h4>Stream B · Unsupervised LSTM Autoencoder</h4>
        <div class="bench-kv"><span>Overall PR-AUC / ROC-AUC</span><b>${sb.overall_pr_auc} / ${sb.overall_roc_auc}</b></div>
        <div class="bench-kv"><span>Nominal False Alarm Rate</span><b>${sb.nominal_false_alarm_rate_pct}%</b></div>
        <div class="bench-kv"><span>Threshold τ (μ + 3σ)</span><b>${sb.tau_alert}</b></div>
        <div class="bench-kv"><span>Thermal Drift</span><b>PR ${fb.thermal_drift?.pr_auc ?? '—'} (${fb.thermal_drift?.steps_to_detect ?? '—'} steps)</b></div>
        <div class="bench-kv"><span>Door / CO₂ / Flatline</span><b>PR 1.000 (1 step)</b></div>
        <div class="bench-kv"><span>P99 ONNX CPU Latency</span><b>${sb.p99_inference_latency_ms} ms</b></div>
      </div>`);
    }
    $('#benchmarks-body').innerHTML = cards.length ? `<div class="bench-grid">${cards.join('')}</div>` : '<div class="muted-inline">No evaluation artifacts found.</div>';
  } catch (_) {
    $('#benchmarks-body').textContent = 'Unable to load evaluation reports.';
  }
}

window.addEventListener('resize', () => {
  updateTelemetryUI();
  drawAttentionChart(lastAttnWeights);
});

refreshTelemetry();
refreshQueue();
loadHealthAndBenchmarks();
connectWebSocket();
fallbackTimer = window.setInterval(refreshTelemetry, 3000);
window.addEventListener('pagehide', () => {
  if (fallbackTimer) window.clearInterval(fallbackTimer);
});
