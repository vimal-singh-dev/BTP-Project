const $ = selector => document.querySelector(selector);
const fields = [
  { key: 'temperature_c', label: 'Temperature', unit: '°C', symbol: '°C', digits: 3 },
  { key: 'co2_percent', label: 'Carbon dioxide', unit: '%', symbol: 'CO₂', digits: 3 },
  { key: 'o2_percent', label: 'Oxygen', unit: '%', symbol: 'O₂', digits: 3 },
  { key: 'humidity_percent', label: 'Humidity', unit: '%', symbol: 'RH', digits: 2 },
];
let history = [];
let activeFault = null;
let refreshTimer;

async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`);
  return data;
}

async function refresh() {
  try {
    const data = await request('/api/telemetry');
    history = data.items || [];
    activeFault = data.active_fault;
    $('#fault').value = activeFault || 'clear';
    $('#last-updated').textContent = history.length
      ? `Updated ${new Date(history.at(-1).recorded_at).toLocaleTimeString()}`
      : 'Waiting for readings';
    $('#metrics').innerHTML = fields.map(field => {
      const value = history.at(-1)?.[field.key];
      const isOut = value != null && !withinRange(field.key, value);
      const displayed = value == null ? '—' : `${Number(value).toFixed(field.digits)} <small>${field.unit}</small>`;
      return `<article class="metric-card"><div class="metric-top"><span class="metric-name">${field.label}</span><span class="metric-symbol ${symbolClass(field.key)}">${field.symbol}</span></div><strong class="metric-value ${isOut ? 'out-of-range' : ''}">${displayed}</strong><div class="metric-foot"><span>${isOut ? 'Outside demo range' : 'Target range'}</span><span>${rangeLabel(field.key)}</span></div></article>`;
    }).join('');
    renderAlerts(data.alerts || []);
    $('#reading-count').textContent = history.length;
    draw();
  } catch (error) {
    $('#last-updated').textContent = 'API unavailable';
    $('.live-dot').style.background = '#dc805e';
    $('#chart-empty').textContent = 'Unable to load telemetry. Check the API connection.';
    $('#chart-empty').style.display = 'grid';
  }
}

function symbolClass(key) {
  return ({ temperature_c: 'temp-symbol', co2_percent: 'co2-symbol', o2_percent: 'o2-symbol', humidity_percent: 'hum-symbol' })[key];
}
function rangeLabel(key) {
  return ({ temperature_c: '36.9–37.1 °C', co2_percent: '5.5–6.5 %', o2_percent: '4.5–5.5 %', humidity_percent: '80–100 %' })[key];
}
function withinRange(key, value) {
  const limits = { temperature_c: [36.9, 37.1], co2_percent: [5.5, 6.5], o2_percent: [4.5, 5.5], humidity_percent: [80, 100] }[key];
  return value >= limits[0] && value <= limits[1];
}

function renderAlerts(alerts) {
  $('#alert-count').textContent = alerts.length;
  if (!alerts.length) {
    $('#alerts').innerHTML = '<div class="empty-state"><span class="empty-icon">✓</span><div><strong>All clear</strong><p>No alerts recorded yet.</p></div></div>';
    return;
  }
  $('#alerts').innerHTML = alerts.slice(0, 12).map(alert =>
    `<div class="alert-row"><span class="alert-marker"></span><div><strong>${escapeHtml(alert.alert || 'Alert')}</strong><small>Temp ${alert.temperature_c} °C · CO₂ ${alert.co2_percent} %</small></div><time>${new Date(alert.recorded_at).toLocaleTimeString()}</time></div>`
  ).join('');
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[char]);
}

function draw() {
  const canvas = $('#chart');
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * ratio);
  canvas.height = Math.round(rect.height * ratio);
  const ctx = canvas.getContext('2d');
  ctx.scale(ratio, ratio);
  const width = rect.width;
  const height = rect.height;
  const left = 32, right = 8, top = 12, bottom = 20;
  ctx.clearRect(0, 0, width, height);
  ctx.font = '10px "DM Mono", monospace';
  ctx.textAlign = 'right';
  for (let i = 0; i < 5; i++) {
    const y = top + i * (height - top - bottom) / 4;
    ctx.strokeStyle = '#edf0f0'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(width - right, y); ctx.stroke();
  }
  const empty = $('#chart-empty');
  empty.style.display = history.length ? 'none' : 'grid';
  const series = [
    { key: 'temperature_c', color: '#168b78', min: 36.5, max: 37.5 },
    { key: 'co2_percent', color: '#df914b', min: 4.5, max: 7.5 },
    { key: 'o2_percent', color: '#6685bd', min: 4, max: 6 },
  ];
  for (const line of series) {
    ctx.strokeStyle = line.color; ctx.lineWidth = 2; ctx.lineJoin = 'round'; ctx.lineCap = 'round'; ctx.beginPath();
    history.forEach((point, index) => {
      const x = left + index * (width - left - right) / Math.max(history.length - 1, 1);
      const y = top + (line.max - point[line.key]) / (line.max - line.min) * (height - top - bottom);
      if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }
}

$('#fault').addEventListener('change', async event => {
  const select = event.currentTarget;
  select.disabled = true;
  try {
    await request(`/api/fault/${encodeURIComponent(select.value)}`, { method: 'POST' });
    await refresh();
  } catch (error) {
    $('#last-updated').textContent = error.message;
    select.value = activeFault || 'clear';
  } finally { select.disabled = false; }
});

$('#image-file').addEventListener('change', event => {
  const file = event.currentTarget.files[0];
  $('#file-name').textContent = file ? file.name : 'No file selected';
  $('#result').textContent = '';
  $('#result').classList.remove('error');
});

$('#upload').addEventListener('submit', async event => {
  event.preventDefault();
  const form = event.currentTarget;
  const fileInput = $('#image-file');
  const file = fileInput.files[0];
  const result = $('#result');
  if (!file) return;
  result.classList.remove('error');
  if (file.size > 12 * 1024 * 1024) {
    result.textContent = 'This image is larger than 12 MB.';
    result.classList.add('error');
    return;
  }
  const button = $('#upload-button');
  button.disabled = true;
  button.querySelector('span').textContent = 'Validating…';
  result.textContent = 'Checking image integrity…';
  try {
    const data = await request('/api/embryos/analyze', { method: 'POST', body: new FormData(form) });
    result.textContent = `${data.filename} · ${data.width} × ${data.height}\n${data.message}`;
    form.reset();
    $('#file-name').textContent = 'No file selected';
  } catch (error) {
    result.textContent = error.message;
    result.classList.add('error');
  } finally {
    button.disabled = false;
    button.querySelector('span').textContent = 'Validate image';
  }
});

window.addEventListener('resize', draw);
refresh();
refreshTimer = window.setInterval(refresh, 2000);
window.addEventListener('pagehide', () => window.clearInterval(refreshTimer));
