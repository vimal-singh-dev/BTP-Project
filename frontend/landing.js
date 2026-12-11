const $ = s => document.querySelector(s);
const $$ = s => Array.from(document.querySelectorAll(s));

// ---------- 1. Three.js Interactive 3D Blastocyst + Fresnel Shader + Particles + Explode ----------
const GRADE_PROFILES = {
  '4AA': { exp: 4, teCount: 100, icmCount: 40, icmSpread: 0.42, radius: 1.55, desc: 'Gardner 4AA · Expanded blastocoel, cohesive TE & compact ICM' },
  '5AA': { exp: 5, teCount: 118, icmCount: 44, icmSpread: 0.40, radius: 1.72, desc: 'Gardner 5AA · Hatching blastocyst herniating through Zona Pellucida' },
  '3AB': { exp: 3, teCount: 74, icmCount: 34, icmSpread: 0.46, radius: 1.38, desc: 'Gardner 3AB · Full cavity with dense ICM and moderate TE cohesion' },
  '2BC': { exp: 2, teCount: 44, icmCount: 18, icmSpread: 0.58, radius: 1.18, desc: 'Gardner 2BC · Early blastocoel cavity with sparse outer TE cells' },
};

let targetGrade = GRADE_PROFILES['4AA'];
let exploded3D = false;
let pulseWave = 0;

function initThreeScene() {
  const canvas = $('#three-canvas');
  const wrap = $('#hero-canvas-wrap');
  if (!canvas || !window.THREE) {
    $('#webgl-fallback').style.display = 'grid';
    return;
  }

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: 'high-performance' });
  } catch (_) {
    $('#webgl-fallback').style.display = 'grid';
    return;
  }

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(42, wrap.clientWidth / Math.max(wrap.clientHeight, 1), 0.1, 100);
  camera.position.set(0, 0.35, 6.4);

  const setSize = () => {
    const w = wrap.clientWidth || 520;
    const h = wrap.clientHeight || 470;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  };
  setSize();
  window.addEventListener('resize', setSize);

  // Studio 3-point lighting
  scene.add(new THREE.AmbientLight(0xc2ece9, 0.65));
  const keyLight = new THREE.DirectionalLight(0x5eead4, 1.45);
  keyLight.position.set(4, 5, 5);
  scene.add(keyLight);
  const rimLight = new THREE.PointLight(0xf59e0b, 1.4, 18);
  rimLight.position.set(-3.8, -2.2, 2.8);
  scene.add(rimLight);
  const backLight = new THREE.PointLight(0x3b82f6, 1.1, 18);
  backLight.position.set(3.2, -3.0, -4.0);
  scene.add(backLight);

  const rootGroup = new THREE.Group();
  scene.add(rootGroup);

  // Custom GLSL Fresnel Rim Shader for translucent Zona Pellucida membrane
  const fresnelMat = new THREE.ShaderMaterial({
    uniforms: {
      uColor: { value: new THREE.Color(0x2dd4bf) },
      uTime: { value: 0 },
      uPulse: { value: 0 },
    },
    vertexShader: `
      varying vec3 vNormal;
      varying vec3 vViewPos;
      void main() {
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        vNormal = normalize(normalMatrix * normal);
        vViewPos = -mvPos.xyz;
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: `
      uniform vec3 uColor;
      uniform float uTime;
      uniform float uPulse;
      varying vec3 vNormal;
      varying vec3 vViewPos;
      void main() {
        vec3 n = normalize(vNormal);
        vec3 v = normalize(vViewPos);
        float fresnel = pow(1.0 - abs(dot(n, v)), 2.4);
        float shimmer = 0.85 + 0.15 * sin(uTime * 2.0 + vNormal.y * 4.0);
        float alpha = clamp(fresnel * 0.72 * shimmer + uPulse * 0.25, 0.04, 0.85);
        gl_FragColor = vec4(uColor + vec3(uPulse * 0.35), alpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });

  const zonaGroup = new THREE.Group();
  rootGroup.add(zonaGroup);
  const zonaMesh = new THREE.Mesh(new THREE.SphereGeometry(1.0, 48, 48), fresnelMat);
  zonaGroup.add(zonaMesh);

  const wireMat = new THREE.MeshBasicMaterial({
    color: 0x5eead4,
    wireframe: true,
    transparent: true,
    opacity: 0.12,
  });
  const zonaWire = new THREE.Mesh(new THREE.IcosahedronGeometry(1.018, 2), wireMat);
  zonaGroup.add(zonaWire);

  // Blastocoel soft inner core glow
  const cavMesh = new THREE.Mesh(
    new THREE.SphereGeometry(0.72, 28, 28),
    new THREE.MeshBasicMaterial({ color: 0x0d9488, transparent: true, opacity: 0.14 })
  );
  rootGroup.add(cavMesh);

  // Shockwave morph pulse ring
  const shockMat = new THREE.MeshBasicMaterial({ color: 0x5eead4, transparent: true, opacity: 0.0, side: THREE.DoubleSide });
  const shockRing = new THREE.Mesh(new THREE.RingGeometry(0.95, 1.04, 48), shockMat);
  rootGroup.add(shockRing);

  // Trophectoderm (TE) outer cellular ring
  const teGroup = new THREE.Group();
  rootGroup.add(teGroup);
  const cellGeo = new THREE.SphereGeometry(0.068, 14, 14);
  const teMat = new THREE.MeshStandardMaterial({ color: 0x2dd4bf, roughness: 0.22, metalness: 0.12 });
  const teCells = [];
  const goldenAngle = Math.PI * (3 - Math.sqrt(5));
  const maxTe = 118;
  for (let i = 0; i < maxTe; i++) {
    const y = 1 - (i / (maxTe - 1)) * 2;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const th = goldenAngle * i;
    const mesh = new THREE.Mesh(cellGeo, teMat);
    mesh.userData.dir = new THREE.Vector3(Math.cos(th) * r, y, Math.sin(th) * r);
    teGroup.add(mesh);
    teCells.push(mesh);
  }

  // Inner Cell Mass (ICM) polar cluster + connecting cytoskeletal lines
  const icmGroup = new THREE.Group();
  rootGroup.add(icmGroup);
  const icmMat = new THREE.MeshStandardMaterial({
    color: 0xf59e0b,
    emissive: 0x92400e,
    emissiveIntensity: 0.45,
    roughness: 0.18,
  });
  const icmCells = [];
  const maxIcm = 44;
  for (let i = 0; i < maxIcm; i++) {
    const y = 1 - (i / (maxIcm - 1)) * 2;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const th = goldenAngle * (i + 7.3);
    const mesh = new THREE.Mesh(new THREE.SphereGeometry(0.078, 14, 14), icmMat);
    mesh.userData.offset = new THREE.Vector3(Math.cos(th) * r, y, Math.sin(th) * r);
    icmGroup.add(mesh);
    icmCells.push(mesh);
  }

  // 3 Orbital PID Telemetry Rings (Temp, CO2, O2)
  const ringGroup = new THREE.Group();
  scene.add(ringGroup);
  const ringConfigs = [
    { r: 2.38, color: 0x2dd4bf, tiltX: 1.15, tiltZ: 0.35, speed: 0.55 },
    { r: 2.68, color: 0xf59e0b, tiltX: -0.95, tiltZ: 0.65, speed: -0.42 },
    { r: 2.96, color: 0x3b82f6, tiltX: 0.55, tiltZ: -1.05, speed: 0.32 },
  ];
  const orbitals = ringConfigs.map(cfg => {
    const sub = new THREE.Group();
    sub.rotation.set(cfg.tiltX, 0, cfg.tiltZ);
    const torus = new THREE.Mesh(
      new THREE.TorusGeometry(cfg.r, 0.01, 10, 96),
      new THREE.MeshBasicMaterial({ color: cfg.color, transparent: true, opacity: 0.36 })
    );
    const node = new THREE.Mesh(
      new THREE.SphereGeometry(0.056, 12, 12),
      new THREE.MeshBasicMaterial({ color: cfg.color })
    );
    sub.add(torus);
    sub.add(node);
    ringGroup.add(sub);
    return { sub, node, r: cfg.r, speed: cfg.speed, angle: Math.random() * Math.PI * 2 };
  });

  // Floating microscopic 3D depth particles
  const pCount = 260;
  const pPos = new Float32Array(pCount * 3);
  for (let i = 0; i < pCount; i++) {
    pPos[i * 3] = (Math.random() - 0.5) * 11;
    pPos[i * 3 + 1] = (Math.random() - 0.5) * 8;
    pPos[i * 3 + 2] = (Math.random() - 0.5) * 8 - 1.5;
  }
  const pGeo = new THREE.BufferGeometry();
  pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
  const particles = new THREE.Points(
    pGeo,
    new THREE.PointsMaterial({ color: 0x5eead4, size: 0.032, transparent: true, opacity: 0.48 })
  );
  scene.add(particles);

  // Interactive Camera Orbit, Scroll Zoom, Parallax & Explode Controls
  let dragging = false, lx = 0, ly = 0;
  let rotY = 0.42, rotX = 0.16;
  let hoverX = 0, hoverY = 0;
  let targetCamZ = 6.4;
  let curRadius = targetGrade.radius;
  let explodeAmount = 0;

  canvas.addEventListener('pointerdown', e => { dragging = true; lx = e.clientX; ly = e.clientY; });
  window.addEventListener('pointerup', () => { dragging = false; });
  window.addEventListener('pointermove', e => {
    const nx = (e.clientX / Math.max(window.innerWidth, 1) - 0.5) * 2;
    const ny = (e.clientY / Math.max(window.innerHeight, 1) - 0.5) * 2;
    hoverX = nx * 0.18;
    hoverY = -ny * 0.12;
    if (dragging) {
      rotY += (e.clientX - lx) * 0.0085;
      rotX = Math.max(-0.95, Math.min(0.95, rotX + (e.clientY - ly) * 0.0085));
      lx = e.clientX; ly = e.clientY;
    }
  });

  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    targetCamZ = Math.max(4.2, Math.min(9.2, targetCamZ + e.deltaY * 0.003));
  }, { passive: false });

  $('#btn-explode-3d')?.addEventListener('click', e => {
    exploded3D = !exploded3D;
    e.currentTarget.setAttribute('aria-pressed', String(exploded3D));
    e.currentTarget.textContent = exploded3D ? 'Collapse Layers' : 'Explode Layers';
    pulseWave = 1.0;
  });

  $('#btn-reset-3d')?.addEventListener('click', () => {
    rotY = 0.42;
    rotX = 0.16;
    targetCamZ = 6.4;
    exploded3D = false;
    const exBtn = $('#btn-explode-3d');
    if (exBtn) {
      exBtn.setAttribute('aria-pressed', 'false');
      exBtn.textContent = 'Explode Layers';
    }
  });

  const clock = new THREE.Clock();
  function animate() {
    const dt = Math.min(clock.getDelta(), 0.05);
    const elapsed = clock.elapsedTime;

    fresnelMat.uniforms.uTime.value = elapsed;
    pulseWave = Math.max(0, pulseWave - dt * 1.4);
    fresnelMat.uniforms.uPulse.value = pulseWave;

    if (pulseWave > 0.01) {
      shockRing.scale.setScalar(1.0 + (1.0 - pulseWave) * 1.8);
      shockMat.opacity = pulseWave * 0.45;
    } else {
      shockMat.opacity = 0;
    }

    if (!dragging) rotY += dt * 0.24;
    rootGroup.rotation.y += (rotY + hoverX - rootGroup.rotation.y) * 0.08;
    rootGroup.rotation.x += (rotX + hoverY - rootGroup.rotation.x) * 0.08;
    ringGroup.rotation.y = rootGroup.rotation.y * 0.45;
    ringGroup.rotation.x = rootGroup.rotation.x * 0.35;
    particles.rotation.y = elapsed * 0.03;

    camera.position.z += (targetCamZ - camera.position.z) * 0.08;

    explodeAmount += ((exploded3D ? 1.0 : 0.0) - explodeAmount) * 0.09;
    zonaGroup.position.x = explodeAmount * 1.35;
    icmGroup.position.x = -explodeAmount * 1.15;
    cavMesh.position.y = -explodeAmount * 0.45;

    curRadius += (targetGrade.radius - curRadius) * 0.08;
    zonaMesh.scale.setScalar(curRadius);
    zonaWire.scale.setScalar(curRadius * 1.018);
    cavMesh.scale.setScalar(curRadius * 0.9);

    teCells.forEach((cell, i) => {
      cell.visible = i < targetGrade.teCount;
      if (cell.visible) {
        const pulse = 1.0 + Math.sin(elapsed * 1.9 + i * 0.4) * 0.028;
        cell.position.copy(cell.userData.dir).multiplyScalar(curRadius * 0.88 * pulse);
      }
    });

    const icmAnchor = new THREE.Vector3(-curRadius * 0.32, curRadius * 0.22, curRadius * 0.25);
    icmCells.forEach((cell, i) => {
      cell.visible = i < targetGrade.icmCount;
      if (cell.visible) {
        cell.position.copy(icmAnchor).addScaledVector(cell.userData.offset, targetGrade.icmSpread * (curRadius / 1.55));
      }
    });

    orbitals.forEach(orb => {
      orb.angle += dt * orb.speed;
      orb.node.position.set(Math.cos(orb.angle) * orb.r, Math.sin(orb.angle) * orb.r, 0);
    });

    renderer.render(scene, camera);
    requestAnimationFrame(animate);
  }
  requestAnimationFrame(animate);
}

// ---------- 2. GSAP 3D Tilt Cards, Specular Sheen & Scroll Choreography ----------
function init3DTiltCards() {
  if (!window.gsap) return;
  const targets = $$('.arch-card, .bench-stat, .doc-card');
  targets.forEach(card => {
    const rx = gsap.quickTo(card, 'rotationX', { duration: 0.35, ease: 'power2.out' });
    const ry = gsap.quickTo(card, 'rotationY', { duration: 0.35, ease: 'power2.out' });
    const ty = gsap.quickTo(card, 'y', { duration: 0.35, ease: 'power2.out' });

    card.addEventListener('pointermove', e => {
      const rect = card.getBoundingClientRect();
      const px = (e.clientX - rect.left) / Math.max(rect.width, 1);
      const py = (e.clientY - rect.top) / Math.max(rect.height, 1);
      card.style.setProperty('--mx', `${(px * 100).toFixed(1)}%`);
      card.style.setProperty('--my', `${(py * 100).toFixed(1)}%`);
      rx((0.5 - py) * 10);
      ry((px - 0.5) * 12);
      ty(-4);
    });
    card.addEventListener('pointerleave', () => {
      rx(0);
      ry(0);
      ty(0);
    });
  });
}

function initGSAP() {
  if (!window.gsap) return;
  if (window.ScrollTrigger) gsap.registerPlugin(ScrollTrigger);

  gsap.from('.hero-stagger', {
    y: 24,
    opacity: 0,
    duration: 0.72,
    stagger: 0.09,
    ease: 'power3.out',
    clearProps: 'transform,opacity',
  });

  gsap.from('.stage-frame', {
    scale: 0.94,
    rotationY: -8,
    opacity: 0,
    duration: 0.9,
    delay: 0.12,
    ease: 'power2.out',
    clearProps: 'transform,opacity',
  });

  if (window.ScrollTrigger) {
    gsap.from('.gsap-card', {
      y: 28, rotationX: 8, opacity: 0, duration: 0.7, stagger: 0.14, ease: 'power2.out', clearProps: 'transform,opacity',
      scrollTrigger: { trigger: '#architecture', start: 'top 82%', once: true },
    });
    gsap.from('.gsap-stat', {
      y: 22, rotationX: 10, opacity: 0, duration: 0.6, stagger: 0.08, ease: 'power2.out', clearProps: 'transform,opacity',
      scrollTrigger: { trigger: '#benchmarks', start: 'top 84%', once: true },
    });
    gsap.from('.gsap-doc', {
      y: 22, rotationX: 8, opacity: 0, duration: 0.55, stagger: 0.07, ease: 'power2.out', clearProps: 'transform,opacity',
      scrollTrigger: { trigger: '#resources', start: 'top 84%', once: true },
    });
  }

  init3DTiltCards();
}

// ---------- 3. Interactive Grade Buttons & Research Chart Tabs ----------
$$('.morph-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    $$('.morph-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const grade = btn.dataset.grade;
    targetGrade = GRADE_PROFILES[grade] || GRADE_PROFILES['4AA'];
    pulseWave = 1.0;
    $('#morph-caption').textContent = targetGrade.desc;
    $('#hud-grade').textContent = grade;
  });
});

$$('.fig-tab').forEach(tab => {
  tab.addEventListener('click', () => {
    $$('.fig-tab').forEach(t => t.classList.remove('active'));
    tab.classList.add('active');
    $('#active-chart-img').src = `/api/v1/charts/${encodeURIComponent(tab.dataset.chart)}`;
    $('#active-chart-caption').textContent = tab.dataset.caption;
  });
});

// ---------- 4. Live Backend Hydration (/api/health, /api/telemetry, /models/metrics, WS) ----------
function applyTelemetrySnapshot(latest, tau) {
  if (!latest) return;
  const tempTxt = `${Number(latest.temperature_c).toFixed(2)} °C`;
  const co2Txt = `${Number(latest.co2_percent).toFixed(2)} %`;
  const o2Txt = `${Number(latest.o2_percent).toFixed(2)} %`;
  const ekTxt = Number(latest.anomaly_score || 0).toFixed(4);

  $('#hud-temp').textContent = tempTxt;
  $('#hud-co2').textContent = co2Txt;
  $('#hud-ek').textContent = Number(latest.anomaly_score || 0).toFixed(2);
  $('#pulse-temp').textContent = tempTxt;
  $('#pulse-gas').textContent = `${co2Txt} / ${o2Txt}`;
  $('#pulse-ek').textContent = tau != null ? `${ekTxt} / ${Number(tau).toFixed(4)}` : ekTxt;
}

async function hydratePlatform() {
  try {
    const h = await fetch('/api/health').then(r => r.json());
    const m = h.models || {};
    const ready = m.stream_a_ready && m.stream_b_ready;
    $('#nav-health-dot').classList.toggle('err', !ready);
    $('#nav-health-text').textContent = ready ? `Online · τ=${m.tau_alert}` : 'Partial';
    $('#pulse-sa').textContent = m.stream_a_ready ? (m.stream_a_mode === 'hybrid_cnn_bilstm' ? 'Hybrid CNN–Bi-LSTM' : 'EfficientNet-B3') : 'Offline';
    $('#pulse-sb').textContent = m.stream_b_ready ? 'LSTM AE ONNX' : 'Offline';
  } catch (_) {
    $('#nav-health-dot').classList.add('err');
    $('#nav-health-text').textContent = 'Offline';
  }

  try {
    const tel = await fetch('/api/telemetry').then(r => r.json());
    applyTelemetrySnapshot((tel.items || []).at(-1), tel.tau_alert);
  } catch (_) {}

  try {
    const bm = await fetch('/api/v1/models/metrics').then(r => r.json());
    const s2 = bm.stream_a_stage2;
    const sb = bm.stream_b;
    if (s2?.consortium_gold_300) {
      const g = s2.consortium_gold_300;
      $('#bm-macro-f1').textContent = g.mean_macro_f1;
      $('#bm-imp-auc').textContent = g.imp_auc_roc;
      $('#bm-qwk').textContent = `${g.exp_qwk} / ${g.te_qwk}`;
    }
    if (s2?.patient_grouped_val) {
      $('#bm-f0-auc').textContent = s2.patient_grouped_val.imp_auc_roc;
    }
    if (sb) {
      $('#bm-sb-auc').textContent = `${sb.overall_pr_auc} / ${sb.overall_roc_auc}`;
      $('#bm-sb-lat').textContent = `${sb.p99_inference_latency_ms} ms`;
    }
  } catch (_) {}
}

function connectLiveWS() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${proto}//${location.host}/ws/v1/incubators/alerts`);
  ws.onmessage = ev => {
    try {
      const msg = JSON.parse(ev.data);
      if (msg.type === 'telemetry' && msg.latest) {
        applyTelemetrySnapshot(msg.latest, msg.latest.tau_alert);
      }
    } catch (_) {}
  };
  ws.onclose = () => window.setTimeout(connectLiveWS, 4000);
}

window.addEventListener('DOMContentLoaded', () => {
  initThreeScene();
  initGSAP();
  hydratePlatform();
  connectLiveWS();
});
