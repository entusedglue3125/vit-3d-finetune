import * as THREE from "./vendor/three.module.min.js";
import { OrbitControls } from "./vendor/OrbitControls.js";

const el = (id) => document.getElementById(id);

const linkPill = el("linkPill");
const linkLabel = el("linkLabel");
const sourceInput = el("sourceInput");
const rotateSelect = el("rotateSelect");
const savedMapsSelect = el("savedMapsSelect");
const btnScan = el("btnScan");
const btnConnect = el("btnConnect");
const btnWebcam = el("btnWebcam");
const btnMapToggle = el("btnMapToggle");
const mapToggleLabel = el("mapToggleLabel");
const btnReset = el("btnReset");
const btnSave = el("btnSave");
const alertBanner = el("alertBanner");
const alertText = el("alertText");
const btnCloseAlert = el("btnCloseAlert");

const canvas2d = el("canvas2d");
const ctx2d = canvas2d.getContext("2d");
const map2dEmpty = el("map2dEmpty");
const map2dScale = el("map2dScale");
const btnFit2d = el("btnFit2d");

const imgRgb = el("imgRgb");
const imgDepth = el("imgDepth");
const rgbPlaceholder = el("rgbPlaceholder");
const depthPlaceholder = el("depthPlaceholder");
const depthRangeLabel = el("depthRangeLabel");
const btnImuToggle = el("btnImuToggle");
const imuDeck = el("imuDeck");
const vioModeBadge = el("vioModeBadge");
const horizonReticle = el("horizonReticle");
const valRpy = el("valRpy");
const valGyro = el("valGyro");
const valImuHz = el("valImuHz");
const valAccel = el("valAccel");

const viewport3d = el("viewport3d");
const empty3dOverlay = el("empty3dOverlay");
const slamStatusTag = el("slamStatusTag");
const btnViewPersp = el("btnViewPersp");
const btnViewTop = el("btnViewTop");
const btnViewFollow = el("btnViewFollow");
const ptSizeSlider = el("ptSizeSlider");

const statPoints = el("statPoints");
const statKfs = el("statKfs");
const statLoops = el("statLoops");
const statFps = el("statFps");
const statModel = el("statModel");
const statOutput = el("statOutput");

let appState = {
  mapping_active: false,
  use_imu_fusion: true,
  source_connected: false,
  model_ready: false,
};
let latestTraj = [];
let latestPose = null;
let latestCloudXyz = new Float32Array(0);
let latestCloudRgb = new Uint8Array(0);
let viewMode = "persp"; // "persp" | "top" | "follow"
let autoFit2d = true;
let ws = null;

function showNotice(msg, isError = false) {
  if (!msg) return;
  alertText.textContent = msg;
  alertBanner.classList.toggle("is-error", isError);
  alertBanner.classList.remove("hidden");
}

btnCloseAlert.addEventListener("click", () => alertBanner.classList.add("hidden"));

async function apiPost(path, body = null) {
  const opts = {
    method: "POST",
    headers: { "Content-Type": "application/json" },
  };
  if (body !== null) opts.body = JSON.stringify(body);
  const res = await fetch(path, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

// --- Three.js 3D Interactive Scene ---
const scene = new THREE.Scene();
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
viewport3d.appendChild(renderer.domElement);

const camera = new THREE.PerspectiveCamera(55, 16 / 9, 0.05, 120);
camera.position.set(1.4, 1.6, 2.2);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.target.set(0, 0, -1.2);
controls.update();

const grid = new THREE.GridHelper(16, 32, 0x2a3647, 0x1b232e);
grid.position.y = -1.2;
scene.add(grid);

const axes = new THREE.AxesHelper(0.35);
scene.add(axes);

function createSplatTexture() {
  const c = document.createElement("canvas");
  c.width = 64;
  c.height = 64;
  const g = c.getContext("2d");
  g.clearRect(0, 0, 64, 64);
  g.fillStyle = "#ffffff";
  g.beginPath();
  g.arc(32, 32, 29, 0, Math.PI * 2);
  g.fill();
  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

// Map SLAM camera-0 world (+X right, +Y down, +Z forward) into WebGL (+X right, +Y up, -Z forward)
const pcdGeo = new THREE.BufferGeometry();
const pcdMat = new THREE.PointsMaterial({
  size: parseFloat(ptSizeSlider.value) * 0.015,
  map: createSplatTexture(),
  alphaTest: 0.35,
  vertexColors: true,
  sizeAttenuation: true,
});
const pcdPoints = new THREE.Points(pcdGeo, pcdMat);
scene.add(pcdPoints);

const trajGeo = new THREE.BufferGeometry();
const trajMat = new THREE.LineBasicMaterial({ color: 0x2dd4bf });
const trajLine = new THREE.Line(trajGeo, trajMat);
scene.add(trajLine);

function buildFrustumMesh() {
  const w = 0.14;
  const h = 0.105;
  const z = -0.24; // camera looks along -Z in WebGL after coordinate flip
  const verts = new Float32Array([
    0, 0, 0, -w, -h, z,
    0, 0, 0, w, -h, z,
    0, 0, 0, w, h, z,
    0, 0, 0, -w, h, z,
    -w, -h, z, w, -h, z,
    w, -h, z, w, h, z,
    w, h, z, -w, h, z,
    -w, h, z, -w, -h, z,
  ]);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(verts, 3));
  const mat = new THREE.LineBasicMaterial({ color: 0x34d399 });
  return new THREE.LineSegments(geo, mat);
}

const frustumGroup = buildFrustumMesh();
frustumGroup.visible = false;
scene.add(frustumGroup);

function resize3d() {
  const rect = viewport3d.getBoundingClientRect();
  const w = Math.max(100, Math.floor(rect.width));
  const h = Math.max(100, Math.floor(rect.height));
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h, false);
}
window.addEventListener("resize", resize3d);
const ro = new ResizeObserver(resize3d);
ro.observe(viewport3d);
resize3d();

function updatePointCloudGeometry(xyzF32, rgbU8) {
  const n = xyzF32.length / 3;
  latestCloudXyz = xyzF32;
  latestCloudRgb = rgbU8;

  if (n === 0) {
    pcdGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(0), 3));
    pcdGeo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(0), 3));
    empty3dOverlay.classList.remove("hidden");
    return;
  }

  // Transform SLAM (+X, +Y_down, +Z_fwd) -> WebGL (+X, -Y_down, -Z_fwd)
  const glPos = new Float32Array(n * 3);
  const glCol = new Float32Array(n * 3);
  let minY = Infinity;
  let cx = 0;
  let cy = 0;
  let cz = 0;
  for (let i = 0; i < n; i++) {
    const j = i * 3;
    const x = xyzF32[j];
    const y = -xyzF32[j + 1];
    const z = -xyzF32[j + 2];
    glPos[j] = x;
    glPos[j + 1] = y;
    glPos[j + 2] = z;
    glCol[j] = rgbU8[j] / 255.0;
    glCol[j + 1] = rgbU8[j + 1] / 255.0;
    glCol[j + 2] = rgbU8[j + 2] / 255.0;
    if (y < minY) minY = y;
    cx += x;
    cy += y;
    cz += z;
  }

  pcdGeo.setAttribute("position", new THREE.BufferAttribute(glPos, 3));
  pcdGeo.setAttribute("color", new THREE.BufferAttribute(glCol, 3));
  pcdGeo.computeBoundingSphere();

  if (Number.isFinite(minY)) {
    grid.position.y = Math.max(-5.0, Math.min(2.0, minY - 0.02));
  }
  empty3dOverlay.classList.add("hidden");

  // Auto-center target cleanly when loading a saved scan or first keyframes
  if (appState.tracking_mode === "SAVED_PLY" || latestTraj.length <= 2) {
    controls.target.set(cx / n, cy / n, cz / n);
    controls.update();
  }
}

function updateTrajectory3d(traj) {
  if (!traj || traj.length === 0) {
    trajGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(0), 3));
    return;
  }
  const pos = new Float32Array(traj.length * 3);
  for (let i = 0; i < traj.length; i++) {
    const j = i * 3;
    pos[j] = traj[i][0];
    pos[j + 1] = -traj[i][1];
    pos[j + 2] = -traj[i][2];
  }
  trajGeo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
}

function updateFrustum3d(pose16) {
  if (!pose16 || pose16.length !== 16) {
    frustumGroup.visible = false;
    return;
  }
  frustumGroup.visible = true;
  // Convert SLAM c2w matrix M to WebGL frame via conjugation S * M * S, S = diag(1, -1, -1, 1)
  const m = pose16;
  const mat4 = new THREE.Matrix4().set(
    m[0], -m[1], -m[2], m[3],
    -m[4], m[5], m[6], -m[7],
    -m[8], m[9], m[10], -m[11],
    0, 0, 0, 1
  );
  frustumGroup.matrixAutoUpdate = false;
  frustumGroup.matrix.copy(mat4);

  if (viewMode === "follow") {
    const camPos = new THREE.Vector3(m[3], -m[7], -m[11]);
    const forward = new THREE.Vector3(-m[2], m[6], m[10]).normalize();
    const backEye = camPos.clone().addScaledVector(forward, -1.6).add(new THREE.Vector3(0, 0.75, 0));
    camera.position.lerp(backEye, 0.14);
    controls.target.lerp(camPos.clone().addScaledVector(forward, 1.2), 0.16);
  }
}

function setViewPreset(mode) {
  viewMode = mode;
  btnViewPersp.classList.toggle("active", mode === "persp");
  btnViewTop.classList.toggle("active", mode === "top");
  btnViewFollow.classList.toggle("active", mode === "follow");

  const center = controls.target.clone();
  if (mode === "top") {
    camera.position.set(center.x, center.y + 6.5, center.z + 0.01);
    camera.lookAt(center);
    controls.update();
  } else if (mode === "persp") {
    camera.position.set(center.x + 2.2, center.y + 2.0, center.z + 2.6);
    camera.lookAt(center);
    controls.update();
  }
}

btnViewPersp.addEventListener("click", () => setViewPreset("persp"));
btnViewTop.addEventListener("click", () => setViewPreset("top"));
btnViewFollow.addEventListener("click", () => setViewPreset("follow"));

ptSizeSlider.addEventListener("input", () => {
  pcdMat.size = parseFloat(ptSizeSlider.value) * 0.015;
});

function animate3d() {
  requestAnimationFrame(animate3d);
  controls.update();
  renderer.render(scene, camera);
}
animate3d();

// --- 2D Top-Down Floor Projection Canvas ---
function draw2dMap() {
  const w = canvas2d.width;
  const h = canvas2d.height;
  ctx2d.fillStyle = "#0a0e14";
  ctx2d.fillRect(0, 0, w, h);

  const hasPts = latestCloudXyz.length >= 3;
  const hasTraj = latestTraj.length > 0;
  map2dEmpty.classList.toggle("hidden", hasPts || hasTraj);

  let minX = -2.0;
  let maxX = 2.0;
  let minZ = -1.0;
  let maxZ = 3.0;
  if (autoFit2d && (hasPts || hasTraj)) {
    minX = Infinity;
    maxX = -Infinity;
    minZ = Infinity;
    maxZ = -Infinity;
    const step = Math.max(1, Math.floor((latestCloudXyz.length / 3) / 14000));
    for (let i = 0; i < latestCloudXyz.length / 3; i += step) {
      const x = latestCloudXyz[i * 3];
      const z = latestCloudXyz[i * 3 + 2];
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    }
    for (const p of latestTraj) {
      if (p[0] < minX) minX = p[0];
      if (p[0] > maxX) maxX = p[0];
      if (p[2] < minZ) minZ = p[2];
      if (p[2] > maxZ) maxZ = p[2];
    }
  }

  const cx = (minX + maxX) * 0.5;
  const cz = (minZ + maxZ) * 0.5;
  const span = Math.max(3.0, Math.max(maxX - minX, maxZ - minZ) * 1.22);
  map2dScale.textContent = `${span.toFixed(1)} m span`;

  const pad = 20;
  const drawSize = Math.min(w, h) - pad * 2;
  const ox = (w - drawSize) * 0.5;
  const oy = (h - drawSize) * 0.5;
  const toPx = (wx, wz) => [
    ox + ((wx - cx) / span + 0.5) * drawSize,
    oy + (0.5 - (wz - cz) / span) * drawSize,
  ];

  // Metric 1m background grid
  ctx2d.strokeStyle = "#16202c";
  ctx2d.lineWidth = 1;
  const startGridX = Math.floor(cx - span * 0.5);
  const endGridX = Math.ceil(cx + span * 0.5);
  const startGridZ = Math.floor(cz - span * 0.5);
  const endGridZ = Math.ceil(cz + span * 0.5);
  for (let gx = startGridX; gx <= endGridX; gx++) {
    const [px] = toPx(gx, cz);
    ctx2d.beginPath();
    ctx2d.moveTo(px, oy);
    ctx2d.lineTo(px, oy + drawSize);
    ctx2d.stroke();
  }
  for (let gz = startGridZ; gz <= endGridZ; gz++) {
    const [, py] = toPx(cx, gz);
    ctx2d.beginPath();
    ctx2d.moveTo(ox, py);
    ctx2d.lineTo(ox + drawSize, py);
    ctx2d.stroke();
  }

  // Projected 2D point cloud slice (filtering extreme high ceiling points)
  if (hasPts) {
    const nPts = latestCloudXyz.length / 3;
    const step = Math.max(1, Math.floor(nPts / 50000));
    const stamp = Math.max(3, Math.min(5, Math.round(drawSize / 100)));
    const halfStamp = stamp * 0.5;
    for (let i = 0; i < nPts; i += step) {
      const j = i * 3;
      const ySlam = latestCloudXyz[j + 1];
      if (-ySlam > 1.15) continue; // keep walls/floor clear under ceiling
      const [px, py] = toPx(latestCloudXyz[j], latestCloudXyz[j + 2]);
      ctx2d.fillStyle = `rgb(${latestCloudRgb[j]},${latestCloudRgb[j + 1]},${latestCloudRgb[j + 2]})`;
      ctx2d.fillRect(px - halfStamp, py - halfStamp, stamp, stamp);
    }
  }

  // Trajectory ribbon
  if (hasTraj) {
    ctx2d.strokeStyle = "#2dd4bf";
    ctx2d.lineWidth = 2;
    ctx2d.beginPath();
    latestTraj.forEach((p, idx) => {
      const [px, py] = toPx(p[0], p[2]);
      if (idx === 0) ctx2d.moveTo(px, py);
      else ctx2d.lineTo(px, py);
    });
    ctx2d.stroke();

    const [sx, sy] = toPx(latestTraj[0][0], latestTraj[0][2]);
    ctx2d.fillStyle = "#34d399";
    ctx2d.beginPath();
    ctx2d.arc(sx, sy, 4, 0, Math.PI * 2);
    ctx2d.fill();
  }

  // Live camera FOV heading cone
  if (latestPose && latestPose.length === 16) {
    const px = latestPose[3];
    const pz = latestPose[11];
    const fx = latestPose[2];
    const fz = latestPose[10];
    const [cx2, cy2] = toPx(px, pz);
    const angle = Math.atan2(-fz, fx); // canvas y inverted vs Z
    ctx2d.fillStyle = "rgba(245, 158, 11, 0.25)";
    ctx2d.beginPath();
    ctx2d.moveTo(cx2, cy2);
    ctx2d.arc(cx2, cy2, 22, angle - 0.45, angle + 0.45);
    ctx2d.closePath();
    ctx2d.fill();

    ctx2d.fillStyle = "#f59e0b";
    ctx2d.beginPath();
    ctx2d.arc(cx2, cy2, 4.5, 0, Math.PI * 2);
    ctx2d.fill();
  }
}

btnFit2d.addEventListener("click", () => {
  autoFit2d = true;
  draw2dMap();
});

function updateImuToggleUi(enabled) {
  const on = Boolean(enabled);
  btnImuToggle.classList.toggle("active", on);
  btnImuToggle.textContent = on ? "IMU: ON" : "IMU: OFF";
  imuDeck.classList.toggle("imu-disabled", !on);
}

// --- UI State Synchronization ---
function applyState(st) {
  appState = { ...appState, ...st };

  const active = Boolean(st.mapping_active);
  btnMapToggle.classList.toggle("is-mapping", active);
  mapToggleLabel.textContent = active ? "Stop Mapping" : "Start Mapping";
  if (typeof st.use_imu_fusion === "boolean") {
    updateImuToggleUi(st.use_imu_fusion);
  }

  const phone = st.linked_phone;
  linkPill.classList.remove("status-linked", "status-mapping", "status-searching");
  if (active) {
    linkPill.classList.add("status-mapping");
    linkLabel.textContent = phone
      ? `Mapping via ${phone.transport.toUpperCase()} (${phone.ip})`
      : `Mapping active (${st.source || "stream"})`;
  } else if (st.source_connected && phone) {
    linkPill.classList.add("status-linked");
    linkLabel.textContent = `Linked ${phone.transport.toUpperCase()} ${phone.ip}:${phone.port}`;
  } else if (st.source_connected) {
    linkPill.classList.add("status-linked");
    linkLabel.textContent = `Connected: ${st.source}`;
  } else if (phone) {
    linkPill.classList.add("status-linked");
    linkLabel.textContent = `Phone detected (${phone.ip})`;
  } else {
    linkPill.classList.add("status-searching");
    linkLabel.textContent = "Searching for phone APK";
  }

  if (phone && !sourceInput.matches(":focus") && !sourceInput.value) {
    sourceInput.value = phone.video_url;
  }

  statModel.textContent = st.model_ready ? "ViT Iter8 Ready" : st.model_error ? "Load Error" : "Loading...";
  if (st.last_saved_dir) statOutput.textContent = st.last_saved_dir;
  if (st.last_error) showNotice(st.last_error, true);

  if (Array.isArray(st.saved_maps)) {
    const prevVal = savedMapsSelect.value;
    savedMapsSelect.innerHTML = '<option value="">Load saved map...</option>';
    for (const m of st.saved_maps) {
      const opt = document.createElement("option");
      opt.value = m.folder;
      opt.textContent = `${m.name} (${m.size_mb} MB)`;
      savedMapsSelect.appendChild(opt);
    }
    if (prevVal) savedMapsSelect.value = prevVal;
  }
}

function applyTelemetry(t) {
  if (typeof t.mapping_active === "boolean") {
    const active = t.mapping_active;
    btnMapToggle.classList.toggle("is-mapping", active);
    mapToggleLabel.textContent = active ? "Stop Mapping" : "Start Mapping";
  }
  if (typeof t.use_imu_fusion === "boolean") {
    appState.use_imu_fusion = t.use_imu_fusion;
    updateImuToggleUi(t.use_imu_fusion);
  }

  if (t.rgb_b64) {
    imgRgb.src = `data:image/jpeg;base64,${t.rgb_b64}`;
    imgRgb.classList.add("visible");
    rgbPlaceholder.classList.add("hidden");
  }
  if (t.depth_b64) {
    imgDepth.src = `data:image/jpeg;base64,${t.depth_b64}`;
    imgDepth.classList.add("visible");
    depthPlaceholder.classList.add("hidden");
  }
  if (t.depth_vmax) {
    depthRangeLabel.textContent = `Depth 0.0-${t.depth_vmax.toFixed(1)} m`;
  }

  statPoints.textContent = (t.num_points ?? 0).toLocaleString();
  statKfs.textContent = String(t.keyframes ?? 0);
  statLoops.textContent = String(t.loops ?? 0);
  statFps.textContent = `${(t.fps ?? 0).toFixed(1)} FPS`;
  slamStatusTag.textContent = t.status || "IDLE";
  slamStatusTag.className = "mode-tag";
  if (String(t.status).includes("TRACKING")) slamStatusTag.classList.add("active");
  else if (String(t.status).includes("HOLD") || String(t.status).includes("LOST")) slamStatusTag.classList.add("hold");

  if (t.tracking_mode) {
    appState.tracking_mode = t.tracking_mode;
    vioModeBadge.textContent = t.tracking_mode;
    vioModeBadge.className = "mode-tag";
    if (t.tracking_mode === "VIO_IMU") vioModeBadge.classList.add("active");
    else if (t.tracking_mode === "IMU_HOLD") vioModeBadge.classList.add("hold");
  }

  if (t.imu) {
    if (t.imu.enabled === false) {
      valRpy.textContent = "Bypassed";
      valGyro.textContent = "Bypassed";
      valImuHz.textContent = "Disabled (Visual Only)";
      valAccel.textContent = "Bypassed";
      horizonReticle.setAttribute("transform", "translate(0, 0) rotate(0, 40, 40)");
    } else {
      const [r, p, y] = t.imu.rpy_deg || [0, 0, 0];
      valRpy.textContent = `${r.toFixed(1)} / ${p.toFixed(1)} / ${y.toFixed(1)}`;
      valGyro.textContent = `${(t.imu.ang_deg_s ?? 0).toFixed(1)} deg/s`;
      valImuHz.textContent = t.imu.valid ? `${(t.imu.hz ?? 0).toFixed(0)} Hz (${t.imu.source})` : "Unavailable";
      const [ax, ay, az] = t.imu.lin_acc || [0, 0, 0];
      valAccel.textContent = `${ax.toFixed(2)}, ${ay.toFixed(2)}, ${az.toFixed(2)}`;
      const pitchShift = Math.max(-18, Math.min(18, p * 0.4));
      horizonReticle.setAttribute("transform", `translate(0, ${pitchShift.toFixed(1)}) rotate(${r.toFixed(1)}, 40, 40)`);
    }
  }

  if (Array.isArray(t.traj_xyz)) {
    latestTraj = t.traj_xyz;
    updateTrajectory3d(latestTraj);
  }
  if (Array.isArray(t.pose)) {
    latestPose = t.pose;
    updateFrustum3d(latestPose);
  }
  draw2dMap();
}

// --- WebSocket Connection ---
function connectWs() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${proto}//${location.host}/ws/stream`);
  ws.binaryType = "arraybuffer";

  ws.onmessage = (ev) => {
    if (typeof ev.data === "string") {
      const msg = JSON.parse(ev.data);
      if (msg.type === "state") applyState(msg);
      else if (msg.type === "telemetry") applyTelemetry(msg);
      return;
    }

    const buf = ev.data;
    if (buf.byteLength < 8) return;
    const view = new DataView(buf);
    const magic = view.getUint8(0);
    const kind = view.getUint8(1);
    const count = view.getUint32(4, true);
    if (magic === 0x56 && kind === 0x01) {
      const xyzBytes = count * 3 * 4;
      const xyz = new Float32Array(buf, 8, count * 3);
      const rgb = new Uint8Array(buf, 8 + xyzBytes, count * 3);
      updatePointCloudGeometry(xyz, rgb);
      draw2dMap();
    }
  };

  ws.onclose = () => {
    setTimeout(connectWs, 1200);
  };
}

// --- Button Handlers ---
btnScan.addEventListener("click", async () => {
  btnScan.disabled = true;
  try {
    const res = await apiPost("/api/discover");
    if (res.state) applyState(res.state);
    if (!res.phones || res.phones.length === 0) {
      showNotice("No ViT SLAM Cam phone found yet. Make sure phone and PC share Wi-Fi or USB ADB is enabled.");
    } else {
      alertBanner.classList.add("hidden");
    }
  } catch (e) {
    showNotice(e.message, true);
  } finally {
    btnScan.disabled = false;
  }
});

btnConnect.addEventListener("click", async () => {
  btnConnect.disabled = true;
  try {
    const src = sourceInput.value.trim() || "auto";
    const rot = parseInt(rotateSelect.value, 10) || 0;
    const st = await apiPost("/api/connect", { source: src, preset: "mobile", rotate: rot });
    applyState(st);
    alertBanner.classList.add("hidden");
  } catch (e) {
    showNotice(e.message, true);
  } finally {
    btnConnect.disabled = false;
  }
});

btnWebcam.addEventListener("click", async () => {
  sourceInput.value = "0";
  btnWebcam.disabled = true;
  try {
    const st = await apiPost("/api/connect", { source: "0", preset: "mobile", rotate: 0 });
    applyState(st);
    alertBanner.classList.add("hidden");
  } catch (e) {
    showNotice(e.message, true);
  } finally {
    btnWebcam.disabled = false;
  }
});

btnMapToggle.addEventListener("click", async () => {
  btnMapToggle.disabled = true;
  try {
    const endpoint = appState.mapping_active ? "/api/mapping/stop" : "/api/mapping/start";
    const st = await apiPost(endpoint);
    applyState(st);
    if (st.saved && st.saved.pcd_path) {
      showNotice(`Saved map (${st.saved.num_points.toLocaleString()} pts) to ${st.saved.pcd_path}`);
    }
  } catch (e) {
    showNotice(e.message, true);
  } finally {
    btnMapToggle.disabled = false;
  }
});

btnImuToggle.addEventListener("click", async () => {
  btnImuToggle.disabled = true;
  try {
    const next = !appState.use_imu_fusion;
    const st = await apiPost("/api/imu/toggle", { enabled: next });
    applyState(st);
  } catch (e) {
    showNotice(e.message, true);
  } finally {
    btnImuToggle.disabled = false;
  }
});

btnReset.addEventListener("click", async () => {
  try {
    const st = await apiPost("/api/mapping/reset");
    latestTraj = [];
    latestPose = null;
    updateTrajectory3d([]);
    updateFrustum3d(null);
    applyState(st);
  } catch (e) {
    showNotice(e.message, true);
  }
});

btnSave.addEventListener("click", async () => {
  try {
    const saved = await apiPost("/api/mapping/save");
    statOutput.textContent = saved.pcd_path;
    showNotice(`Saved ${saved.num_points.toLocaleString()} pts to ${saved.pcd_path}`);
  } catch (e) {
    showNotice(e.message, true);
  }
});

savedMapsSelect.addEventListener("change", async () => {
  const folder = savedMapsSelect.value;
  if (!folder) return;
  try {
    const st = await apiPost("/api/maps/load", { folder });
    applyState(st);
  } catch (e) {
    showNotice(e.message, true);
  }
});

el("btnQuickWebcamMap").addEventListener("click", async () => {
  try {
    const st = await apiPost("/api/maps/load", { folder: "live_slam_outputs/webcam_test" });
    applyState(st);
  } catch (e) {
    showNotice(e.message, true);
  }
});

el("btnQuickScan").addEventListener("click", () => btnScan.click());

// Bootstrap state + WebSocket
fetch("/api/state").then((r) => r.json()).then(applyState).catch(() => {});
connectWs();
draw2dMap();
