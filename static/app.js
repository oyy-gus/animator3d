import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";


const dropzone = document.getElementById("dropzone");
const videoInput = document.getElementById("videoInput");
const dropPrompt = document.getElementById("dropPrompt");
const videoPreviewWrap = document.getElementById("videoPreviewWrap");
const videoPreview = document.getElementById("videoPreview");
const fileNameLabel = document.getElementById("fileNameLabel");
const changeVideoBtn = document.getElementById("changeVideoBtn");

const animNameInput = document.getElementById("animName");
const rigToggle = document.getElementById("rigToggle");
const startTimeInput = document.getElementById("startTime");
const endTimeInput = document.getElementById("endTime");
const fpsSelect = document.getElementById("fpsSelect");
const smoothRange = document.getElementById("smoothRange");
const smoothVal = document.getElementById("smoothVal");
const centerSpotCheck = document.getElementById("centerSpot");
const upperBodyOnlyCheck = document.getElementById("upperBodyOnly");
const loopAnimCheck = document.getElementById("loopAnim");
const makeBtn = document.getElementById("makeBtn");

const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
const viewModeToggle = document.getElementById("viewModeToggle");
const progressCard = document.getElementById("progressCard");
const progressBar = document.getElementById("progressBar");
const progressMsg = document.getElementById("progressMsg");

const viewport3d = document.getElementById("viewport3d");
const playbackBar = document.getElementById("playbackBar");
const playPauseBtn = document.getElementById("playPauseBtn");
const timelineScrubber = document.getElementById("timelineScrubber");
const speedSelect = document.getElementById("speedSelect");
const resetCamBtn = document.getElementById("resetCamBtn");
const timeLabel = document.getElementById("timeLabel");
const exportBar = document.getElementById("exportBar");
const downloadRbxmxBtn = document.getElementById("downloadRbxmxBtn");
const downloadJsonBtn = document.getElementById("downloadJsonBtn");


let selectedFile = null;
let rigType = "R15";
let viewMode = "rig";
let currentJobId = null;
let animData = null;
let isPlaying = true;
let playbackTime = 0;
let lastTick = performance.now();


function handleFile(file) {
  if (!file || !file.type.startsWith("video/")) return;
  selectedFile = file;
  fileNameLabel.textContent = `${file.name} (${(file.size / 1024 / 1024).toFixed(2)} MB)`;
  videoPreview.src = URL.createObjectURL(file);
  dropPrompt.classList.add("hidden");
  videoPreviewWrap.classList.remove("hidden");
  makeBtn.disabled = false;

  const baseName = file.name.replace(/\.[^/.]+$/, "").replace(/[^a-zA-Z0-9_-]/g, "");
  if (baseName) animNameInput.value = baseName;
}

dropzone.addEventListener("click", (e) => {
  if (e.target === changeVideoBtn) return;
  if (!selectedFile) videoInput.click();
});
changeVideoBtn.addEventListener("click", () => videoInput.click());
videoInput.addEventListener("change", (e) => handleFile(e.target.files[0]));

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  handleFile(e.dataTransfer.files[0]);
});

rigToggle.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-rig]");
  if (!btn) return;
  rigType = btn.dataset.rig;
  rigToggle.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === btn));
});

viewModeToggle.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-view]");
  if (!btn) return;
  viewMode = btn.dataset.view;
  viewModeToggle.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === btn));
  updateViewVisibility();
});

smoothRange.addEventListener("input", () => {
  smoothVal.textContent = `${smoothRange.value}%`;
});


const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, viewport3d.clientWidth / viewport3d.clientHeight, 0.1, 100);
camera.position.set(0, 3.2, -7.5);

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setSize(viewport3d.clientWidth, viewport3d.clientHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
viewport3d.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 2.5, 0);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.update();

scene.add(new THREE.HemisphereLight(0xdbeafe, 0x1e1b4b, 0.7));
const dirLight = new THREE.DirectionalLight(0xffffff, 1.25);
dirLight.position.set(4, 9, -6);
dirLight.castShadow = true;
dirLight.shadow.mapSize.set(1024, 1024);
dirLight.shadow.camera.near = 1;
dirLight.shadow.camera.far = 25;
dirLight.shadow.camera.left = -5;
dirLight.shadow.camera.right = 5;
dirLight.shadow.camera.top = 7;
dirLight.shadow.camera.bottom = -2;
scene.add(dirLight);

const rimLight = new THREE.DirectionalLight(0x7c5cff, 0.55);
rimLight.position.set(-5, 5, 6);
scene.add(rimLight);

const floorPlane = new THREE.Mesh(
  new THREE.PlaneGeometry(16, 16),
  new THREE.ShadowMaterial({ opacity: 0.35 })
);
floorPlane.rotation.x = -Math.PI / 2;
floorPlane.receiveShadow = true;
scene.add(floorPlane);

const grid = new THREE.GridHelper(16, 16, 0x4c3f7a, 0x241e3a);
scene.add(grid);


const dummyMat = new THREE.MeshStandardMaterial({ color: 0xcbd5e1, roughness: 0.45, metalness: 0.08 });
const torsoMat = new THREE.MeshStandardMaterial({ color: 0x94a3b8, roughness: 0.45, metalness: 0.08 });

function makeBox(w, h, d, offsetY, mat = dummyMat) {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat);
  mesh.position.y = offsetY;
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

const r15Joints = {};
const r15Root = new THREE.Group();
r15Root.position.set(0, 2.75, 0);
scene.add(r15Root);

function buildR15Dummy() {
  const lowerTorso = new THREE.Group();
  lowerTorso.add(makeBox(1.9, 0.65, 1.0, 0.1, torsoMat));
  r15Root.add(lowerTorso);
  r15Joints["LowerTorso"] = lowerTorso;

  const upperTorso = new THREE.Group();
  upperTorso.position.set(0, 0.45, 0);
  upperTorso.add(makeBox(2.0, 1.3, 1.05, 0.65, torsoMat));
  lowerTorso.add(upperTorso);
  r15Joints["UpperTorso"] = upperTorso;

  const head = new THREE.Group();
  head.position.set(0, 1.35, 0);
  const headMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.58, 0.58, 1.1, 16), dummyMat);
  headMesh.position.y = 0.58;
  head.add(headMesh);
  upperTorso.add(head);
  r15Joints["Head"] = head;


  function addArm(sideSign, prefix) {
    const uArm = new THREE.Group();
    uArm.position.set(sideSign * 1.5, 1.2, 0);
    uArm.add(makeBox(0.88, 0.9, 0.88, -0.45));
    upperTorso.add(uArm);
    r15Joints[`${prefix}UpperArm`] = uArm;

    const lArm = new THREE.Group();
    lArm.position.set(0, -0.9, 0);
    lArm.add(makeBox(0.84, 0.8, 0.84, -0.4));
    uArm.add(lArm);
    r15Joints[`${prefix}LowerArm`] = lArm;

    const hand = new THREE.Group();
    hand.position.set(0, -0.8, 0);
    hand.add(makeBox(0.8, 0.35, 0.8, -0.175));
    lArm.add(hand);
    r15Joints[`${prefix}Hand`] = hand;
  }
  addArm(-1, "Left");
  addArm(1, "Right");


  function addLeg(sideSign, prefix) {
    const uLeg = new THREE.Group();
    uLeg.position.set(sideSign * 0.52, -0.25, 0);
    uLeg.add(makeBox(0.92, 0.95, 0.92, -0.475));
    lowerTorso.add(uLeg);
    r15Joints[`${prefix}UpperLeg`] = uLeg;

    const lLeg = new THREE.Group();
    lLeg.position.set(0, -0.95, 0);
    lLeg.add(makeBox(0.88, 0.85, 0.88, -0.425));
    uLeg.add(lLeg);
    r15Joints[`${prefix}LowerLeg`] = lLeg;

    const foot = new THREE.Group();
    foot.position.set(0, -0.85, 0);
    foot.add(makeBox(0.9, 0.35, 0.95, -0.175));
    lLeg.add(foot);
    r15Joints[`${prefix}Foot`] = foot;
  }
  addLeg(-1, "Left");
  addLeg(1, "Right");
}
buildR15Dummy();

const r6Joints = {};
const r6Root = new THREE.Group();
r6Root.position.set(0, 3.0, 0);
r6Root.visible = false;
scene.add(r6Root);

function buildR6Dummy() {
  const torso = new THREE.Group();
  torso.add(makeBox(2.0, 2.0, 1.0, 0.0, torsoMat));
  r6Root.add(torso);
  r6Joints["Torso"] = torso;

  const head = new THREE.Group();
  head.position.set(0, 1.05, 0);
  const headMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.58, 0.58, 1.1, 16), dummyMat);
  headMesh.position.y = 0.55;
  head.add(headMesh);
  torso.add(head);
  r6Joints["Head"] = head;

  const lArm = new THREE.Group();
  lArm.position.set(-1.5, 0.95, 0);
  lArm.add(makeBox(0.95, 2.0, 0.95, -0.95));
  torso.add(lArm);
  r6Joints["Left Arm"] = lArm;

  const rArm = new THREE.Group();
  rArm.position.set(1.5, 0.95, 0);
  rArm.add(makeBox(0.95, 2.0, 0.95, -0.95));
  torso.add(rArm);
  r6Joints["Right Arm"] = rArm;

  const lLeg = new THREE.Group();
  lLeg.position.set(-0.5, -1.0, 0);
  lLeg.add(makeBox(0.95, 2.0, 0.95, -1.0));
  torso.add(lLeg);
  r6Joints["Left Leg"] = lLeg;

  const rLeg = new THREE.Group();
  rLeg.position.set(0.5, -1.0, 0);
  rLeg.add(makeBox(0.95, 2.0, 0.95, -1.0));
  torso.add(rLeg);
  r6Joints["Right Leg"] = rLeg;
}
buildR6Dummy();


const skeletonGroup = new THREE.Group();
skeletonGroup.visible = false;
scene.add(skeletonGroup);
const skelPoints = [];
const skelLines = [];

function updateViewVisibility() {
  if (viewMode === "skeleton") {
    r15Root.visible = false;
    r6Root.visible = false;
    skeletonGroup.visible = true;
  } else {
    skeletonGroup.visible = false;
    const isR6 = animData?.rig_type === "R6";
    r15Root.visible = !isR6;
    r6Root.visible = isR6;
  }
}

function initSkeletonMeshes(edges) {
  skeletonGroup.clear();
  skelPoints.length = 0;
  skelLines.length = 0;

  const sphereGeo = new THREE.SphereGeometry(0.06, 10, 10);
  const sphereMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
  for (let i = 0; i < 33; i++) {
    const m = new THREE.Mesh(sphereGeo, sphereMat);
    skeletonGroup.add(m);
    skelPoints.push(m);
  }

  const lineMat = new THREE.LineBasicMaterial({ color: 0x38bdf8 });
  for (const [a, b] of edges) {
    const geo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(),
      new THREE.Vector3(),
    ]);
    const line = new THREE.Line(geo, lineMat);
    skeletonGroup.add(line);
    skelLines.push({ line, a, b });
  }
}

const _qA = new THREE.Quaternion();
const _qB = new THREE.Quaternion();

function applyInterpolatedTime(tSec) {
  if (!animData || !animData.frames.length) return;
  const frames = animData.frames;
  const n = frames.length;

  let i0 = 0;
  let i1 = 0;
  let alpha = 0;

  if (n > 1) {

    for (let i = 0; i < n - 1; i++) {
      if (tSec >= frames[i].time && tSec <= frames[i + 1].time) {
        i0 = i;
        i1 = i + 1;
        const span = frames[i1].time - frames[i0].time;
        alpha = span > 1e-5 ? (tSec - frames[i0].time) / span : 0;
        break;
      }
    }
    if (tSec >= frames[n - 1].time) {
      i0 = n - 1;
      i1 = n - 1;
      alpha = 0;
    }
  }

  const f0 = frames[i0];
  const f1 = frames[i1];
  const isR6 = animData.rig_type === "R6";
  const joints = isR6 ? r6Joints : r15Joints;
  const rootGroup = isR6 ? r6Root : r15Root;
  const baseHeight = isR6 ? 3.0 : 2.75;

  for (const [name, p0] of Object.entries(f0.poses)) {
    const grp = joints[name];
    if (!grp) continue;
    const p1 = f1.poses[name] || p0;
    _qA.set(p0.quat[0], p0.quat[1], p0.quat[2], p0.quat[3]);
    _qB.set(p1.quat[0], p1.quat[1], p1.quat[2], p1.quat[3]);
    grp.quaternion.slerpQuaternions(_qA, _qB, alpha);

    if (name === "LowerTorso" || name === "Torso") {
      const px = p0.pos[0] + (p1.pos[0] - p0.pos[0]) * alpha;
      const py = p0.pos[1] + (p1.pos[1] - p0.pos[1]) * alpha;
      const pz = p0.pos[2] + (p1.pos[2] - p0.pos[2]) * alpha;
      rootGroup.position.set(px, baseHeight + py, pz);
    }
  }

  if (animData.skeleton_frames && animData.skeleton_frames[i0]) {
    const pts0 = animData.skeleton_frames[i0];
    const pts1 = animData.skeleton_frames[i1] || pts0;
    const scale = 3.2;
    for (let i = 0; i < pts0.length && i < skelPoints.length; i++) {
      const x = (pts0[i][0] + (pts1[i][0] - pts0[i][0]) * alpha) * scale;
      const y = (pts0[i][1] + (pts1[i][1] - pts0[i][1]) * alpha) * scale;
      const z = (pts0[i][2] + (pts1[i][2] - pts0[i][2]) * alpha) * scale;
      skelPoints[i].position.set(x, y, z);
    }
    for (const item of skelLines) {
      const pA = skelPoints[item.a].position;
      const pB = skelPoints[item.b].position;
      const posAttr = item.line.geometry.attributes.position;
      posAttr.setXYZ(0, pA.x, pA.y, pA.z);
      posAttr.setXYZ(1, pB.x, pB.y, pB.z);
      posAttr.needsUpdate = true;
    }
  }
}

function animateLoop(now) {
  requestAnimationFrame(animateLoop);
  const dt = Math.min(0.1, (now - lastTick) / 1000);
  lastTick = now;

  if (animData && animData.frames.length > 0) {
    const dur = animData.duration || animData.frames.length / animData.fps;
    if (isPlaying) {
      playbackTime += dt * Number(speedSelect.value || 1);
      if (playbackTime > dur) {
        playbackTime = loopAnimCheck.checked ? playbackTime % Math.max(0.01, dur) : dur;
      }
    }
    applyInterpolatedTime(playbackTime);
    timelineScrubber.value = Math.round((playbackTime / Math.max(0.01, dur)) * 100);
    timeLabel.textContent = `${playbackTime.toFixed(2)}s / ${(dur || 0).toFixed(2)}s`;
  }

  controls.update();
  renderer.render(scene, camera);
}
requestAnimationFrame(animateLoop);

window.addEventListener("resize", () => {
  const w = viewport3d.clientWidth;
  const h = viewport3d.clientHeight;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
});


playPauseBtn.addEventListener("click", () => {
  isPlaying = !isPlaying;
  playPauseBtn.textContent = isPlaying ? "Pause" : "Play";
});

timelineScrubber.addEventListener("input", () => {
  if (!animData) return;
  const dur = animData.duration || 1;
  playbackTime = (Number(timelineScrubber.value) / 100) * dur;
});

resetCamBtn.addEventListener("click", () => {
  camera.position.set(0, 3.2, -7.5);
  controls.target.set(0, 2.5, 0);
  controls.update();
});


function setStatus(state, text) {
  statusDot.className = `dot ${state}`;
  statusText.textContent = text;
}

function updateStepHighlight(stage) {
  const order = ["reading", "tracking", "cleaning", "retargeting"];
  const curIdx = order.indexOf(stage);
  progressCard.querySelectorAll("[data-step]").forEach((el) => {
    const idx = order.indexOf(el.dataset.step);
    el.classList.remove("active", "done");
    if (stage === "ready" || idx < curIdx) el.classList.add("done");
    else if (idx === curIdx) el.classList.add("active");
  });
}

makeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;

  makeBtn.disabled = true;
  progressCard.classList.remove("hidden");
  playbackBar.classList.add("hidden");
  exportBar.classList.add("hidden");
  setStatus("running", "PROCESSING...");

  const form = new FormData();
  form.append("file", selectedFile);
  form.append("rig_type", rigType);
  form.append("start_time", startTimeInput.value || "0");
  if (Number(endTimeInput.value) > 0) form.append("end_time", endTimeInput.value);
  form.append("fps", fpsSelect.value);
  form.append("smoothness", (Number(smoothRange.value) / 100).toString());
  form.append("center_spot", centerSpotCheck.checked ? "true" : "false");
  form.append("upper_body_only", upperBodyOnlyCheck.checked ? "true" : "false");
  form.append("name", animNameInput.value || "GeneratedAnimation");
  form.append("loop", loopAnimCheck.checked ? "true" : "false");

  try {
    const res = await fetch("/api/jobs", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");

    currentJobId = data.job_id;
    pollJob(currentJobId);
  } catch (err) {
    setStatus("error", `ERROR: ${err.message}`);
    makeBtn.disabled = false;
  }
});

async function pollJob(jobId) {
  try {
    const res = await fetch(`/api/jobs/${jobId}`);
    const job = await res.json();

    progressBar.style.width = `${job.progress || 0}%`;
    progressMsg.textContent = job.message || "";
    updateStepHighlight(job.stage);

    if (job.status === "done") {
      animData = job.result;
      playbackTime = 0;
      isPlaying = true;
      playPauseBtn.textContent = "Pause";
      initSkeletonMeshes(animData.skeleton_edges || []);
      updateViewVisibility();

      setStatus("done", `READY — ${animData.frame_count} frames (${animData.rig_type})`);
      playbackBar.classList.remove("hidden");
      exportBar.classList.remove("hidden");
      makeBtn.disabled = false;
      return;
    }

    if (job.status === "error") {
      setStatus("error", `ERROR: ${job.error}`);
      makeBtn.disabled = false;
      return;
    }

    setTimeout(() => pollJob(jobId), 400);
  } catch (err) {
    setStatus("error", `Connection error: ${err.message}`);
    makeBtn.disabled = false;
  }
}

downloadRbxmxBtn.addEventListener("click", () => {
  if (!currentJobId) return;
  window.location.href = `/api/jobs/${currentJobId}/download.rbxmx`;
});

downloadJsonBtn.addEventListener("click", () => {
  if (!currentJobId) return;
  window.location.href = `/api/jobs/${currentJobId}/download.json`;
});
