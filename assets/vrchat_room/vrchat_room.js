import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Reflector } from 'three/addons/objects/Reflector.js';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';

const LAYER_DEFAULT = 0;
const LAYER_FIRST_PERSON_ONLY = 1;
const LAYER_THIRD_PERSON_ONLY = 2; // Avatar head/face/hair: hidden in 1st-person eye cam, VISIBLE in mirror!

const host = document.getElementById('canvas-host');
const badgeEl = document.getElementById('overlay-badge');
const scoreEl = document.getElementById('overlay-score');
const loadingEl = document.getElementById('loading');

// --- Renderer & Scene ---
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(host.clientWidth || 800, host.clientHeight || 600);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.92;
host.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0f172a);
scene.fog = new THREE.FogExp2(0x0f172a, 0.055);

// First-person camera (default!) & Third-person orbit camera
const fpCamera = new THREE.PerspectiveCamera(76, (host.clientWidth || 800) / (host.clientHeight || 600), 0.04, 40);
fpCamera.layers.enable(LAYER_DEFAULT);
fpCamera.layers.enable(LAYER_FIRST_PERSON_ONLY);
fpCamera.layers.disable(LAYER_THIRD_PERSON_ONLY);

const tpCamera = new THREE.PerspectiveCamera(58, (host.clientWidth || 800) / (host.clientHeight || 600), 0.05, 40);
tpCamera.position.set(1.35, 1.55, 1.75);
tpCamera.layers.enable(LAYER_DEFAULT);
tpCamera.layers.enable(LAYER_THIRD_PERSON_ONLY);

const orbitControls = new OrbitControls(tpCamera, renderer.domElement);
orbitControls.target.set(0, 1.22, -0.35);
orbitControls.enableDamping = true;
orbitControls.dampingFactor = 0.08;
orbitControls.update();

let cameraMode = 'first_person'; // Default: First Person VR!
let renderMode = 'floating_hands'; // 'floating_hands' (default, body invisible!) | 'vrm' | 'skeleton'
let mirrorQuality = 'high';
let mirrorMesh = null;
let mirrorFrameGroup = null;

// --- Balanced Studio Lighting (tuned for crisp MToon anime facial expressions in mirror) ---
const hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.72);
scene.add(hemiLight);

const keyLight = new THREE.DirectionalLight(0xfff7ed, 0.95);
keyLight.position.set(1.6, 2.8, 2.2);
scene.add(keyLight);

const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.55);
rimLight.position.set(-2.0, 2.0, -1.6);
scene.add(rimLight);

const mirrorFillLight = new THREE.PointLight(0xe0f2fe, 0.45, 5.0);
mirrorFillLight.position.set(0, 1.75, -0.75);
scene.add(mirrorFillLight);

// --- VRChat Home Room Environment ---
function buildVRChatRoom() {
  // Floor
  const floorGeo = new THREE.PlaneGeometry(14, 14);
  const floorMat = new THREE.MeshStandardMaterial({
    color: 0x162033,
    roughness: 0.55,
    metalness: 0.15,
  });
  const floor = new THREE.Mesh(floorGeo, floorMat);
  floor.rotation.x = -Math.PI / 2;
  scene.add(floor);

  const grid = new THREE.GridHelper(12, 24, 0x38bdf8, 0x1e293b);
  grid.position.y = 0.002;
  scene.add(grid);

  // Playspace circle under player
  const ringGeo = new THREE.RingGeometry(0.56, 0.60, 48);
  const ringMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, side: THREE.DoubleSide, transparent: true, opacity: 0.55 });
  const ring = new THREE.Mesh(ringGeo, ringMat);
  ring.rotation.x = -Math.PI / 2;
  ring.position.y = 0.004;
  scene.add(ring);

  // Back wall behind the mirror + cozy side walls
  const wallMat = new THREE.MeshStandardMaterial({ color: 0x141d2e, roughness: 0.82, metalness: 0.08 });
  const backWall = new THREE.Mesh(new THREE.BoxGeometry(8.0, 3.6, 0.18), wallMat);
  backWall.position.set(0, 1.8, -1.08);
  scene.add(backWall);

  const leftWall = new THREE.Mesh(new THREE.BoxGeometry(0.18, 3.6, 8.0), wallMat);
  leftWall.position.set(-3.9, 1.8, 2.8);
  scene.add(leftWall);

  const rightWall = new THREE.Mesh(new THREE.BoxGeometry(0.18, 3.6, 8.0), wallMat);
  rightWall.position.set(3.9, 1.8, 2.8);
  scene.add(rightWall);

  // Neon studio accent strips flanking the VRChat mirror
  const accentMatL = new THREE.MeshBasicMaterial({ color: 0x22d3ee });
  const accentMatR = new THREE.MeshBasicMaterial({ color: 0xf59e0b });
  const stripL = new THREE.Mesh(new THREE.BoxGeometry(0.035, 2.15, 0.035), accentMatL);
  stripL.position.set(-1.38, 1.24, -0.96);
  scene.add(stripL);
  const stripR = new THREE.Mesh(new THREE.BoxGeometry(0.035, 2.15, 0.035), accentMatR);
  stripR.position.set(1.38, 1.24, -0.96);
  scene.add(stripR);

  // Low translucent side shelf/desk keeping center mirror silhouette unobstructed
  const tableGeo = new THREE.BoxGeometry(1.05, 0.025, 0.34);
  const tableMat = new THREE.MeshStandardMaterial({
    color: 0x1e293b,
    roughness: 0.25,
    metalness: 0.35,
    transparent: true,
    opacity: 0.55,
  });
  const table = new THREE.Mesh(tableGeo, tableMat);
  table.position.set(0, 0.90, -0.52);
  scene.add(table);

  // Mirror frame closer to player (z = -0.96m) so face tracking & expressions are large and crystal-clear!
  mirrorFrameGroup = new THREE.Group();
  const frameMat = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.3, metalness: 0.6 });
  const topBar = new THREE.Mesh(new THREE.BoxGeometry(2.62, 0.06, 0.07), frameMat);
  topBar.position.set(0, 2.28, -0.95);
  const botBar = new THREE.Mesh(new THREE.BoxGeometry(2.62, 0.06, 0.07), frameMat);
  botBar.position.set(0, 0.16, -0.95);
  const lBar = new THREE.Mesh(new THREE.BoxGeometry(0.06, 2.18, 0.07), frameMat);
  lBar.position.set(-1.29, 1.22, -0.95);
  const rBar = new THREE.Mesh(new THREE.BoxGeometry(0.06, 2.18, 0.07), frameMat);
  rBar.position.set(1.29, 1.22, -0.95);
  mirrorFrameGroup.add(topBar, botBar, lBar, rBar);
  scene.add(mirrorFrameGroup);

  rebuildMirror('high');
}

function rebuildMirror(quality) {
  mirrorQuality = quality;
  if (mirrorMesh) {
    scene.remove(mirrorMesh);
    if (mirrorMesh.dispose) mirrorMesh.dispose();
    mirrorMesh = null;
  }
  if (quality === 'off') {
    updateBadge();
    return;
  }
  const res = quality === 'high' ? 1024 : 512;
  const geo = new THREE.PlaneGeometry(2.52, 2.06);
  mirrorMesh = new Reflector(geo, {
    clipBias: 0.003,
    textureWidth: res,
    textureHeight: res,
    color: 0xd8e2ec,
    multisample: quality === 'high' ? 4 : 0,
  });
  mirrorMesh.position.set(0, 1.22, -0.96);
  // CRITICAL VRChat Mirror Trick: Mirror sees Layer 0 (room + body + arms + cubes) AND Layer 2 (head/face/hair)!
  mirrorMesh.camera.layers.enable(LAYER_DEFAULT);
  mirrorMesh.camera.layers.enable(LAYER_THIRD_PERSON_ONLY);
  mirrorMesh.camera.layers.disable(LAYER_FIRST_PERSON_ONLY);
  scene.add(mirrorMesh);
  updateBadge();
}

// --- Interactive Grabbable & Shootable Cubes ---
const cubes = [];
let hitsScore = 0;
const prevTriggerClick = [false, false];

function buildInteractiveCubes() {
  // Positioned neatly on sides so the center reflection of your avatar's face/body is completely unobstructed
  const specs = [
    { pos: [-0.36, 0.96, -0.46], size: 0.075, color: 0x22d3ee },
    { pos: [0.36, 0.96, -0.46], size: 0.075, color: 0x4ade80 },
    { pos: [-0.48, 1.36, -0.68], size: 0.095, color: 0xf59e0b },
    { pos: [0.48, 1.36, -0.68], size: 0.095, color: 0xf43f5e },
  ];
  for (const s of specs) {
    const geo = new THREE.BoxGeometry(s.size, s.size, s.size);
    const mat = new THREE.MeshStandardMaterial({
      color: s.color,
      emissive: s.color,
      emissiveIntensity: 0.22,
      roughness: 0.25,
      metalness: 0.2,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(...s.pos);
    scene.add(mesh);
    cubes.push({
      mesh,
      baseColor: s.color,
      initPos: new THREE.Vector3(...s.pos),
      vel: new THREE.Vector3(),
      size: s.size,
      heldBy: -1,
      hitFlash: 0,
    });
  }
}

function resetCubes() {
  hitsScore = 0;
  scoreEl.textContent = 'Impactos: 0';
  for (const c of cubes) {
    c.mesh.position.copy(c.initPos);
    c.mesh.rotation.set(0, 0, 0);
    c.vel.set(0, 0, 0);
    c.heldBy = -1;
    c.hitFlash = 0;
    c.mesh.material.emissive.setHex(c.baseColor);
    c.mesh.material.emissiveIntensity = 0.22;
  }
}

// Laser pointers & Virtual Aerial Joystick indicators (visible in 1st-person AND mirror!)
function makeLaserLine(hexColor) {
  const geo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 0, -2.0)]);
  const mat = new THREE.LineBasicMaterial({ color: hexColor, transparent: true, opacity: 0.85 });
  const line = new THREE.Line(geo, mat);
  line.visible = false;
  scene.add(line);
  return line;
}
const laserLines = [makeLaserLine(0x22d3ee), makeLaserLine(0xf59e0b)];

const joyAnchorMesh = new THREE.Mesh(
  new THREE.SphereGeometry(0.025, 16, 16),
  new THREE.MeshBasicMaterial({ color: 0xfacc15, wireframe: true })
);
joyAnchorMesh.visible = false;
scene.add(joyAnchorMesh);

const joyTetherLine = new THREE.Line(
  new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
  new THREE.LineBasicMaterial({ color: 0xfacc15 })
);
joyTetherLine.visible = false;
scene.add(joyTetherLine);

// Lightweight WebGL technical debug hands (shown in 'skeleton' mode without Qt6 QOpenGLWidget conflict)
function makeDebugHand(hexColor) {
  const grp = new THREE.Group();
  const palm = new THREE.Mesh(
    new THREE.BoxGeometry(0.08, 0.09, 0.025),
    new THREE.MeshStandardMaterial({ color: hexColor, emissive: hexColor, emissiveIntensity: 0.35 })
  );
  grp.add(palm);
  const axes = new THREE.AxesHelper(0.09);
  grp.add(axes);
  grp.visible = false;
  scene.add(grp);
  return grp;
}
const debugHands = [makeDebugHand(0x22d3ee), makeDebugHand(0xf59e0b)];

// --- High-Precision 3D Articulated Floating VR Hands (Invisible Body Mode — Default!) ---
// Matches Free-Hands canonical local hand frame exactly:
//   Origin = Wrist (0,0,0) | +Y = Fingers | -Z = Palm | +X = Thumb->Pinky (Right) / Pinky->Thumb (Left)
function buildFloatingHand(isRight) {
  const sign = isRight ? 1.0 : -1.0;
  const accentHex = isRight ? 0xf59e0b : 0x22d3ee;

  const root = new THREE.Group();
  root.visible = renderMode === 'floating_hands';

  const bodyMat = new THREE.MeshStandardMaterial({
    color: 0x243247,
    roughness: 0.36,
    metalness: 0.28,
    transparent: true,
    opacity: 0.98,
  });
  const knuckleMat = new THREE.MeshStandardMaterial({
    color: 0x3b4d68,
    roughness: 0.32,
    metalness: 0.42,
    transparent: true,
    opacity: 0.98,
  });
  const accentMat = new THREE.MeshStandardMaterial({
    color: accentHex,
    emissive: accentHex,
    emissiveIntensity: 0.55,
    roughness: 0.22,
    metalness: 0.35,
    transparent: true,
    opacity: 0.98,
  });
  const palmCoreMat = new THREE.MeshStandardMaterial({
    color: accentHex,
    emissive: accentHex,
    emissiveIntensity: 0.45,
    roughness: 0.2,
    metalness: 0.2,
    transparent: true,
    opacity: 0.92,
  });
  const pinchTipMat = new THREE.MeshStandardMaterial({
    color: accentHex,
    emissive: accentHex,
    emissiveIntensity: 0.50,
    roughness: 0.2,
    metalness: 0.25,
    transparent: true,
    opacity: 0.98,
  });

  // Sleek floating holographic wrist cuff (marks wrist pivot cleanly with zero body/arm clutter)
  const cuffShell = new THREE.Mesh(new THREE.TorusGeometry(0.031, 0.0044, 12, 28), knuckleMat);
  cuffShell.rotation.x = Math.PI * 0.5;
  cuffShell.scale.set(1.14, 0.72, 1.0);
  cuffShell.position.set(0, -0.005, 0);
  root.add(cuffShell);

  const cuffGlow = new THREE.Mesh(new THREE.TorusGeometry(0.0325, 0.0022, 10, 28), palmCoreMat);
  cuffGlow.rotation.x = Math.PI * 0.5;
  cuffGlow.scale.set(1.14, 0.72, 1.0);
  cuffGlow.position.set(0, 0.001, 0);
  root.add(cuffGlow);

  const wristCap = new THREE.Mesh(new THREE.CylinderGeometry(0.027, 0.023, 0.016, 16), bodyMat);
  wristCap.scale.set(1.12, 1.0, 0.68);
  wristCap.position.set(0, 0.005, 0);
  root.add(wristCap);

  // Sculpted anatomical palm core + fleshy thumb base (thenar eminence)
  const palmCore = new THREE.Mesh(new THREE.SphereGeometry(0.044, 20, 14), bodyMat);
  palmCore.scale.set(0.95, 1.06, 0.30);
  palmCore.position.set(0.002 * sign, 0.048, 0.001);
  root.add(palmCore);

  const thenar = new THREE.Mesh(new THREE.SphereGeometry(0.021, 14, 12), bodyMat);
  thenar.scale.set(0.95, 1.28, 0.64);
  thenar.position.set(-0.024 * sign, 0.030, -0.007);
  root.add(thenar);

  // Palm-side (-Z) energy pad (flares bright when gripping cubes)
  const palmPad = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.016, 0.003, 18), palmCoreMat);
  palmPad.rotation.x = Math.PI * 0.5;
  palmPad.position.set(0.001 * sign, 0.048, -0.0135);
  root.add(palmPad);

  // Back-of-hand (+Z) sleek glowing chevron/bar so palm vs dorsal orientation is instant at a glance
  const dorsalBar = new THREE.Mesh(new THREE.BoxGeometry(0.046, 0.006, 0.0035), accentMat);
  dorsalBar.position.set(0.002 * sign, 0.056, 0.0145);
  root.add(dorsalBar);
  const dorsalDot = new THREE.Mesh(new THREE.SphereGeometry(0.0055, 10, 8), accentMat);
  dorsalDot.position.set(0.002 * sign, 0.038, 0.014);
  root.add(dorsalDot);

  // Metacarpal structural ridges fanning cleanly from wrist to the 4 finger knuckles
  const fingerSpecs = {
    index:  { base: [-0.032 * sign, 0.087, 0.000], lens: [0.038, 0.024, 0.019], rads: [0.0086, 0.0076, 0.0066] },
    middle: { base: [-0.008 * sign, 0.092, 0.000], lens: [0.042, 0.026, 0.020], rads: [0.0088, 0.0078, 0.0068] },
    ring:   { base: [ 0.015 * sign, 0.087, 0.003], lens: [0.039, 0.025, 0.019], rads: [0.0084, 0.0074, 0.0064] },
    pinky:  { base: [ 0.036 * sign, 0.077, 0.006], lens: [0.031, 0.020, 0.016], rads: [0.0074, 0.0065, 0.0056] },
  };

  const fingers = {};
  const _vStart = new THREE.Vector3();
  const _vEnd = new THREE.Vector3();
  const _vMid = new THREE.Vector3();
  const _vDir = new THREE.Vector3();
  const _yUp = new THREE.Vector3(0, 1, 0);

  for (const [fname, spec] of Object.entries(fingerSpecs)) {
    // Metacarpal bone connecting wrist toward knuckle
    _vStart.set(spec.base[0] * 0.42, 0.014, 0.002);
    _vEnd.set(spec.base[0], spec.base[1], spec.base[2]);
    _vMid.addVectors(_vStart, _vEnd).multiplyScalar(0.5);
    _vDir.subVectors(_vEnd, _vStart);
    const metaLen = _vDir.length();
    const metaMesh = new THREE.Mesh(
      new THREE.CapsuleGeometry(0.0078, Math.max(0.01, metaLen - 0.014), 6, 8),
      bodyMat
    );
    metaMesh.position.copy(_vMid);
    metaMesh.quaternion.setFromUnitVectors(_yUp, _vDir.normalize());
    root.add(metaMesh);

    // 3-segment articulated finger chain (MCP -> PIP -> DIP -> Tip)
    const joints = [];
    let parent = root;
    for (let j = 0; j < 3; j++) {
      const pivot = new THREE.Group();
      pivot.rotation.order = 'ZYX';
      if (j === 0) {
        pivot.position.set(spec.base[0], spec.base[1], spec.base[2]);
      } else {
        pivot.position.set(0, spec.lens[j - 1], 0);
      }
      const r = spec.rads[j];
      const segLen = spec.lens[j];

      const jointSphere = new THREE.Mesh(new THREE.SphereGeometry(r * 1.06, 10, 8), knuckleMat);
      pivot.add(jointSphere);

      const segMesh = new THREE.Mesh(
        new THREE.CapsuleGeometry(r * 0.90, Math.max(0.004, segLen - r * 1.2), 6, 10),
        bodyMat
      );
      segMesh.position.set(0, segLen * 0.5, 0);
      pivot.add(segMesh);

      if (j === 2) {
        const tipMat = fname === 'index' ? pinchTipMat : accentMat;
        const tipCap = new THREE.Mesh(new THREE.SphereGeometry(r * 0.96, 10, 8), tipMat);
        tipCap.position.set(0, segLen, 0);
        pivot.add(tipCap);
      }

      parent.add(pivot);
      joints.push(pivot);
      parent = pivot;
    }
    fingers[fname] = joints;
  }

  // Anatomically angled opposable Thumb mount (curling -X swings thumb cleanly across palm toward index tip!)
  const thumbMount = new THREE.Group();
  thumbMount.position.set(-0.032 * sign, 0.024, -0.009);
  thumbMount.rotation.order = 'ZXY';
  thumbMount.rotation.set(-0.18, -0.82 * sign, 0.52 * sign);
  root.add(thumbMount);

  const thumbLens = [0.031, 0.025, 0.021];
  const thumbRads = [0.0098, 0.0088, 0.0076];
  const thumbJoints = [];
  let tParent = thumbMount;
  for (let j = 0; j < 3; j++) {
    const pivot = new THREE.Group();
    pivot.rotation.order = 'ZYX';
    if (j > 0) pivot.position.set(0, thumbLens[j - 1], 0);
    const r = thumbRads[j];
    const segLen = thumbLens[j];

    const jointSphere = new THREE.Mesh(new THREE.SphereGeometry(r * 1.05, 10, 8), knuckleMat);
    pivot.add(jointSphere);

    const segMesh = new THREE.Mesh(
      new THREE.CapsuleGeometry(r * 0.90, Math.max(0.004, segLen - r * 1.2), 6, 10),
      bodyMat
    );
    segMesh.position.set(0, segLen * 0.5, 0);
    pivot.add(segMesh);

    if (j === 2) {
      const tipCap = new THREE.Mesh(new THREE.SphereGeometry(r * 0.98, 10, 8), pinchTipMat);
      tipCap.position.set(0, segLen, 0);
      pivot.add(tipCap);
    }

    tParent.add(pivot);
    thumbJoints.push(pivot);
    tParent = pivot;
  }
  fingers.thumb = thumbJoints;

  scene.add(root);
  return {
    root,
    fingers,
    accentHex,
    mats: { bodyMat, knuckleMat, accentMat, palmCoreMat, pinchTipMat },
  };
}

const floatingHands = [buildFloatingHand(false), buildFloatingHand(true)];

function applyFloatingHandFingers(handObj, jointsRad, splaysRad, hState) {
  if (!handObj) return;
  if (jointsRad) {
    for (const [fname, pivots] of Object.entries(handObj.fingers)) {
      const curls = jointsRad[fname] || [0, 0, 0];
      const splay = (splaysRad && splaysRad[fname]) ? splaysRad[fname] : 0;
      if (fname === 'thumb') {
        pivots[0].rotation.set(-THREE.MathUtils.clamp(curls[0] || 0, 0, 1.2) * 0.65, 0, 0);
        pivots[1].rotation.set(-THREE.MathUtils.clamp(curls[1] || 0, 0, 1.4) * 0.88, 0, 0);
        pivots[2].rotation.set(-THREE.MathUtils.clamp(curls[2] || 0, 0, 1.5) * 0.92, 0, 0);
      } else {
        pivots[0].rotation.set(
          -THREE.MathUtils.clamp(curls[0] || 0, 0, 1.55),
          0,
          -THREE.MathUtils.clamp(splay, -0.45, 0.45)
        );
        pivots[1].rotation.set(-THREE.MathUtils.clamp(curls[1] || 0, 0, 1.85), 0, 0);
        pivots[2].rotation.set(-THREE.MathUtils.clamp(curls[2] || 0, 0, 1.45), 0, 0);
      }
    }
  }
  if (hState) {
    const { bodyMat, knuckleMat, accentMat, palmCoreMat, pinchTipMat } = handObj.mats;
    const occAlpha = hState.occluded ? 0.36 : 0.98;
    bodyMat.opacity = occAlpha;
    knuckleMat.opacity = occAlpha;
    accentMat.opacity = occAlpha;
    palmCoreMat.opacity = hState.occluded ? 0.30 : 0.94;
    pinchTipMat.opacity = occAlpha;

    const gripGlow = 0.40 + (hState.grip || 0) * 1.25 + (hState.grip_engaged ? 0.35 : 0);
    palmCoreMat.emissiveIntensity = gripGlow;

    const pinchHex = hState.trigger_clicked ? 0xf43f5e : handObj.accentHex;
    pinchTipMat.color.setHex(pinchHex);
    pinchTipMat.emissive.setHex(pinchHex);
    pinchTipMat.emissiveIntensity = 0.45 + (hState.trigger || 0) * 1.35;
  }
}

// --- VRM Avatar State & Exact Calibrated Hand Rotation Offsets ---
let currentVrm = null;
let currentAvatarName = 'Vivi.vrm';
let pendingAvatarUrl = './avatars/Vivi.vrm';
let pendingAvatarLabel = 'Vivi Neko Pastel';
let nekoEnabled = true;
let nekoEarsGroup = null;
let nekoTailSegments = [];
let nekoTailRoot = null;
const avatarRoot = new THREE.Group();
// VRM 1.0 (and VRMUtils.rotateVRM0) faces +Z locally -> rotate 180 deg around Y so avatar faces -Z toward mirror!
avatarRoot.rotation.y = Math.PI;
avatarRoot.visible = renderMode === 'vrm';
scene.add(avatarRoot);

function setObjectLayerRecursive(obj, layer) {
  obj.layers.set(layer);
  obj.traverse((child) => child.layers.set(layer));
}

function attachKawaiiNekoAccessories(vrm) {
  // Clean previous accessories if any
  if (nekoEarsGroup && nekoEarsGroup.parent) nekoEarsGroup.parent.remove(nekoEarsGroup);
  if (nekoTailRoot && nekoTailRoot.parent) nekoTailRoot.parent.remove(nekoTailRoot);
  nekoEarsGroup = null;
  nekoTailRoot = null;
  nekoTailSegments = [];

  avatarRoot.updateMatrixWorld(true);
  const headBone = vrm.humanoid.getNormalizedBoneNode('head');
  const hipsBone = vrm.humanoid.getNormalizedBoneNode('hips');

  const furOuterMat = new THREE.MeshStandardMaterial({
    color: 0x262133,
    roughness: 0.72,
    metalness: 0.05,
  });
  const earInnerMat = new THREE.MeshStandardMaterial({
    color: 0xff9ec7,
    emissive: 0xff6fa8,
    emissiveIntensity: 0.22,
    roughness: 0.55,
  });
  const tipMat = new THREE.MeshStandardMaterial({
    color: 0xfff1f7,
    roughness: 0.65,
  });
  const ribbonMat = new THREE.MeshStandardMaterial({
    color: 0xf43f5e,
    emissive: 0xbe123c,
    emissiveIntensity: 0.18,
    roughness: 0.4,
  });
  const bellMat = new THREE.MeshStandardMaterial({
    color: 0xfacc15,
    roughness: 0.25,
    metalness: 0.75,
  });

  // Compute exact local forward sign (+1 or -1 along bone Z) toward the mirror (-Z world)
  const localForwardZ = (bone) => {
    const qWorld = new THREE.Quaternion();
    bone.getWorldQuaternion(qWorld);
    const localFwd = new THREE.Vector3(0, 0, -1).applyQuaternion(qWorld.invert());
    return localFwd.z >= 0 ? 1.0 : -1.0;
  };

  if (headBone) {
    const fwdSign = localForwardZ(headBone);
    nekoEarsGroup = new THREE.Group();
    nekoEarsGroup.visible = nekoEnabled;

    for (const side of [-1, 1]) {
      const earPivot = new THREE.Group();
      earPivot.position.set(side * 0.080, 0.162, fwdSign * 0.006);
      earPivot.rotation.set(fwdSign * 0.14, side * -0.18 * fwdSign, side * -0.42);

      // Sculpted soft cat ear outer shell
      const outerGeo = new THREE.ConeGeometry(0.052, 0.118, 6);
      outerGeo.scale(1.0, 1.0, 0.46);
      const outerMesh = new THREE.Mesh(outerGeo, furOuterMat);
      outerMesh.position.set(0, 0.048, 0);
      earPivot.add(outerMesh);

      // Soft sakura-pink inner ear strictly on front (+fwdSign) face
      const innerGeo = new THREE.ConeGeometry(0.032, 0.082, 5);
      innerGeo.scale(1.0, 1.0, 0.28);
      const innerMesh = new THREE.Mesh(innerGeo, earInnerMat);
      innerMesh.position.set(0, 0.042, fwdSign * 0.017);
      earPivot.add(innerMesh);

      // Tiny kawaii bow + gold bell on one ear
      if (side === 1) {
        const bowL = new THREE.Mesh(new THREE.SphereGeometry(0.014, 10, 10), ribbonMat);
        bowL.scale.set(1.3, 0.75, 0.6);
        bowL.position.set(0.026, 0.006, fwdSign * 0.022);
        const bowR = bowL.clone();
        bowR.position.set(0.046, 0.004, fwdSign * 0.020);
        const bell = new THREE.Mesh(new THREE.SphereGeometry(0.009, 10, 10), bellMat);
        bell.position.set(0.036, -0.006, fwdSign * 0.026);
        earPivot.add(bowL, bowR, bell);
      }

      nekoEarsGroup.add(earPivot);
    }
    setObjectLayerRecursive(nekoEarsGroup, LAYER_THIRD_PERSON_ONLY);
    headBone.add(nekoEarsGroup);
  }

  if (hipsBone) {
    const fwdSign = localForwardZ(hipsBone);
    const backSign = -fwdSign; // Strictly BEHIND the avatar's hips!
    nekoTailRoot = new THREE.Group();
    nekoTailRoot.position.set(0, 0.02, backSign * 0.12);
    // Angle slightly out to one side so the playful wagging tail tip peeks out behind the hip in the mirror!
    nekoTailRoot.rotation.set(0, backSign * 0.48, 0);
    nekoTailRoot.visible = nekoEnabled;

    let parent = nekoTailRoot;
    const segCount = 6;
    const segLen = 0.095;
    for (let i = 0; i < segCount; i++) {
      const segPivot = new THREE.Group();
      if (i > 0) segPivot.position.set(0, 0, backSign * segLen);
      const radius = 0.021 - i * 0.0013;
      const geo = new THREE.CapsuleGeometry(Math.max(0.011, radius), segLen * 0.75, 6, 10);
      geo.rotateX(Math.PI * 0.5);
      const mat = i === segCount - 1 ? tipMat : furOuterMat;
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(0, 0, backSign * segLen * 0.5);
      segPivot.add(mesh);
      parent.add(segPivot);
      nekoTailSegments.push({ pivot: segPivot, backSign });
      parent = segPivot;
    }
    setObjectLayerRecursive(nekoTailRoot, LAYER_THIRD_PERSON_ONLY);
    hipsBone.add(nekoTailRoot);
  }
}

let avatarEyeHeight = 1.48;
let armLens = { left: [0.24, 0.23], right: [0.24, 0.23] };

// Exact proper SO(3) calibration rotations mapping Free-Hands wrist neutral (+Y fingers, -Z palm)
// to VRM 1.0 normalized T-pose hand bones (Right: -X fingers, -Y palm, +Z thumb; Left: +X fingers, -Y palm, +Z thumb)
const Q_HAND_ALIGN_RIGHT = new THREE.Quaternion().setFromRotationMatrix(
  new THREE.Matrix4().set(
    0, 0, -1, 0,
    -1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 0, 1
  )
);
const Q_HAND_ALIGN_LEFT = new THREE.Quaternion().setFromRotationMatrix(
  new THREE.Matrix4().set(
    0, 0, 1, 0,
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 0, 1
  )
);

const loader = new GLTFLoader();
loader.register((parser) => new VRMLoaderPlugin(parser));

async function loadVrmAvatar(url, label = 'Seed-san.vrm') {
  loadingEl.style.display = 'flex';
  loadingEl.textContent = `Cargando avatar VRM: ${label}...`;
  try {
    const gltf = await loader.loadAsync(url);
    const vrm = gltf.userData.vrm;
    if (!vrm) throw new Error('El archivo no contiene datos VRM válidos.');

    if (currentVrm) {
      avatarRoot.remove(currentVrm.scene);
      VRMUtils.deepDispose(currentVrm.scene);
      currentVrm = null;
    }

    VRMUtils.removeUnnecessaryVertices(gltf.scene);
    VRMUtils.combineSkeletons(gltf.scene);
    VRMUtils.rotateVRM0(vrm); // Ensures BOTH VRM 0.x and VRM 1.0 face +Z consistently

    currentVrm = vrm;
    currentAvatarName = label;
    avatarRoot.add(vrm.scene);
    avatarRoot.visible = renderMode === 'vrm';
    avatarRoot.updateMatrixWorld(true);

    // Setup native VRChat-style FirstPerson layer separation (Head -> Layer 2 for Mirror, Body/Arms -> Layer 0)
    if (vrm.firstPerson) {
      vrm.firstPerson.setup({
        firstPersonOnlyLayer: LAYER_FIRST_PERSON_ONLY,
        thirdPersonOnlyLayer: LAYER_THIRD_PERSON_ONLY,
      });
    }

    // Attach optional kawaii 3D Neko ears (Layer 2) and animated cat tail!
    attachKawaiiNekoAccessories(vrm);

    // Measure avatar real eye height & upper/lower arm lengths for exact 2-bone IK
    const headNode = vrm.humanoid.getNormalizedBoneNode('head');
    if (headNode) {
      const headPos = new THREE.Vector3();
      headNode.getWorldPosition(headPos);
      avatarEyeHeight = headPos.y + 0.065;
    }
    for (const side of ['left', 'right']) {
      const u = vrm.humanoid.getNormalizedBoneNode(`${side}UpperArm`);
      const l = vrm.humanoid.getNormalizedBoneNode(`${side}LowerArm`);
      const h = vrm.humanoid.getNormalizedBoneNode(`${side}Hand`);
      if (u && l && h) {
        const pu = new THREE.Vector3();
        const pl = new THREE.Vector3();
        const ph = new THREE.Vector3();
        u.getWorldPosition(pu);
        l.getWorldPosition(pl);
        h.getWorldPosition(ph);
        armLens[side] = [Math.max(0.14, pu.distanceTo(pl)), Math.max(0.14, pl.distanceTo(ph))];
      }
    }

    loadingEl.style.display = 'none';
    updateBadge();
  } catch (err) {
    loadingEl.textContent = `Error cargando VRM: ${err}`;
    console.error(err);
  }
}

// --- Analytical 2-Bone Arm IK Solver (Shoulder -> Elbow -> Wrist) ---
const _tmpS = new THREE.Vector3();
const _tmpDir = new THREE.Vector3();
const _tmpPole = new THREE.Vector3();
const _tmpOrtho = new THREE.Vector3();
const _tmpElbow = new THREE.Vector3();
const _tmpU1 = new THREE.Vector3();
const _tmpU2 = new THREE.Vector3();
const _tmpParentQ = new THREE.Quaternion();
const _tmpParentInv = new THREE.Quaternion();
const _tmpDesiredWorldQ = new THREE.Quaternion();
const _tmpRestAxis = new THREE.Vector3();
const _tmpLocalDir = new THREE.Vector3();
const _tmpRotQ = new THREE.Quaternion();

function solveTwoBoneArmIK(vrm, side, targetWorldPos, handWorldQuat, playspaceYaw) {
  const upper = vrm.humanoid.getNormalizedBoneNode(`${side}UpperArm`);
  const lower = vrm.humanoid.getNormalizedBoneNode(`${side}LowerArm`);
  const hand = vrm.humanoid.getNormalizedBoneNode(`${side}Hand`);
  if (!upper || !lower || !hand) return;

  const isRight = side === 'right';
  const [L1, L2] = armLens[side];

  // Reset upper/lower before computing world shoulder anchor cleanly
  upper.quaternion.identity();
  lower.quaternion.identity();
  avatarRoot.updateMatrixWorld(true);

  upper.getWorldPosition(_tmpS);
  _tmpDir.subVectors(targetWorldPos, _tmpS);
  const rawDist = _tmpDir.length();
  const minDist = Math.abs(L1 - L2) + 0.03;
  const maxDist = L1 + L2 - 0.008;
  const d = THREE.MathUtils.clamp(rawDist, minDist, maxDist);
  if (rawDist > 1e-5) {
    _tmpDir.divideScalar(rawDist);
  } else {
    _tmpDir.set(isRight ? 0.3 : -0.3, -0.8, -0.4).normalize();
  }

  // Law of cosines for shoulder angle
  const cosA = THREE.MathUtils.clamp((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d), -1, 1);
  const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA));

  // Natural ergonomic elbow pole: down + slightly outward & backward, rotated by playspaceYaw
  _tmpPole.set(isRight ? 0.42 : -0.42, -0.85, 0.38).normalize();
  _tmpPole.applyAxisAngle(new THREE.Vector3(0, 1, 0), playspaceYaw);

  // Orthogonalize pole against shoulder->target axis
  _tmpOrtho.copy(_tmpPole).addScaledVector(_tmpDir, -_tmpPole.dot(_tmpDir));
  if (_tmpOrtho.lengthSq() < 1e-5) {
    _tmpOrtho.set(0, -1, 0);
  } else {
    _tmpOrtho.normalize();
  }

  // World-space elbow position E
  _tmpElbow.copy(_tmpS)
    .addScaledVector(_tmpDir, L1 * cosA)
    .addScaledVector(_tmpOrtho, L1 * sinA);

  // 1. Orient UpperArm from S -> E
  _tmpU1.subVectors(_tmpElbow, _tmpS).normalize();
  upper.parent.getWorldQuaternion(_tmpParentQ);
  _tmpParentInv.copy(_tmpParentQ).invert();
  _tmpLocalDir.copy(_tmpU1).applyQuaternion(_tmpParentInv).normalize();
  // In VRM 1.0 normalized T-pose: Left arm extends +X, Right arm extends -X
  _tmpRestAxis.set(isRight ? -1 : 1, 0, 0);
  upper.quaternion.setFromUnitVectors(_tmpRestAxis, _tmpLocalDir);
  upper.updateMatrixWorld(true);

  // 2. Orient LowerArm from E -> Target
  _tmpU2.subVectors(targetWorldPos, _tmpElbow).normalize();
  lower.parent.getWorldQuaternion(_tmpParentQ);
  _tmpParentInv.copy(_tmpParentQ).invert();
  _tmpLocalDir.copy(_tmpU2).applyQuaternion(_tmpParentInv).normalize();
  lower.quaternion.setFromUnitVectors(_tmpRestAxis, _tmpLocalDir);
  lower.updateMatrixWorld(true);

  // 3. Orient Hand wrist from tracked 6DoF quaternion with exact SO(3) hand alignment
  hand.parent.getWorldQuaternion(_tmpParentQ);
  _tmpParentInv.copy(_tmpParentQ).invert();
  const alignQ = isRight ? Q_HAND_ALIGN_RIGHT : Q_HAND_ALIGN_LEFT;
  _tmpDesiredWorldQ.copy(handWorldQuat).multiply(alignQ);
  hand.quaternion.copy(_tmpParentInv).multiply(_tmpDesiredWorldQ);
}

// --- 30-Bone VRM Finger Articulation ---
const FINGER_BONES = {
  thumb: ['ThumbMetacarpal', 'ThumbProximal', 'ThumbDistal'],
  index: ['IndexProximal', 'IndexIntermediate', 'IndexDistal'],
  middle: ['MiddleProximal', 'MiddleIntermediate', 'MiddleDistal'],
  ring: ['RingProximal', 'RingIntermediate', 'RingDistal'],
  pinky: ['LittleProximal', 'LittleIntermediate', 'LittleDistal'],
};

function applyVrmFingers(vrm, side, jointsRad, splaysRad) {
  if (!jointsRad) return;
  const isRight = side === 'right';
  const curlSign = isRight ? 1.0 : -1.0;

  for (const [fingerName, boneSuffixes] of Object.entries(FINGER_BONES)) {
    const curls = jointsRad[fingerName] || [0, 0, 0];
    const splay = (splaysRad && splaysRad[fingerName]) ? splaysRad[fingerName] : 0;

    for (let j = 0; j < 3; j++) {
      const node = vrm.humanoid.getNormalizedBoneNode(`${side}${boneSuffixes[j]}`);
      if (!node) continue;
      const angle = THREE.MathUtils.clamp(curls[j] || 0, 0, 1.55);
      if (fingerName === 'thumb') {
        if (j === 0) {
          node.rotation.set(0.12, -curlSign * (0.28 + angle * 0.55), curlSign * (0.18 + angle * 0.35));
        } else {
          node.rotation.set(0, -curlSign * angle * 0.65, curlSign * angle * 0.35);
        }
      } else {
        const ySplay = j === 0 ? (-curlSign * splay * 0.5) : 0;
        node.rotation.set(0, ySplay, curlSign * angle);
      }
    }
  }
}

// --- 52 ARKit Blendshapes -> VRM 1.0 Expressions + Eye Gaze ---
function applyVrmFaceExpressions(vrm, bs) {
  const em = vrm.expressionManager;
  if (!em || !bs) return;

  const g = (k) => THREE.MathUtils.clamp(bs[k] || 0, 0, 1);

  // Blinking (independent left & right eyes!)
  const blinkL = g('eyeBlinkLeft');
  const blinkR = g('eyeBlinkRight');
  em.setValue('blinkLeft', THREE.MathUtils.smoothstep(blinkL, 0.15, 0.72));
  em.setValue('blinkRight', THREE.MathUtils.smoothstep(blinkR, 0.15, 0.72));

  // Mouth vowels & lip movement
  const jawOpen = THREE.MathUtils.clamp(g('jawOpen') * 1.45, 0, 1);
  const pucker = THREE.MathUtils.clamp((g('mouthPucker') + g('mouthFunnel')) * 0.85, 0, 1);
  const stretch = THREE.MathUtils.clamp((g('mouthStretchLeft') + g('mouthStretchRight')) * 0.7, 0, 1);
  em.setValue('aa', jawOpen);
  em.setValue('ou', pucker);
  em.setValue('ee', stretch * (1 - jawOpen * 0.5));
  em.setValue('oh', jawOpen * pucker);

  // Emotions: smile, surprised, angry, sad
  const smile = THREE.MathUtils.clamp((g('mouthSmileLeft') + g('mouthSmileRight')) * 0.75, 0, 1);
  const surprised = THREE.MathUtils.clamp((g('browInnerUp') + (g('eyeWideLeft') + g('eyeWideRight')) * 0.5) * 0.8, 0, 1);
  const angry = THREE.MathUtils.clamp((g('browDownLeft') + g('browDownRight')) * 0.7, 0, 1);
  const sad = THREE.MathUtils.clamp((g('mouthFrownLeft') + g('mouthFrownRight')) * 0.75, 0, 1);

  em.setValue('happy', smile);
  em.setValue('surprised', surprised);
  em.setValue('angry', angry);
  em.setValue('sad', sad);

  // Eye gaze (Seed-san uses LookAt expression presets: lookLeft/Right/Up/Down)
  const lookLeft = THREE.MathUtils.clamp((g('eyeLookOutLeft') + g('eyeLookInRight')) * 0.9, 0, 1);
  const lookRight = THREE.MathUtils.clamp((g('eyeLookInLeft') + g('eyeLookOutRight')) * 0.9, 0, 1);
  const lookUp = THREE.MathUtils.clamp((g('eyeLookUpLeft') + g('eyeLookUpRight')) * 0.9, 0, 1);
  const lookDown = THREE.MathUtils.clamp((g('eyeLookDownLeft') + g('eyeLookDownRight')) * 0.9, 0, 1);
  em.setValue('lookLeft', lookLeft);
  em.setValue('lookRight', lookRight);
  em.setValue('lookUp', lookUp);
  em.setValue('lookDown', lookDown);
}

// --- Latest State + 60-144Hz Frame-Rate-Independent Smooth Interpolator ---
// Eliminates choppy 15-30Hz webcam steps even when monitor/WebGL runs at 60-144 FPS!
let latestState = null;
let lastStateArrivalSec = 0;
let smoothTauSec = 0.042; // 42ms default smoothing time constant (live-adjustable via slider)

const smInitialized = { ok: false };
const smHeadPos = new THREE.Vector3(0, 1.48, 0);
const smHeadQuat = new THREE.Quaternion();
let smPlayspaceYaw = 0;
const smHandPos = [new THREE.Vector3(-0.24, 1.16, -0.34), new THREE.Vector3(0.24, 1.16, -0.34)];
const smHandQuat = [new THREE.Quaternion(), new THREE.Quaternion()];
const smFingerJoints = [
  { thumb: [0, 0, 0], index: [0, 0, 0], middle: [0, 0, 0], ring: [0, 0, 0], pinky: [0, 0, 0] },
  { thumb: [0, 0, 0], index: [0, 0, 0], middle: [0, 0, 0], ring: [0, 0, 0], pinky: [0, 0, 0] },
];
const smFingerSplays = [
  { thumb: 0, index: 0, middle: 0, ring: 0, pinky: 0 },
  { thumb: 0, index: 0, middle: 0, ring: 0, pinky: 0 },
];
const smBlendshapes = {};

window.updateFreeHandsState = function (state) {
  latestState = state;
  lastStateArrivalSec = performance.now() * 0.001;
};

window.setRenderSmoothMs = function (ms) {
  smoothTauSec = THREE.MathUtils.clamp((Number(ms) || 42) * 0.001, 0.005, 0.14);
};

window.setCameraMode = function (mode) {
  cameraMode = mode === 'third_person' ? 'third_person' : 'first_person';
  orbitControls.enabled = cameraMode === 'third_person';
  updateBadge();
};

window.setMirrorMode = function (quality) {
  rebuildMirror(quality);
};

window.setRenderMode = function (mode) {
  if (mode === 'vrm' || mode === 'skeleton' || mode === 'floating_hands') {
    renderMode = mode;
  } else {
    renderMode = 'floating_hands';
  }
  avatarRoot.visible = renderMode === 'vrm';
  if (currentVrm) {
    currentVrm.scene.visible = renderMode === 'vrm';
  }
  floatingHands[0].root.visible = renderMode === 'floating_hands';
  floatingHands[1].root.visible = renderMode === 'floating_hands';
  debugHands[0].visible = renderMode === 'skeleton';
  debugHands[1].visible = renderMode === 'skeleton';
  // Lazy-load the VRM avatar only when the user enters VRM mode (keeps Floating Hands startup instant!)
  if (renderMode === 'vrm' && !currentVrm && pendingAvatarUrl) {
    loadVrmAvatar(pendingAvatarUrl, pendingAvatarLabel);
  }
  updateBadge();
};

window.resetSandboxCubes = function () {
  resetCubes();
};

window.loadCustomAvatarUrl = function (url, name) {
  pendingAvatarUrl = url;
  pendingAvatarLabel = name || 'Custom.vrm';
  if (renderMode === 'vrm') {
    loadVrmAvatar(pendingAvatarUrl, pendingAvatarLabel);
  }
};

window.setNekoMode = function (enabled) {
  nekoEnabled = Boolean(enabled);
  if (nekoEarsGroup) nekoEarsGroup.visible = nekoEnabled;
  if (nekoTailRoot) nekoTailRoot.visible = nekoEnabled;
  updateBadge();
};

function updateBadge() {
  const modeLbl = cameraMode === 'first_person' ? '1ª Persona' : '3ª Persona (Órbita)';
  const mirLbl = mirrorQuality === 'off' ? 'Espejo OFF' : `Espejo ${mirrorQuality.toUpperCase()}`;
  const nekoTag = nekoEnabled ? ' · Neko ON' : '';
  let mdlLbl = 'Manos Flotantes (Sin Cuerpo)';
  if (renderMode === 'skeleton') {
    mdlLbl = 'Modo Técnico 3D';
  } else if (renderMode === 'vrm') {
    mdlLbl = `Avatar: ${currentAvatarName}${nekoTag}`;
  }
  badgeEl.innerHTML = `<span class="accent">${modeLbl}</span> · ${mirLbl} · ${mdlLbl}`;
}

// --- Main 60 FPS Render & Physics Loop ---
const clock = new THREE.Clock();
const _qHeadTarget = new THREE.Quaternion();
const _qHeadVelDelta = new THREE.Quaternion();
const _vHeadTarget = new THREE.Vector3();
const _vAngAxis = new THREE.Vector3();
const _qPlayspaceInv = new THREE.Quaternion();
const _qHeadLocal = new THREE.Quaternion();
const _eulerHead = new THREE.Euler(0, 0, 0, 'YXZ');
const _handPosTarget = [new THREE.Vector3(), new THREE.Vector3()];
const _handQuatTarget = [new THREE.Quaternion(), new THREE.Quaternion()];
const _handPos = [new THREE.Vector3(), new THREE.Vector3()];
const _palmPos = [new THREE.Vector3(), new THREE.Vector3()];
const _rayOrigin = new THREE.Vector3();
const _handVel = [new THREE.Vector3(), new THREE.Vector3()];
const _handQuat = [new THREE.Quaternion(), new THREE.Quaternion()];
const _rayDir = new THREE.Vector3();
const _toCube = new THREE.Vector3();
const _idleHandQuat = new THREE.Quaternion().setFromEuler(new THREE.Euler(-1.22, 0, 0, 'XYZ'));

function expAlpha(dt, tau) {
  return 1.0 - Math.exp(-dt / Math.max(0.004, tau));
}

function angleLerp(cur, target, alpha) {
  let diff = ((target - cur + Math.PI) % (2 * Math.PI)) - Math.PI;
  if (diff < -Math.PI) diff += 2 * Math.PI;
  return cur + diff * alpha;
}

function mapVrPosToAvatarRoom(vrPos, vrEyeHeight) {
  const yShift = avatarEyeHeight - (vrEyeHeight || 1.65);
  return new THREE.Vector3(vrPos[0], vrPos[1] + yShift, vrPos[2]);
}

function stepPhysicsAndLasers(dt, hands, vrEyeHeight) {
  for (let i = 0; i < 2; i++) {
    const h = hands[i];
    const sign = i === 1 ? 1.0 : -1.0;
    _handPos[i].copy(smHandPos[i]);
    _handVel[i].set(h.vel[0], h.vel[1], h.vel[2]);
    _handQuat[i].copy(smHandQuat[i]);
    // Grab center inside the palm (6.5cm along +Y fingers, 2.6cm in front of -Z palm)
    _palmPos[i].set(0, 0.065, -0.026).applyQuaternion(_handQuat[i]).add(_handPos[i]);

    const line = laserLines[i];
    if (h.trigger > 0.25 && !h.occluded) {
      // Point laser naturally along pointing fingers (+Y, slight ergonomic palm pitch) from index knuckle
      _rayOrigin.set(-0.028 * sign, 0.115, -0.010).applyQuaternion(_handQuat[i]).add(_handPos[i]);
      _rayDir.set(0, 0.96, -0.28).normalize().applyQuaternion(_handQuat[i]).normalize();
      const posArr = line.geometry.attributes.position.array;
      posArr[0] = _rayOrigin.x;
      posArr[1] = _rayOrigin.y;
      posArr[2] = _rayOrigin.z;
      posArr[3] = _rayOrigin.x + _rayDir.x * 2.2;
      posArr[4] = _rayOrigin.y + _rayDir.y * 2.2;
      posArr[5] = _rayOrigin.z + _rayDir.z * 2.2;
      line.geometry.attributes.position.needsUpdate = true;
      line.material.color.setHex(h.trigger_clicked ? 0xf43f5e : (i === 0 ? 0x22d3ee : 0xf59e0b));
      line.visible = true;

      const justFired = h.trigger_clicked && !prevTriggerClick[i];
      if (justFired) {
        for (const c of cubes) {
          _toCube.subVectors(c.mesh.position, _rayOrigin);
          const proj = _toCube.dot(_rayDir);
          if (proj > 0.04) {
            const perpSq = _toCube.lengthSq() - proj * proj;
            if (perpSq <= (c.size * 1.25) ** 2) {
              c.hitFlash = 0.35;
              c.vel.copy(_rayDir).multiplyScalar(1.35).add(new THREE.Vector3(0, 0.35, 0));
              hitsScore += 1;
              scoreEl.textContent = `Impactos: ${hitsScore}`;
            }
          }
        }
      }
    } else {
      line.visible = false;
    }
    prevTriggerClick[i] = Boolean(h.trigger_clicked);
  }

  // Virtual Aerial Joystick indicator
  const joyHandIdx = hands[0].joystick_active ? 0 : (hands[1].joystick_active ? 1 : -1);
  if (joyHandIdx >= 0 && hands[joyHandIdx].joystick_anchor) {
    const anc = mapVrPosToAvatarRoom(hands[joyHandIdx].joystick_anchor, vrEyeHeight);
    joyAnchorMesh.position.copy(anc);
    joyAnchorMesh.visible = true;
    const arr = joyTetherLine.geometry.attributes.position.array;
    arr[0] = anc.x; arr[1] = anc.y; arr[2] = anc.z;
    arr[3] = _handPos[joyHandIdx].x; arr[4] = _handPos[joyHandIdx].y; arr[5] = _handPos[joyHandIdx].z;
    joyTetherLine.geometry.attributes.position.needsUpdate = true;
    joyTetherLine.visible = true;
  } else {
    joyAnchorMesh.visible = false;
    joyTetherLine.visible = false;
  }

  // Cubes grab/throw physics (centered inside palm instead of wrist!)
  for (const c of cubes) {
    if (c.hitFlash > 0) {
      c.hitFlash = Math.max(0, c.hitFlash - dt);
      c.mesh.material.emissive.setHex(c.hitFlash > 0 ? 0xffffff : c.baseColor);
      c.mesh.material.emissiveIntensity = c.hitFlash > 0 ? 0.9 : 0.22;
    }
    if (c.heldBy >= 0) {
      const hh = hands[c.heldBy];
      if (hh.grip_engaged && !hh.occluded) {
        c.mesh.position.copy(_palmPos[c.heldBy]);
        c.mesh.quaternion.copy(_handQuat[c.heldBy]);
        c.vel.copy(_handVel[c.heldBy]);
      } else {
        c.heldBy = -1;
      }
    } else {
      let grabbed = false;
      for (let i = 0; i < 2; i++) {
        if (hands[i].grip_engaged && !hands[i].occluded) {
          if (c.mesh.position.distanceTo(_palmPos[i]) < c.size + 0.11) {
            c.heldBy = i;
            c.mesh.position.copy(_palmPos[i]);
            grabbed = true;
            break;
          }
        }
      }
      if (!grabbed) {
        const floorY = 0.94 + c.size * 0.5;
        if (c.mesh.position.y > floorY || c.vel.lengthSq() > 0.0004) {
          c.vel.y -= 3.5 * dt;
          c.mesh.position.addScaledVector(c.vel, dt);
          c.vel.multiplyScalar(0.985);
          if (c.mesh.position.y < floorY) {
            c.mesh.position.y = floorY;
            c.vel.y = -c.vel.y * 0.42;
            c.vel.x *= 0.72;
            c.vel.z *= 0.72;
          }
        }
      }
    }
  }
}

function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.05);

  if (latestState) {
    const st = latestState;
    const vrEyeH = st.vr_eye_height || 1.65;
    const psYawTarget = st.playspace_yaw || 0;

    // Micro kinematic extrapolation (clamped <= 28 ms) bridges inter-webcam frame gaps cleanly
    const ageSec = THREE.MathUtils.clamp(performance.now() * 0.001 - lastStateArrivalSec, 0, 0.028);

    _vHeadTarget.copy(mapVrPosToAvatarRoom(st.head.pos, vrEyeH));
    if (st.head.vel) {
      _vHeadTarget.x += st.head.vel[0] * ageSec * 0.5;
      _vHeadTarget.y += st.head.vel[1] * ageSec * 0.5;
      _vHeadTarget.z += st.head.vel[2] * ageSec * 0.5;
    }
    _qHeadTarget.set(st.head.rot[1], st.head.rot[2], st.head.rot[3], st.head.rot[0]).normalize();
    if (st.head.ang_vel) {
      const wx = st.head.ang_vel[0], wy = st.head.ang_vel[1], wz = st.head.ang_vel[2];
      const omega = Math.hypot(wx, wy, wz);
      if (omega > 0.02) {
        _vAngAxis.set(wx / omega, wy / omega, wz / omega);
        _qHeadVelDelta.setFromAxisAngle(_vAngAxis, Math.min(0.18, omega * ageSec * 0.45));
        _qHeadTarget.premultiply(_qHeadVelDelta).normalize();
      }
    }

    const handsArr = [st.left, st.right];
    for (let i = 0; i < 2; i++) {
      const h = handsArr[i];
      _handPosTarget[i].copy(mapVrPosToAvatarRoom(h.pos, vrEyeH));
      if (h.vel && !h.occluded) {
        _handPosTarget[i].x += h.vel[0] * ageSec * 0.55;
        _handPosTarget[i].y += h.vel[1] * ageSec * 0.55;
        _handPosTarget[i].z += h.vel[2] * ageSec * 0.55;
      }
      _handQuatTarget[i].set(h.rot[1], h.rot[2], h.rot[3], h.rot[0]).normalize();
    }

    if (!smInitialized.ok) {
      smHeadPos.copy(_vHeadTarget);
      smHeadQuat.copy(_qHeadTarget);
      smPlayspaceYaw = psYawTarget;
      smHandPos[0].copy(_handPosTarget[0]);
      smHandPos[1].copy(_handPosTarget[1]);
      smHandQuat[0].copy(_handQuatTarget[0]);
      smHandQuat[1].copy(_handQuatTarget[1]);
      smInitialized.ok = true;
    } else {
      // Smooth continuous 60-144Hz interpolation!
      const aHeadPos = expAlpha(dt, smoothTauSec * 1.05);
      const aHeadRot = expAlpha(dt, smoothTauSec * 1.15);
      const aHandPos = expAlpha(dt, smoothTauSec * 0.80);
      const aHandRot = expAlpha(dt, smoothTauSec * 0.85);
      const aFinger = expAlpha(dt, smoothTauSec * 0.90);
      const aFace = expAlpha(dt, smoothTauSec * 1.05);

      smHeadPos.lerp(_vHeadTarget, aHeadPos);
      smHeadQuat.slerp(_qHeadTarget, aHeadRot);
      smPlayspaceYaw = angleLerp(smPlayspaceYaw, psYawTarget, aHeadRot);

      for (let i = 0; i < 2; i++) {
        smHandPos[i].lerp(_handPosTarget[i], aHandPos);
        smHandQuat[i].slerp(_handQuatTarget[i], aHandRot);

        const fj = handsArr[i].finger_joints;
        if (fj) {
          for (const fname of Object.keys(smFingerJoints[i])) {
            const tgt = fj[fname] || [0, 0, 0];
            const cur = smFingerJoints[i][fname];
            cur[0] += (tgt[0] - cur[0]) * aFinger;
            cur[1] += (tgt[1] - cur[1]) * aFinger;
            cur[2] += (tgt[2] - cur[2]) * aFinger;
          }
        }
        const fs = handsArr[i].finger_splays;
        if (fs) {
          for (const fname of Object.keys(smFingerSplays[i])) {
            const tv = fs[fname] || 0;
            smFingerSplays[i][fname] += (tv - smFingerSplays[i][fname]) * aFinger;
          }
        }
      }

      if (st.blendshapes) {
        for (const [k, v] of Object.entries(st.blendshapes)) {
          const prev = smBlendshapes[k] ?? v;
          smBlendshapes[k] = prev + (v - prev) * aFace;
        }
      }
    }

    // Update First-Person eye camera smoothly at full monitor refresh rate!
    fpCamera.position.copy(smHeadPos);
    fpCamera.quaternion.copy(smHeadQuat);

    // Step cubes, lasers, and hand world poses using smoothed 60-144Hz poses
    stepPhysicsAndLasers(dt, handsArr, vrEyeH);
    for (let i = 0; i < 2; i++) {
      debugHands[i].position.copy(_handPos[i]);
      debugHands[i].quaternion.copy(_handQuat[i]);
      floatingHands[i].root.position.copy(_handPos[i]);
      floatingHands[i].root.quaternion.copy(_handQuat[i]);
      applyFloatingHandFingers(floatingHands[i], smFingerJoints[i], smFingerSplays[i], handsArr[i]);
    }

    // Drive VRM 1.0 Avatar only when visible (zero CPU/GPU IK overhead in Floating Hands mode!)
    if (currentVrm && renderMode === 'vrm') {
      avatarRoot.position.set(smHeadPos.x, 0, smHeadPos.z);
      avatarRoot.rotation.set(0, Math.PI + smPlayspaceYaw, 0);

      _qPlayspaceInv.setFromAxisAngle(new THREE.Vector3(0, 1, 0), -smPlayspaceYaw);
      _qHeadLocal.copy(_qPlayspaceInv).multiply(smHeadQuat);
      _eulerHead.setFromQuaternion(_qHeadLocal, 'YXZ');

      const yaw = THREE.MathUtils.clamp(_eulerHead.y, -1.35, 1.35);
      const pitch = THREE.MathUtils.clamp(-_eulerHead.x, -0.85, 0.85);
      const roll = THREE.MathUtils.clamp(-_eulerHead.z, -0.55, 0.55);

      const spine = currentVrm.humanoid.getNormalizedBoneNode('spine');
      const neck = currentVrm.humanoid.getNormalizedBoneNode('neck');
      const head = currentVrm.humanoid.getNormalizedBoneNode('head');
      if (spine) spine.rotation.set(pitch * 0.10, yaw * 0.12, roll * 0.10);
      if (neck) neck.rotation.set(pitch * 0.35, yaw * 0.35, roll * 0.35);
      if (head) head.rotation.set(pitch * 0.55, yaw * 0.53, roll * 0.55);

      // 2-Bone Analytical Arm IK for Left & Right hands
      solveTwoBoneArmIK(currentVrm, 'left', smHandPos[0], smHandQuat[0], smPlayspaceYaw);
      solveTwoBoneArmIK(currentVrm, 'right', smHandPos[1], smHandQuat[1], smPlayspaceYaw);

      // 30-Bone Articulated Fingers (smoothed at 60-144Hz!)
      applyVrmFingers(currentVrm, 'left', smFingerJoints[0], smFingerSplays[0]);
      applyVrmFingers(currentVrm, 'right', smFingerJoints[1], smFingerSplays[1]);

      // Full Face Tracking Blendshapes (smoothed at 60-144Hz!)
      applyVrmFaceExpressions(currentVrm, smBlendshapes);

      currentVrm.update(dt);
    }
  } else {
    // Idle preview before tracking starts: stand in 1st-person with gently hovering floating hands!
    fpCamera.position.set(0, avatarEyeHeight, 0);
    fpCamera.lookAt(0, avatarEyeHeight - 0.12, -1.2);
    const tIdle = performance.now() * 0.001;
    const hover = Math.sin(tIdle * 1.8) * 0.012;
    floatingHands[0].root.position.set(-0.22, avatarEyeHeight - 0.22 + hover, -0.45);
    floatingHands[1].root.position.set(0.22, avatarEyeHeight - 0.22 - hover, -0.45);
    floatingHands[0].root.quaternion.copy(_idleHandQuat);
    floatingHands[1].root.quaternion.copy(_idleHandQuat);
    const relaxed = {
      thumb: [0.18, 0.16, 0.14],
      index: [0.16, 0.18, 0.12],
      middle: [0.20, 0.22, 0.14],
      ring: [0.24, 0.24, 0.16],
      pinky: [0.28, 0.26, 0.18],
    };
    applyFloatingHandFingers(floatingHands[0], relaxed, null, null);
    applyFloatingHandFingers(floatingHands[1], relaxed, null, null);
    if (currentVrm && renderMode === 'vrm') {
      currentVrm.update(dt);
    }
  }

  // Gently wag the kawaii 3D cat tail behind the avatar & subtle ear twitch when Neko mode is enabled
  if (nekoEnabled && nekoTailSegments.length > 0) {
    const tSec = performance.now() * 0.001;
    for (let i = 0; i < nekoTailSegments.length; i++) {
      const { pivot, backSign } = nekoTailSegments[i];
      // Graceful S-curve upward behind the hips + playful rhythmic wagging
      const basePitch = backSign * (i < 2 ? 0.16 : -0.26);
      const wag = Math.sin(tSec * 2.8 - i * 0.55) * (0.12 + i * 0.045);
      pivot.rotation.set(basePitch, wag, 0);
    }
  }
  if (nekoEnabled && nekoEarsGroup && nekoEarsGroup.children.length === 2) {
    const tSec = performance.now() * 0.001;
    const twitch = Math.pow(Math.max(0, Math.sin(tSec * 0.9)), 18) * 0.14;
    nekoEarsGroup.children[0].rotation.z = 0.42 + twitch;
    nekoEarsGroup.children[1].rotation.z = -0.42 - twitch * 0.4;
  }

  if (cameraMode === 'third_person') {
    orbitControls.update();
    renderer.render(scene, tpCamera);
  } else {
    renderer.render(scene, fpCamera);
  }
}

window.addEventListener('resize', () => {
  const w = Math.max(1, host.clientWidth);
  const h = Math.max(1, host.clientHeight);
  fpCamera.aspect = w / h;
  fpCamera.updateProjectionMatrix();
  tpCamera.aspect = w / h;
  tpCamera.updateProjectionMatrix();
  renderer.setSize(w, h);
});

buildVRChatRoom();
buildInteractiveCubes();
window.setRenderMode(renderMode);
animate();
