/**
 * JARVIS — Holographic Arc Reactor & Multi-Mode Particle Gyroscope Visualization.
 *
 * Combines a high-density quantum particle core with 3D concentric holographic
 * HUD rings, segmented gimbal reticles, and audio-reactive physical motion.
 */

import * as THREE from "three";

export type OrbState = "idle" | "listening" | "thinking" | "speaking" | "sleeping";

export interface Orb {
  setState(s: OrbState): void;
  setAnalyser(a: AnalyserNode | null): void;
  pause(): void;
  resume(): void;
  destroy(): void;
}

export function createOrb(canvas: HTMLCanvasElement): Orb {
  let destroyed = false;
  let paused = false;
  let frameCount = 0;
  const N = 950;

  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: true,
    powerPreference: "high-performance",
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.setClearColor(0x030509, 1);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 1, 1000);
  camera.position.z = 85;

  // Main container group for collective transforms & parallax
  const coreGroup = new THREE.Group();
  scene.add(coreGroup);

  // ── 1. Particle Cloud ──
  const geo = new THREE.BufferGeometry();
  const pos = new Float32Array(N * 3);
  const vel = new Float32Array(N * 3);
  const phase = new Float32Array(N);

  for (let i = 0; i < N; i++) {
    const theta = Math.random() * Math.PI * 2;
    const phi = Math.acos(2 * Math.random() - 1);
    const r = Math.pow(Math.random(), 0.55) * 26;
    pos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
    pos[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
    pos[i * 3 + 2] = r * Math.cos(phi);
    phase[i] = Math.random() * 1000;
  }

  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));

  const mat = new THREE.PointsMaterial({
    color: 0x00f8ff,
    size: 0.58,
    transparent: true,
    opacity: 0.85,
    sizeAttenuation: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });

  const points = new THREE.Points(geo, mat);
  coreGroup.add(points);

  // ── 2. Connection Lines ──
  const MAX_LINES = 1600;
  const linePos = new Float32Array(MAX_LINES * 6);
  const lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute("position", new THREE.BufferAttribute(linePos, 3));
  lineGeo.setDrawRange(0, 0);

  const lineMat = new THREE.LineBasicMaterial({
    color: 0x00f0ff,
    transparent: true,
    opacity: 0.15,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });

  const lines = new THREE.LineSegments(lineGeo, lineMat);
  coreGroup.add(lines);

  // ── 3. Traveling Electrons ──
  const MAX_ELECTRONS = 250;
  const electronGeo = new THREE.BufferGeometry();
  const electronPos = new Float32Array(MAX_ELECTRONS * 3);
  electronGeo.setAttribute("position", new THREE.BufferAttribute(electronPos, 3));
  electronGeo.setDrawRange(0, 0);

  const electronMat = new THREE.PointsMaterial({
    color: 0xffffff,
    size: 0.9,
    transparent: true,
    opacity: 1.0,
    sizeAttenuation: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });

  const electrons = new THREE.Points(electronGeo, electronMat);
  coreGroup.add(electrons);

  interface Electron {
    sx: number; sy: number; sz: number;
    ex: number; ey: number; ez: number;
    t: number; speed: number;
  }
  const activeElectrons: Electron[] = [];
  let electronSpawnRate = 0;
  let targetElectronRate = 0;
  let lastElectronSpawn = 0;
  let activeConnections: { x1: number; y1: number; z1: number; x2: number; y2: number; z2: number }[] = [];

  // ── 4. 3D Concentric Arc Reactor Gyroscope Rings ──

  // Helper: Create segmented circular arc line segments
  function createSegmentedRing(radius: number, segments: number, gapRatio: number = 0.2) {
    const ringGeo = new THREE.BufferGeometry();
    const positions: number[] = [];
    const totalSegs = segments * 2;
    const angleStep = (Math.PI * 2) / totalSegs;

    for (let i = 0; i < totalSegs; i += 2) {
      const startAngle = i * angleStep;
      const endAngle = (i + 1 - gapRatio) * angleStep;
      const steps = 16;
      const stepAngle = (endAngle - startAngle) / steps;

      for (let s = 0; s < steps; s++) {
        const a1 = startAngle + s * stepAngle;
        const a2 = startAngle + (s + 1) * stepAngle;
        positions.push(Math.cos(a1) * radius, Math.sin(a1) * radius, 0);
        positions.push(Math.cos(a2) * radius, Math.sin(a2) * radius, 0);
      }
    }

    ringGeo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    return ringGeo;
  }

  // Helper: Create radial tick mark ring
  function createTickRing(innerR: number, outerR: number, tickCount: number) {
    const tickGeo = new THREE.BufferGeometry();
    const positions: number[] = [];
    for (let i = 0; i < tickCount; i++) {
      const angle = (i / tickCount) * Math.PI * 2;
      const cos = Math.cos(angle);
      const sin = Math.sin(angle);
      positions.push(cos * innerR, sin * innerR, 0);
      positions.push(cos * outerR, sin * outerR, 0);
    }
    tickGeo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    return tickGeo;
  }

  // Ring 1: Inner Iris Gimbal
  const innerRingGeo = createSegmentedRing(18, 6, 0.25);
  const innerRingMat = new THREE.LineBasicMaterial({
    color: 0x00f0ff,
    transparent: true,
    opacity: 0.55,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const innerRing = new THREE.LineSegments(innerRingGeo, innerRingMat);
  coreGroup.add(innerRing);

  // Ring 2: Intermediate Tactical Reticle Ring with 48 Ticks
  const midTickGeo = createTickRing(26.5, 28, 48);
  const midTickMat = new THREE.LineBasicMaterial({
    color: 0x00f0ff,
    transparent: true,
    opacity: 0.45,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const midTickRing = new THREE.LineSegments(midTickGeo, midTickMat);
  coreGroup.add(midTickRing);

  // Ring 3: Outer Gimbal Ring (Multi-arc with gaps)
  const outerRingGeo = createSegmentedRing(34, 4, 0.35);
  const outerRingMat = new THREE.LineBasicMaterial({
    color: 0x00f0ff,
    transparent: true,
    opacity: 0.4,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const outerRing = new THREE.LineSegments(outerRingGeo, outerRingMat);
  coreGroup.add(outerRing);

  // Ring 4: Horizon Compass Ring with 4 Cardinal Markers
  const horizonGeo = createTickRing(39, 41.5, 8);
  const horizonMat = new THREE.LineBasicMaterial({
    color: 0x00f0ff,
    transparent: true,
    opacity: 0.3,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const horizonRing = new THREE.LineSegments(horizonGeo, horizonMat);
  coreGroup.add(horizonRing);

  // ── 5. State & Physics Management ──
  let state: OrbState = "idle";
  let targetRadius = 25, currentRadius = 25;
  let targetSpeed = 0.3, currentSpeed = 0.3;
  let targetBright = 0.6, currentBright = 0.6;
  let targetSize = 0.45, currentSize = 0.45;
  let lineAmount = 0, targetLineAmount = 0;
  let lineDistance = 8;

  // Colors
  const COLOR_CYAN = new THREE.Color(0x00f0ff);
  const COLOR_AZURE = new THREE.Color(0x0088ff);
  const COLOR_GOLD = new THREE.Color(0xf59e0b);
  const COLOR_SPEAKING = new THREE.Color(0x38bdf8);
  const COLOR_SLEEP = new THREE.Color(0x1e3a8a);
  let targetColor = COLOR_CYAN;

  // Transition tumble
  let spinX = 0, spinY = 0, spinZ = 0;
  let transitionEnergy = 0;
  let lastState: OrbState = "idle";

  // Depth Z
  let cloudZ = 0, cloudZVel = 0;

  // Audio Analyser
  let analyser: AnalyserNode | null = null;
  let freqData = new Uint8Array(64);
  let bass = 0, mid = 0;

  const clock = new THREE.Clock();

  function animate() {
    if (destroyed || paused) return;
    requestAnimationFrame(animate);
    const t = clock.getElapsedTime();

    // Configure state parameters
    switch (state) {
      case "sleeping":
        targetRadius = 30; targetSpeed = 0.05; targetBright = 0.18; targetSize = 0.25;
        targetLineAmount = 0.05; targetElectronRate = 0;
        targetColor = COLOR_SLEEP;
        break;
      case "idle":
        targetRadius = 26; targetSpeed = 0.25; targetBright = 0.55; targetSize = 0.4;
        targetLineAmount = 0.2; targetElectronRate = 0;
        targetColor = COLOR_CYAN;
        break;
      case "listening":
        targetRadius = 20; targetSpeed = 0.4; targetBright = 0.75; targetSize = 0.45;
        targetLineAmount = 0.5; targetElectronRate = 0.005;
        targetColor = COLOR_AZURE;
        break;
      case "thinking":
        targetRadius = 15; targetSpeed = 0.7; targetBright = 0.85; targetSize = 0.35;
        targetLineAmount = 1.0; targetElectronRate = 0.025;
        targetColor = COLOR_GOLD;
        break;
      case "speaking":
        targetRadius = 18; targetSpeed = 0.3; targetBright = 0.8; targetSize = 0.45;
        targetLineAmount = 0.75; targetElectronRate = 0;
        targetColor = COLOR_SPEAKING;
        break;
    }

    currentRadius += (targetRadius - currentRadius) * 0.025;
    currentSpeed += (targetSpeed - currentSpeed) * 0.025;
    currentBright += (targetBright - currentBright) * 0.025;
    currentSize += (targetSize - currentSize) * 0.025;
    lineAmount += (targetLineAmount - lineAmount) * 0.025;
    electronSpawnRate += (targetElectronRate - electronSpawnRate) * 0.025;

    // Transition pulse & spin acceleration
    if (state !== lastState) {
      transitionEnergy = 1.2;
      lastState = state;
    }
    transitionEnergy *= 0.98;
    if (transitionEnergy > 0.04) {
      spinX += transitionEnergy * 0.014 * Math.sin(t * 1.8);
      spinY += transitionEnergy * 0.018;
      spinZ += transitionEnergy * 0.01 * Math.cos(t * 1.4);
    }

    // Audio frequency processing
    bass = 0; mid = 0;
    if (analyser) {
      analyser.getByteFrequencyData(freqData);
      let bSum = 0, mSum = 0;
      for (let i = 0; i < 8; i++) bSum += freqData[i];
      for (let i = 8; i < 24; i++) mSum += freqData[i];
      bass = bSum / (8 * 255);
      mid = mSum / (16 * 255);
    }

    // Z-depth breathing
    let zTarget = Math.sin(t * 0.15) * 8;
    if (state === "thinking") zTarget = Math.sin(t * 0.35) * 16 + Math.sin(t * 0.9) * 6;
    else if (state === "speaking") zTarget = Math.sin(t * 0.18) * 7 - bass * 12;
    cloudZVel += (zTarget - cloudZ) * 0.01;
    cloudZVel *= 0.93;
    cloudZ += cloudZVel;

    coreGroup.position.z = cloudZ;
    points.rotation.x = spinX; points.rotation.y = spinY; points.rotation.z = spinZ;
    lines.rotation.x = spinX; lines.rotation.y = spinY; lines.rotation.z = spinZ;
    electrons.rotation.x = spinX; electrons.rotation.y = spinY; electrons.rotation.z = spinZ;

    // ── Update 3D Gyroscope Rings ──
    const ringSpeedMultiplier = state === "thinking" ? 2.5 : state === "listening" ? 1.6 : 1.0;
    const audioExpansion = 1 + bass * 0.35;

    // Inner ring rotation on tilted axis
    innerRing.rotation.z += 0.008 * ringSpeedMultiplier;
    innerRing.rotation.x = Math.sin(t * 0.4) * 0.25;
    innerRing.scale.set(audioExpansion, audioExpansion, audioExpansion);

    // Mid tick ring counter-rotation
    midTickRing.rotation.z -= 0.004 * ringSpeedMultiplier;
    midTickRing.rotation.y = Math.cos(t * 0.3) * 0.2;
    midTickRing.scale.set(1 + mid * 0.25, 1 + mid * 0.25, 1);

    // Outer ring gimbal tumble
    outerRing.rotation.z += 0.003 * ringSpeedMultiplier;
    outerRing.rotation.x = Math.sin(t * 0.25) * 0.45;
    outerRing.rotation.y = Math.cos(t * 0.35) * 0.45;
    outerRing.scale.set(audioExpansion * 0.95, audioExpansion * 0.95, 1);

    // Horizon ring slow yaw
    horizonRing.rotation.z -= 0.0015 * ringSpeedMultiplier;

    frameCount++;

    // ── Update Particles ──
    const p = geo.getAttribute("position") as THREE.BufferAttribute;
    const a = p.array as Float32Array;

    const t1 = t * 0.05;
    const t2 = t * 0.06;
    const t3 = t * 0.055;

    for (let i = 0; i < N; i++) {
      const i3 = i * 3;
      let x = a[i3], y = a[i3 + 1], z = a[i3 + 2];
      const px = phase[i];

      vel[i3] += Math.sin(t1 + px + y * 0.08) * 0.0016 * currentSpeed;
      vel[i3 + 1] += Math.cos(t2 + px * 1.3 + z * 0.08) * 0.0016 * currentSpeed;
      vel[i3 + 2] += Math.sin(t3 + px * 0.8 + x * 0.08) * 0.0016 * currentSpeed;

      const dist = Math.sqrt(x * x + y * y + z * z) || 0.01;
      const pull = Math.max(0, dist - currentRadius) * 0.0022 + 0.0003;
      vel[i3] -= (x / dist) * pull;
      vel[i3 + 1] -= (y / dist) * pull;
      vel[i3 + 2] -= (z / dist) * pull;

      if (bass > 0.05) {
        const bp = bass * 0.025;
        vel[i3] += (x / dist) * bp;
        vel[i3 + 1] += (y / dist) * bp;
        vel[i3 + 2] += (z / dist) * bp;
      }
      if (state === "speaking" && mid > 0.1) {
        const pulse = Math.sin(t * 8 + px);
        const mp = mid * 0.014 * pulse;
        vel[i3] += (x / dist) * mp;
        vel[i3 + 1] += (y / dist) * mp;
      }

      vel[i3] *= 0.992; vel[i3 + 1] *= 0.992; vel[i3 + 2] *= 0.992;
      a[i3] += vel[i3]; a[i3 + 1] += vel[i3 + 1]; a[i3 + 2] += vel[i3 + 2];
    }
    p.needsUpdate = true;

    // ── Update Connection Lines (evaluate every 2nd frame for 50% CPU saving) ──
    if (lineAmount > 0.01) {
      if (frameCount % 2 === 0) {
        const lp = lineGeo.getAttribute("position") as THREE.BufferAttribute;
        const la = lp.array as Float32Array;
        let lineCount = 0;
        const maxDist = lineDistance * (1 + bass * 0.5);
        const maxDistSq = maxDist * maxDist;
        const step = 2;

        for (let i = 0; i < N && lineCount < MAX_LINES; i += step) {
          const i3 = i * 3;
          const x1 = a[i3], y1 = a[i3 + 1], z1 = a[i3 + 2];
          for (let j = i + step; j < N && lineCount < MAX_LINES; j += step) {
            const j3 = j * 3;
            const dx = a[j3] - x1, dy = a[j3 + 1] - y1, dz = a[j3 + 2] - z1;
            if (dx * dx + dy * dy + dz * dz < maxDistSq) {
              const idx = lineCount * 6;
              la[idx] = x1; la[idx+1] = y1; la[idx+2] = z1;
              la[idx+3] = a[j3]; la[idx+4] = a[j3+1]; la[idx+5] = a[j3+2];
              lineCount++;
            }
          }
        }
        lineGeo.setDrawRange(0, lineCount * 2);
        lp.needsUpdate = true;

        activeConnections = [];
        for (let c = 0; c < Math.min(lineCount, 500); c++) {
          const ci = c * 6;
          activeConnections.push({
            x1: la[ci], y1: la[ci+1], z1: la[ci+2],
            x2: la[ci+3], y2: la[ci+4], z2: la[ci+5],
          });
        }
      }
      lineMat.opacity = lineAmount * 0.15;
    } else {
      lineGeo.setDrawRange(0, 0);
      activeConnections = [];
    }

    // ── Update Electrons ──
    if (activeConnections.length > 0 && electronSpawnRate > 0.005) {
      if (activeElectrons.length < 4 && (t - lastElectronSpawn) > 0.7) {
        const conn = activeConnections[Math.floor(Math.random() * activeConnections.length)];
        activeElectrons.push({
          sx: conn.x1, sy: conn.y1, sz: conn.z1,
          ex: conn.x2, ey: conn.y2, ez: conn.z2,
          t: 0,
          speed: 0.004 + Math.random() * 0.005,
        });
        lastElectronSpawn = t;
      }
    }

    const ep = electronGeo.getAttribute("position") as THREE.BufferAttribute;
    const ea = ep.array as Float32Array;
    let aliveCount = 0;

    for (let e = activeElectrons.length - 1; e >= 0; e--) {
      const el = activeElectrons[e];
      el.t += el.speed;
      if (el.t >= 1) {
        activeElectrons.splice(e, 1);
        continue;
      }
      const ei = aliveCount * 3;
      ea[ei] = el.sx + (el.ex - el.sx) * el.t;
      ea[ei + 1] = el.sy + (el.ey - el.sy) * el.t;
      ea[ei + 2] = el.sz + (el.ez - el.sz) * el.t;
      aliveCount++;
    }

    electronGeo.setDrawRange(0, aliveCount);
    ep.needsUpdate = true;

    // ── Color Lerp & Visual Glow ──
    mat.color.lerp(targetColor, 0.04);
    lineMat.color.lerp(targetColor, 0.04);
    innerRingMat.color.lerp(targetColor, 0.04);
    midTickMat.color.lerp(targetColor, 0.04);
    outerRingMat.color.lerp(targetColor, 0.04);
    horizonMat.color.lerp(targetColor, 0.04);

    mat.opacity = currentBright + bass * 0.12;
    mat.size = currentSize + bass * 0.08;

    // Gentle camera orbit
    camera.position.x = Math.sin(t * 0.02) * 4;
    camera.position.y = Math.cos(t * 0.025) * 3;
    camera.lookAt(0, 0, cloudZ * 0.15);

    renderer.render(scene, camera);
  }

  function onResize() {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  }

  window.addEventListener("resize", onResize);
  animate();

  return {
    setState(s: OrbState) {
      state = s;
    },
    setAnalyser(a: AnalyserNode | null) {
      analyser = a;
      if (a) freqData = new Uint8Array(a.frequencyBinCount);
    },
    pause() {
      paused = true;
    },
    resume() {
      if (paused && !destroyed) {
        paused = false;
        requestAnimationFrame(animate);
      }
    },
    destroy() {
      destroyed = true;
      window.removeEventListener("resize", onResize);
      renderer.dispose();
    },
  };
}
