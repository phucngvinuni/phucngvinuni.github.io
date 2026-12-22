/* Home page scene. A person moves through a room while Wi-Fi bounces off them.
   The strip under the room is computed live from the same geometry: the direct path, one reflection per wall
   and piece of furniture, and one path per body joint, for each subcarrier.
   It is a simulation for explanation. No recorded data or trained model is loaded.
   Build: see README.md in this folder. */
import * as THREE from "three";
import { shared, toon } from "./toon.js";
import { buildCharacter, animate, EDGES } from "./character.js";
import { buildRooms } from "./rooms.js";

const { sin, cos, sqrt, max, min, hypot, PI, round, floor } = Math;
const TAU = PI * 2;
const $ = (s) => document.querySelector(s);

function start() {
  const figure = $("#room");
  const canvas = $("#room-canvas");
  const strip = $("#csi-canvas");
  if (!figure || !canvas || !strip) return;
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "low-power" });
  } catch (err) {
    figure.classList.add("still");
    return;
  }
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const playButton = $("#room-play");
  const viewButton = $("#room-view");

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(22, 1, 1, 60);
  const rooms = buildRooms();
  const hero = buildCharacter();
  for (const r of Object.values(rooms)) {
    r.group.visible = false;
    scene.add(r.group);
  }
  scene.add(hero.root);
  const shadow = new THREE.Mesh(new THREE.CircleGeometry(0.24, 32), toon("#3a2c44", { transparent: true, alpha: 0.26, flat: 1, depthWrite: false }));
  shadow.rotation.x = -PI / 2;
  shadow.scale.set(1, 0.86, 1);
  scene.add(shadow);

  /* The estimated skeleton, drawn over everything the wave has reached. */
  const boneMaterial = new THREE.MeshBasicMaterial({ color: "#fff3dc", depthTest: false, transparent: true });
  const jointMaterial = new THREE.MeshBasicMaterial({ color: "#ff9a52", depthTest: false, transparent: true });
  const bones = EDGES.map(() => {
    const m = new THREE.Mesh(new THREE.CylinderGeometry(0.011, 0.011, 1, 8), boneMaterial);
    m.renderOrder = 10;
    scene.add(m);
    return m;
  });
  const dots = Array.from({ length: 17 }, () => {
    const m = new THREE.Mesh(new THREE.SphereGeometry(0.026, 14, 10), jointMaterial);
    m.renderOrder = 11;
    scene.add(m);
    return m;
  });
  const pulses = Array.from({ length: 5 }, () => {
    const m = new THREE.Mesh(new THREE.SphereGeometry(0.021, 12, 10), new THREE.MeshBasicMaterial({ color: "#ff8a4c" }));
    scene.add(m);
    return m;
  });

  let room = rooms.lab;
  let motion = "walk";
  let playing = !reduced.matches;
  let visible = false;
  let raf = 0;
  let last = 0;
  let clock = 0;
  let phase = 0.9;
  let along = -0.55;
  let yaw = 0.5;
  let pitch = 0.4;
  let sensing = false;
  let reach = 0;
  let toured = reduced.matches;
  let blink = 2.4;
  let drag = null;
  const FAR = 7;

  const spot = (s) => {
    const [a, b] = room.path;
    return { x: room.centre[0] + a * cos(s), z: room.centre[1] + b * sin(s), turn: Math.atan2(-a * sin(s), b * cos(s)) };
  };
  function placeHero(ph, s) {
    const at = spot(s);
    animate(hero.rig, motion, ph);
    hero.root.position.set(at.x, 0, at.z);
    hero.root.rotation.y = motion === "walk" ? at.turn : yaw * 0.7;
    return at;
  }

  /* ---------- camera ---------- */
  const right = new THREE.Vector3();
  const up = new THREE.Vector3();
  const corner = new THREE.Vector3();
  const look = new THREE.Vector3();
  let distance = 12;
  function aim() {
    const dir = new THREE.Vector3(sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch));
    look.set(0, 0.8, 0);
    for (let k = 0; k < 5; k++) {
      camera.position.copy(look).addScaledVector(dir, distance);
      camera.lookAt(look);
      camera.updateMatrixWorld(true);
      let x0 = 9;
      let x1 = -9;
      let y0 = 9;
      let y1 = -9;
      for (const sx of [-1, 1])
        for (const sz of [-1, 1])
          for (const y of [-0.17, room.h]) {
            corner.set(sx * (room.w / 2 + 0.1), y, sz * (room.d / 2 + 0.1)).project(camera);
            x0 = min(x0, corner.x);
            x1 = max(x1, corner.x);
            y0 = min(y0, corner.y);
            y1 = max(y1, corner.y);
          }
      const half = Math.tan((camera.fov * PI) / 360) * distance;
      right.setFromMatrixColumn(camera.matrixWorld, 0);
      up.setFromMatrixColumn(camera.matrixWorld, 1);
      look.addScaledVector(right, ((x0 + x1) / 2) * half * camera.aspect).addScaledVector(up, ((y0 + y1) / 2) * half);
      distance *= max((x1 - x0) / 2, (y1 - y0) / 2) / 0.985;
    }
    for (const w of room.walls) {
      const n = w.userData.normal;
      const dx = camera.position.x + (n.x * room.w) / 2;
      const dz = camera.position.z + (n.z * room.d) / 2;
      w.visible = dx * n.x + dz * n.z > 0;
    }
  }

  /* ---------- channel ---------- */
  const SUB = 56;
  const COLS = 420;
  const FREQ = 5.25e9;
  const BAND = 80e6;
  const C = 2.998e8;
  const STEP = 1 / 60;
  const STOPS = [
    [0, 22, 20, 66],
    [0.28, 70, 34, 118],
    [0.52, 178, 48, 108],
    [0.72, 226, 92, 58],
    [0.88, 248, 170, 72],
    [1, 255, 238, 196],
  ];
  const LUT = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let k = 0;
    while (k < STOPS.length - 2 && t > STOPS[k + 1][0]) k++;
    const u = (t - STOPS[k][0]) / (STOPS[k + 1][0] - STOPS[k][0]);
    for (let c = 0; c < 3; c++) LUT[i * 3 + c] = STOPS[k][c + 1] + (STOPS[k + 1][c + 1] - STOPS[k][c + 1]) * u;
  }
  const SCATTER = [0.34, 0.16, 0.16, 0.16, 0.16, 0.16, 0.16, 0.34, 0.34, 0.16, 0.2, 0.16, 0.16, 0.16, 0.16, 0.16, 0.16];
  const sctx = strip.getContext("2d");
  const image = sctx.createImageData(COLS, SUB);
  const buffer = document.createElement("canvas");
  buffer.width = COLS;
  buffer.height = SUB;
  const bctx = buffer.getContext("2d");
  let head = 0;
  let gain = [0, 1];
  let still = [];
  const dist3 = (a, b) => hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  function staticPaths() {
    const { tx, rx, w, d, h } = room;
    const out = [[dist3(tx, rx), 1 / dist3(tx, rx)]];
    for (const m of [
      [-w - tx[0], tx[1], tx[2]],
      [w - tx[0], tx[1], tx[2]],
      [tx[0], tx[1], -d - tx[2]],
      [tx[0], tx[1], d - tx[2]],
      [tx[0], -tx[1], tx[2]],
      [tx[0], 2 * h - tx[1], tx[2]],
    ])
      out.push([dist3(m, rx), 0.55 / dist3(m, rx)]);
    for (const [x, y, z, size] of room.reflectors) {
      const a = dist3(tx, [x, y, z]);
      const b = dist3(rx, [x, y, z]);
      out.push([a + b, (0.5 * size) / (a * b)]);
    }
    still = Array.from({ length: SUB }, (_, k) => {
      const f = FREQ + (k / (SUB - 1) - 0.5) * BAND;
      let re = 0;
      let im = 0;
      for (const [l, g] of out) {
        re += g * cos((-TAU * f * l) / C);
        im += g * sin((-TAU * f * l) / C);
      }
      return [re, im, f];
    });
  }
  function channel(p) {
    const paths = p.map((v, i) => {
      const a = dist3(room.tx, v);
      const b = dist3(room.rx, v);
      return [a + b, SCATTER[i] / (a * b)];
    });
    return still.map(([r, m, f]) => {
      let re = r;
      let im = m;
      for (const [l, g] of paths) {
        re += g * cos((-TAU * f * l) / C);
        im += g * sin((-TAU * f * l) / C);
      }
      return hypot(re, im);
    });
  }
  const blend = (a, b, t) => a.map((v, i) => [v[0] + (b[i][0] - v[0]) * t, v[1] + (b[i][1] - v[1]) * t, v[2] + (b[i][2] - v[2]) * t]);
  function putColumn(x, amp) {
    const span = gain[1] - gain[0] || 1;
    for (let k = 0; k < SUB; k++) {
      const v = max(0, min(255, round((255 * (amp[k] - gain[0])) / span)));
      const o = (k * COLS + x) * 4;
      image.data[o] = LUT[v * 3];
      image.data[o + 1] = LUT[v * 3 + 1];
      image.data[o + 2] = LUT[v * 3 + 2];
      image.data[o + 3] = 255;
    }
  }
  function advance(s, dt) {
    if (motion === "walk") {
      const [a, b] = room.path;
      s.phase += dt * 4.3;
      s.along += (dt * 0.6) / hypot(a * sin(s.along), b * cos(s.along));
    } else s.phase += dt * (motion === "wave" ? 2.3 : 2.6);
  }
  const poseAt = (s) => {
    placeHero(s.phase, s.along);
    return hero.pose();
  };
  /* Fill the strip with the seconds just before now, so a paused page still shows a signal. */
  function prefill() {
    staticPaths();
    const s = { phase, along };
    const cols = [];
    let prev = poseAt(s);
    for (let i = 0; i < COLS; i += 2) {
      advance(s, -STEP);
      const next = poseAt(s);
      cols.push(channel(prev), channel(blend(prev, next, 0.5)));
      prev = next;
    }
    const all = cols.flat().sort((a, b) => a - b);
    gain = [all[floor(all.length * 0.02)], all[floor(all.length * 0.985)]];
    cols.reverse().forEach((c, x) => putColumn(x, c));
    head = 0;
    lastPose = poseAt({ phase, along });
  }
  let lastPose = null;
  function drawStrip() {
    bctx.putImageData(image, 0, 0);
    const w = strip.width;
    const h = strip.height;
    const cut = round(((COLS - head) / COLS) * w);
    sctx.drawImage(buffer, head, 0, COLS - head, SUB, 0, 0, cut, h);
    if (head) sctx.drawImage(buffer, 0, 0, head, SUB, cut, 0, w - cut, h);
  }

  /* ---------- drawing ---------- */
  const a3 = new THREE.Vector3();
  const b3 = new THREE.Vector3();
  const Y = new THREE.Vector3(0, 1, 0);
  function draw() {
    if (!canvas.width) return;
    const at = placeHero(phase, along);
    const p = hero.pose();
    shadow.position.set(at.x, 0.022, at.z);
    shared.uReach.value = reach;
    shared.uTime.value = clock;
    const seen = p.map((v) => dist3(v, room.tx) < reach);
    dots.forEach((m, i) => {
      m.visible = seen[i] && i !== 9;
      m.position.set(...p[i]);
    });
    bones.forEach((m, i) => {
      const [a, b] = EDGES[i];
      m.visible = seen[a] && seen[b];
      a3.set(...p[a]);
      b3.set(...p[b]);
      m.position.copy(a3).add(b3).multiplyScalar(0.5);
      b3.sub(a3);
      m.scale.set(1, max(0.001, b3.length()), 1);
      m.quaternion.setFromUnitVectors(Y, b3.normalize());
    });
    [10, 13, 16, 3, 7].forEach((j, n) => {
      const l1 = dist3(room.tx, p[j]);
      const l2 = dist3(p[j], room.rx);
      const s = ((clock * 0.36 + n * 0.2) % 1) * (l1 + l2);
      const [from, to, u] = s < l1 ? [room.tx, p[j], s / l1] : [p[j], room.rx, (s - l1) / l2];
      pulses[n].position.set(from[0] + (to[0] - from[0]) * u, from[1] + (to[1] - from[1]) * u, from[2] + (to[2] - from[2]) * u);
    });
    aim();
    renderer.render(scene, camera);
    drawStrip();
  }

  function setRoom(name) {
    room = rooms[name];
    for (const r of Object.values(rooms)) r.group.visible = r === room;
    shared.uSource.value.set(...room.tx);
    shared.uLight.value.set(...room.light).normalize();
    shared.uShade.value.set(room.shade);
    shared.uTint.value.set(room.tint);
    distance = 12;
  }
  function setSensing(on, instant) {
    sensing = on;
    viewButton.setAttribute("aria-pressed", String(on));
    if (instant) reach = on ? FAR + 1 : 0;
  }

  let debt = 0;
  function tick(now) {
    raf = requestAnimationFrame(tick);
    const dt = min(0.06, (now - last) / 1000);
    if (dt < 0.015) return;
    last = now;
    clock += dt;
    debt += dt;
    const s = { phase, along };
    while (debt >= STEP) {
      advance(s, STEP);
      const next = poseAt(s);
      for (const u of [0.5, 1]) {
        putColumn(head, channel(blend(lastPose, next, u)));
        head = (head + 1) % COLS;
      }
      lastPose = next;
      debt -= STEP;
    }
    phase = s.phase;
    along = s.along;
    if (sensing && reach <= FAR) reach += dt * 2.7;
    else if (!sensing && reach > 0) reach = max(0, min(reach, FAR) - dt * 5.4);
    blink -= dt;
    hero.setMood(blink < 0.11 ? "blink" : motion === "wave" ? "happy" : "calm");
    if (blink < 0) blink = 2.2 + ((clock * 7.3) % 2.4);
    if (!toured && clock > 1.6) {
      toured = true;
      setSensing(true);
      setTimeout(() => tourOpen && setSensing(false), 6200);
    }
    draw();
  }
  let tourOpen = true;
  function sync() {
    cancelAnimationFrame(raf);
    playButton.textContent = playing ? "Pause" : "Play";
    if (playing && visible && !document.hidden) {
      last = performance.now();
      raf = requestAnimationFrame(tick);
    }
  }
  function resize() {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (!w || !h) return;
    const ratio = min(2, devicePixelRatio || 1);
    renderer.setPixelRatio(ratio);
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    strip.width = round(strip.clientWidth * ratio);
    strip.height = round(strip.clientHeight * ratio);
    draw();
  }

  const group = (selector, act) => {
    const el = $(selector);
    el.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      for (const x of el.querySelectorAll("button")) x.setAttribute("aria-pressed", String(x === b));
      act(b.dataset.value);
      prefill();
      draw();
    });
  };
  group("#room-choice", setRoom);
  group("#motion-choice", (v) => {
    motion = v;
    phase = v === "walk" ? 0.9 : v === "wave" ? 0.4 : 3.2;
    hero.setMood(v === "wave" ? "happy" : "calm");
  });
  viewButton.addEventListener("click", () => {
    tourOpen = false;
    toured = true;
    setSensing(!sensing, !playing);
    if (!playing) draw();
  });
  playButton.addEventListener("click", () => {
    playing = !playing;
    if (playing) toured = toured && !reduced.matches;
    sync();
  });

  const clampPitch = (v) => max(0.12, min(1.15, v));
  canvas.addEventListener("pointerdown", (e) => {
    if (!e.isPrimary || e.button !== 0) return;
    canvas.setPointerCapture(e.pointerId);
    drag = { x: e.clientX, y: e.clientY, yaw, pitch };
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag || !canvas.hasPointerCapture(e.pointerId)) return;
    yaw = drag.yaw - (e.clientX - drag.x) * 0.0075;
    if (e.pointerType === "mouse") pitch = clampPitch(drag.pitch + (e.clientY - drag.y) * 0.005);
    if (!playing) draw();
  });
  canvas.addEventListener("lostpointercapture", () => (drag = null));
  canvas.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") yaw += 0.12;
    else if (e.key === "ArrowRight") yaw -= 0.12;
    else if (e.key === "ArrowUp") pitch = clampPitch(pitch + 0.08);
    else if (e.key === "ArrowDown") pitch = clampPitch(pitch - 0.08);
    else return;
    e.preventDefault();
    draw();
  });
  canvas.addEventListener("webglcontextlost", (e) => {
    e.preventDefault();
    cancelAnimationFrame(raf);
    figure.classList.add("still");
  });

  setRoom("lab");
  prefill();
  new ResizeObserver(resize).observe(canvas);
  new IntersectionObserver((entries) => {
    visible = entries[entries.length - 1].isIntersecting;
    sync();
  }).observe(canvas);
  document.addEventListener("visibilitychange", sync);
  reduced.addEventListener("change", () => {
    playing = !reduced.matches;
    sync();
  });
  figure.classList.add("ready");
}
start();
