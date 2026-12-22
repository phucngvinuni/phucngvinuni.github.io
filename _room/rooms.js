/* Three little dioramas, each at its own hour of the day. Units are roughly metres. */
import * as THREE from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { toon, ink, canvasTexture } from "./toon.js";

const { sin, cos, PI, random, floor } = Math;
const LINE = 0.009;

/* Flat, two-tone cumulus, the way a background painter would block it in. */
function cloud(c, x, y, s, light, shade) {
  const puffs = [
    [-1.5, 0, 0.62],
    [-0.85, -0.42, 0.78],
    [0, -0.75, 1],
    [0.8, -0.36, 0.82],
    [1.5, 0, 0.6],
    [0.2, -0.1, 0.9],
    [-0.6, 0, 0.7],
  ];
  for (const [dy, color] of [
    [0, shade],
    [-0.17, light],
  ]) {
    c.fillStyle = color;
    c.beginPath();
    for (const [px, py, r] of puffs) {
      c.moveTo(x + px * s + r * s, y + (py + dy) * s);
      c.arc(x + px * s, y + (py + dy) * s, r * s * (dy ? 0.9 : 1), 0, 7);
    }
    c.fill();
  }
}
function sky(hour) {
  return canvasTexture(768, 512, (c, w, h) => {
    const g = c.createLinearGradient(0, 0, 0, h);
    const stops = {
      day: ["#3f8fd2", "#7cc1ea", "#d8f0f4"],
      dusk: ["#4b4a8c", "#d9728a", "#ffc58a"],
      night: ["#141b45", "#27356f", "#4d5c9c"],
    }[hour];
    stops.forEach((s, i) => g.addColorStop(i / 2, s));
    c.fillStyle = g;
    c.fillRect(0, 0, w, h);
    if (hour === "night") {
      for (let i = 0; i < 90; i++) {
        c.fillStyle = `rgba(255,248,225,${0.35 + (0.65 * ((i * 37) % 10)) / 10})`;
        c.beginPath();
        c.arc((i * 197) % w, (i * 131) % (h * 0.8), i % 9 ? 1.6 : 3.2, 0, 7);
        c.fill();
      }
      c.fillStyle = "#fff3cf";
      c.beginPath();
      c.arc(560, 130, 50, 0, 7);
      c.fill();
      cloud(c, 210, 450, 70, "#44539a", "#36447f");
      cloud(c, 620, 500, 90, "#44539a", "#36447f");
    } else if (hour === "dusk") {
      c.fillStyle = "#fff0c9";
      c.beginPath();
      c.arc(210, 380, 62, 0, 7);
      c.fill();
      cloud(c, 560, 330, 88, "#ffd0b0", "#c8688c");
      cloud(c, 140, 520, 96, "#ffb491", "#a85a86");
    } else {
      cloud(c, 520, 340, 112, "#ffffff", "#bcd9ee");
      cloud(c, 130, 470, 88, "#ffffff", "#bcd9ee");
      c.fillStyle = "#6fae7c";
      c.beginPath();
      c.moveTo(0, h);
      for (let x = 0; x <= w; x += 32) c.lineTo(x, h - 46 - 20 * sin(x * 0.013) - 10 * sin(x * 0.041));
      c.lineTo(w, h);
      c.fill();
    }
  });
}
function planks(a, b, line) {
  return canvasTexture(1024, 1024, (c, w, h) => {
    c.fillStyle = a;
    c.fillRect(0, 0, w, h);
    const n = 9;
    for (let i = 0; i < n; i++) {
      c.fillStyle = i % 2 ? b : a;
      c.fillRect(0, (i * h) / n, w, h / n);
      c.fillStyle = line;
      c.fillRect(0, (i * h) / n, w, 3);
      for (let k = 0; k < 2; k++) c.fillRect(((i * 383 + k * 517) % 1000) + 12, (i * h) / n, 3, h / n);
    }
  });
}
function tiles(a, b) {
  return canvasTexture(1024, 512, (c, w, h) => {
    for (let i = 0; i < 16; i++)
      for (let j = 0; j < 8; j++) {
        c.fillStyle = (i + j) % 2 ? a : b;
        c.fillRect(i * 64, j * 64, 64, 64);
      }
  });
}

function kit(group) {
  const put = (geometry, color, x, y, z, o = {}) => {
    const m = ink(geometry, color.isMaterial ? color : toon(color, o), o.line ?? LINE);
    m.position.set(x, y, z);
    if (o.ry) m.rotation.y = o.ry;
    if (o.rx) m.rotation.x = o.rx;
    if (o.rz) m.rotation.z = o.rz;
    group.add(m);
    return m;
  };
  const box = (w, h, d, color, x, y, z, o = {}) =>
    put(new RoundedBoxGeometry(w, h, d, 3, Math.min(o.r ?? 0.025, w / 2.01, h / 2.01, d / 2.01)), color, x, y + h / 2, z, o);
  const card = (w, h, map, x, y, z, o = {}) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), toon("#ffffff", { map, flat: 1, transparent: !!o.transparent, alpha: o.alpha }));
    m.position.set(x, y, z);
    if (o.ry) m.rotation.y = o.ry;
    if (o.rx) m.rotation.x = o.rx;
    if (o.rz) m.rotation.z = o.rz;
    group.add(m);
    return m;
  };
  const cyl = (r0, r1, h, color, x, y, z, o = {}) => put(new THREE.CylinderGeometry(r0, r1, h, 24), color, x, y + h / 2, z, o);
  const ball = (r, color, x, y, z, o = {}) => {
    const g = new THREE.SphereGeometry(r, 20, 16);
    if (o.scale) g.scale(...o.scale);
    return put(g, color, x, y, z, o);
  };
  return { put, box, card, cyl, ball };
}

function shellOf(group, w, d, h, floorMap, wall, skirting, slab) {
  const t = 0.09;
  const { box, card } = kit(group);
  box(w + t * 2, 0.16, d + t * 2, slab, 0, -0.162, 0, { r: 0.03, line: 0.013 });
  const f = card(w, d, floorMap, 0, 0.001, 0, { rx: -PI / 2 });
  f.name = "floor";
  const walls = [];
  const wallBox = (bw, bd, x, z, nx, nz) => {
    const g = new THREE.Group();
    const k = kit(g);
    k.box(bw, h, bd, wall, x, 0, z, { r: 0.012, line: 0.013 });
    const inset = 0.012;
    k.box(nx ? 0.03 : bw - t * 2, 0.1, nz ? 0.03 : bd - t * 2, skirting, x + nx * (t / 2 + inset), 0, z + nz * (t / 2 + inset), {
      r: 0.008,
      line: 0,
    });
    g.userData.normal = new THREE.Vector3(nx, 0, nz);
    group.add(g);
    walls.push(g);
    return { g, k };
  };
  const back = wallBox(w + t * 2, t, 0, -d / 2 - t / 2, 0, 1);
  const left = wallBox(t, d + t * 2, -w / 2 - t / 2, 0, 1, 0);
  const right = wallBox(t, d + t * 2, w / 2 + t / 2, 0, -1, 0);
  const front = wallBox(w + t * 2, t, 0, d / 2 + t / 2, 0, -1);
  return { walls, back, left, right, front, bz: -d / 2, lx: -w / 2, rx: w / 2 };
}

function windowOn(k, map, x, y, z, w, h, frame, ry = 0) {
  const g = new THREE.Group();
  const q = kit(g);
  q.box(w + 0.12, h + 0.12, 0.05, frame, 0, -h / 2 - 0.06, 0, { r: 0.015 });
  q.card(w, h, map, 0, 0, 0.0265);
  q.box(0.028, h, 0.03, frame, 0, -h / 2, 0.03, { r: 0.006, line: 0.005 });
  q.box(w, 0.028, 0.03, frame, 0, h * 0.14, 0.03, { r: 0.006, line: 0.005 });
  q.box(w + 0.2, 0.045, 0.12, frame, 0, -h / 2 - 0.1, 0.04, { r: 0.012 });
  g.position.set(x, y, z);
  g.rotation.y = ry;
  k.add(g);
}
function plant(k, x, y, z, s = 1) {
  k.cyl(0.085 * s, 0.062 * s, 0.14 * s, "#c9694a", x, y, z);
  for (let i = 0; i < 9; i++) {
    const a = i * 2.4;
    const g = new THREE.SphereGeometry(0.1 * s, 12, 10);
    g.scale(0.42, 1.25, 0.16);
    g.translate(0, 0.12 * s, 0);
    const m = k.put(g, i % 3 ? "#5fa06a" : "#7dbb74", x, y + 0.13 * s, z, { line: 0.006 });
    m.rotation.set(0.35 + (i % 3) * 0.28, a, 0, "YXZ");
  }
}
function books(k, x, y, z, n, colors) {
  let cx = x;
  for (let i = 0; i < n; i++) {
    const w = 0.03 + ((i * 7) % 4) * 0.008;
    const h = 0.17 + ((i * 5) % 4) * 0.018;
    k.box(w, h, 0.14, colors[i % colors.length], cx + w / 2, y, z, { r: 0.005, line: 0.005 });
    cx += w + 0.003;
  }
}
/* A small router with three antennas, on a stand or on furniture. */
export function router(color) {
  const g = new THREE.Group();
  const k = kit(g);
  k.box(0.24, 0.055, 0.15, "#f7f1e4", 0, -0.055, 0, { r: 0.02 });
  for (const dx of [-0.085, 0, 0.085]) {
    const m = k.cyl(0.0085, 0.0115, 0.2, "#2d2a36", dx * 1.15, 0, -0.045, { line: 0.004 });
    m.rotation.z = -dx * 1.8;
  }
  for (const dx of [-0.06, -0.03, 0]) k.ball(0.0075, color, dx, -0.026, 0.0755, { line: 0 });
  return g;
}
function stand(k, x, z, y) {
  k.cyl(0.014, 0.014, y - 0.06, "#4a4658", x, 0.02, z, { line: 0.005 });
  k.cyl(0.11, 0.12, 0.022, "#4a4658", x, 0, z, { line: 0.006 });
}

export function buildRooms() {
  const rooms = {};

  /* Lab, noon */
  {
    const g = new THREE.Group();
    const w = 3.7;
    const d = 3.0;
    const s = shellOf(g, w, d, 2.0, planks("#e3b98a", "#dcae7d", "#b98a5c"), "#fbf3e2", "#e9dcc2", "#b9895e");
    const day = sky("day");
    const b = s.back.k;
    b.add = (m) => s.back.g.add(m);
    windowOn(b, day, -0.35, 1.28, s.bz + 0.03, 1.15, 0.78, "#fffaf0");
    const board = canvasTexture(512, 360, (c) => {
      c.fillStyle = "#fffdf7";
      c.fillRect(0, 0, 512, 360);
      c.strokeStyle = "#3b4b7c";
      c.lineWidth = 6;
      c.lineCap = "round";
      c.font = "600 46px Georgia, serif";
      c.fillStyle = "#3b4b7c";
      c.fillText("y = Hx + n", 40, 74);
      c.strokeStyle = "#d9603c";
      c.beginPath();
      for (let x = 0; x < 420; x += 4) c.lineTo(44 + x, 200 + 46 * sin(x * 0.045) * cos(x * 0.011));
      c.stroke();
      c.strokeStyle = "#3b4b7c";
      c.beginPath();
      c.arc(110, 300, 17, 0, 7);
      c.moveTo(110, 317);
      c.lineTo(110, 346);
      c.moveTo(210, 300);
      c.lineTo(300, 300);
      c.moveTo(280, 284);
      c.lineTo(300, 300);
      c.lineTo(280, 316);
      c.stroke();
      c.fillText("?", 340, 316);
    });
    b.box(0.92, 0.66, 0.03, "#c9b08a", 1.2, 1.0, s.bz + 0.02, { r: 0.01 });
    const bc = b.card(0.86, 0.6, board, 1.2, 1.33, s.bz + 0.0365);
    bc.name = "board";
    const k = kit(g);
    /* desk on the left wall */
    k.box(0.68, 0.045, 1.5, "#f0d9b5", -1.47, 0.66, -0.55);
    for (const z of [-1.22, 0.12]) for (const x of [-1.75, -1.2]) k.box(0.05, 0.66, 0.05, "#6b5748", x, 0, z, { r: 0.01 });
    const screen = canvasTexture(320, 200, (c) => {
      const cols = ["#1b1a4b", "#4b2a7c", "#b93d72", "#ee6a3c", "#fbb53c"];
      for (let x = 0; x < 40; x++)
        for (let y = 0; y < 16; y++) {
          const v = 0.5 + 0.5 * sin(x * 0.5 + 2 * sin(y * 0.5)) * cos(x * 0.13 + y * 0.3);
          c.fillStyle = cols[floor(v * 4.99)];
          c.fillRect(x * 8, y * 12.5, 8.5, 13);
        }
    });
    k.box(0.05, 0.4, 0.64, "#2d2a36", -1.62, 0.82, -0.72, { r: 0.015 });
    k.card(0.58, 0.34, screen, -1.592, 1.02, -0.72, { ry: PI / 2 });
    k.box(0.14, 0.12, 0.08, "#2d2a36", -1.63, 0.7, -0.72, { r: 0.01 });
    k.box(0.16, 0.016, 0.42, "#f7f1e4", -1.33, 0.705, -0.72, { r: 0.006, line: 0.005 });
    k.cyl(0.036, 0.032, 0.085, "#d9603c", -1.38, 0.705, -0.26);
    k.box(0.2, 0.05, 0.15, "#6a8fc0", -1.52, 0.705, 0.02, { r: 0.008, ry: 0.3 });
    k.box(0.19, 0.04, 0.14, "#f2c14e", -1.52, 0.755, 0.02, { r: 0.008, ry: -0.1 });
    /* stool */
    k.cyl(0.17, 0.17, 0.06, "#5f86b8", -0.98, 0.42, -0.72);
    k.cyl(0.022, 0.022, 0.42, "#6b5748", -0.98, 0, -0.72);
    k.cyl(0.14, 0.15, 0.025, "#6b5748", -0.98, 0, -0.72);
    /* shelf against the right end of the back wall */
    k.box(0.8, 0.045, 0.24, "#f0d9b5", 1.2, 0.62, s.bz + 0.14);
    k.box(0.8, 0.045, 0.24, "#f0d9b5", 1.2, 0.3, s.bz + 0.14);
    k.box(0.8, 0.045, 0.24, "#f0d9b5", 1.2, 0.0, s.bz + 0.14);
    for (const x of [0.82, 1.58]) k.box(0.04, 0.665, 0.24, "#d8bb90", x, 0, s.bz + 0.14);
    books(k, 0.87, 0.045, s.bz + 0.14, 13, ["#d9603c", "#5f86b8", "#f2c14e", "#f7f1e4", "#5fa06a"]);
    books(k, 0.87, 0.345, s.bz + 0.14, 7, ["#5fa06a", "#f7f1e4", "#d9603c", "#40466b"]);
    k.box(0.22, 0.16, 0.18, "#b98a5c", 1.42, 0.345, s.bz + 0.14, { r: 0.01 });
    plant(k, 0.98, 0.665, s.bz + 0.14, 0.95);
    stand(k, 1.5, 0.95, 0.98);
    const tx = [-1.5, 0.79, 0.12];
    const rx = [1.5, 1.0, 0.95];
    rooms.lab = {
      group: g,
      walls: s.walls,
      w,
      d,
      h: 2.0,
      tx,
      rx,
      path: [0.72, 0.52],
      centre: [0.22, 0.16],
      reflectors: [
        [-1.47, 0.68, -0.55, 0.9],
        [1.2, 0.35, -1.36, 0.8],
        [1.2, 1.3, -1.48, 0.7],
      ],
      light: [-0.35, 0.85, 0.7],
      shade: "#c4b6cf",
      tint: "#ffffff",
    };
    box3(rooms.lab);
  }

  /* Bedroom, dusk */
  {
    const g = new THREE.Group();
    const w = 3.2;
    const d = 2.9;
    const s = shellOf(g, w, d, 2.0, planks("#c98f7c", "#c08472", "#99614f"), "#f3cfc0", "#dfb0a6", "#8c5a54");
    const b = s.back.k;
    b.add = (m) => s.back.g.add(m);
    windowOn(b, sky("dusk"), -0.72, 1.3, s.bz + 0.03, 1.05, 0.8, "#fff2df");
    const poster = canvasTexture(300, 400, (c) => {
      c.fillStyle = "#33427a";
      c.fillRect(0, 0, 300, 400);
      c.fillStyle = "#f9b04a";
      c.beginPath();
      c.arc(150, 170, 84, 0, 7);
      c.fill();
      c.fillStyle = "#e25f45";
      c.beginPath();
      c.moveTo(0, 400);
      c.lineTo(0, 300);
      c.lineTo(90, 210);
      c.lineTo(160, 290);
      c.lineTo(220, 235);
      c.lineTo(300, 320);
      c.lineTo(300, 400);
      c.fill();
    });
    b.card(0.42, 0.56, poster, 0.75, 1.32, s.bz + 0.012);
    const k = kit(g);
    k.box(1.25, 0.2, 1.75, "#a8705c", 0.83, 0.04, -0.52, { r: 0.03 });
    k.box(1.18, 0.17, 1.68, "#fff6ea", 0.83, 0.22, -0.52, { r: 0.07 });
    k.box(1.24, 0.13, 1.12, "#5f79b5", 0.83, 0.31, -0.2, { r: 0.06 });
    k.box(1.26, 0.06, 0.26, "#e8edf7", 0.83, 0.4, -0.64, { r: 0.028 });
    k.box(0.72, 0.13, 0.34, "#fffdf6", 0.83, 0.38, -1.12, { r: 0.06 });
    k.box(1.29, 0.68, 0.08, "#94604f", 0.83, 0, -1.4, { r: 0.03 });
    k.box(0.4, 0.42, 0.36, "#b98070", -0.08, 0, -1.22, { r: 0.02 });
    k.ball(0.014, "#fff2df", -0.08, 0.28, -1.03, { line: 0 });
    k.cyl(0.075, 0.12, 0.13, toon("#ffd873", { flat: 0.8 }), -0.17, 0.62, -1.22);
    k.cyl(0.012, 0.012, 0.2, "#6b4a44", -0.17, 0.42, -1.22, { line: 0.004 });
    k.box(0.52, 0.045, 0.98, "#d9a48c", -1.3, 0.62, -0.62);
    for (const z of [-1.05, -0.2]) k.box(0.045, 0.62, 0.045, "#7c5148", -1.1, 0, z, { r: 0.01 });
    books(k, -1.5, 0.665, -0.96, 8, ["#5f79b5", "#e25f45", "#fff2df", "#f2c14e"]);
    k.box(0.26, 0.018, 0.34, "#3a3550", -1.27, 0.665, -0.45, { r: 0.006, line: 0.005 });
    const rug = new THREE.CylinderGeometry(0.66, 0.66, 0.018, 40);
    k.put(rug, "#f0b9a0", -0.38, 0.011, 0.5, { line: 0.007 });
    k.put(new THREE.CylinderGeometry(0.5, 0.5, 0.02, 40), "#fbe3cd", -0.38, 0.013, 0.5, { line: 0 });
    stand(k, 1.22, 1.05, 1.18);
    const tx = [-1.32, 0.74, -0.18];
    const rx = [1.22, 1.2, 1.05];
    rooms.bedroom = {
      group: g,
      walls: s.walls,
      w,
      d,
      h: 2.0,
      tx,
      rx,
      path: [0.5, 0.36],
      centre: [-0.38, 0.5],
      reflectors: [
        [0.83, 0.3, -0.5, 1.3],
        [-1.3, 0.6, -0.62, 0.8],
        [-0.08, 0.3, -1.22, 0.4],
      ],
      light: [-0.6, 0.7, 0.62],
      shade: "#b793b4",
      tint: "#fff0e4",
    };
    box3(rooms.bedroom);
  }

  /* School corridor, night */
  {
    const g = new THREE.Group();
    const w = 4.9;
    const d = 1.75;
    const s = shellOf(g, w, d, 2.0, tiles("#8d9bc4", "#a3b0d3"), "#c3cce4", "#8b98c0", "#55608f");
    const b = s.back.k;
    b.add = (m) => s.back.g.add(m);
    const night = sky("night");
    for (const x of [-1.62, -0.55]) windowOn(b, night, x, 1.3, s.bz + 0.03, 0.82, 0.76, "#e6ebf7");
    const k = kit(g);
    for (let i = 0; i < 4; i++) {
      const x = 0.42 + i * 0.36;
      k.box(0.35, 1.5, 0.32, i === 2 ? "#e07a4e" : "#6f83bd", x, 0.02, s.bz + 0.17, { r: 0.012 });
      for (const y of [1.3, 1.25, 1.2]) k.box(0.17, 0.014, 0.01, "#46548a", x, y, s.bz + 0.335, { r: 0.003, line: 0 });
      k.box(0.02, 0.09, 0.02, "#eef1fa", x + 0.12, 0.8, s.bz + 0.34, { r: 0.004, line: 0.003 });
    }
    k.box(0.62, 1.62, 0.05, "#d99a63", 2.1, 0, s.bz + 0.03, { r: 0.01 });
    k.box(0.3, 0.36, 0.02, toon("#ffe7a6", { flat: 1 }), 2.1, 1.05, s.bz + 0.06, { r: 0.01, line: 0.006 });
    k.ball(0.026, "#f7e2b0", 1.88, 0.78, s.bz + 0.075);
    k.box(1.15, 0.06, 0.32, "#d99a63", -1.1, 0.36, s.bz + 0.22);
    for (const x of [-1.58, -0.62]) k.box(0.06, 0.36, 0.26, "#55608f", x, 0, s.bz + 0.22, { r: 0.01 });
    k.box(0.26, 0.3, 0.16, "#d9603c", -0.85, 0.42, s.bz + 0.2, { r: 0.06 });
    stand(k, -2.2, 0.48, 1.28);
    stand(k, 2.2, 0.42, 1.28);
    const tx = [-2.2, 1.3, 0.48];
    const rx = [2.2, 1.3, 0.42];
    rooms.corridor = {
      group: g,
      walls: s.walls,
      w,
      d,
      h: 2.0,
      tx,
      rx,
      path: [1.45, 0.2],
      centre: [0, 0.3],
      reflectors: [
        [0.95, 0.77, -0.7, 1.3],
        [2.1, 0.8, -0.86, 1.0],
        [-1.1, 0.4, -0.65, 0.6],
      ],
      light: [-0.45, 0.8, 0.75],
      shade: "#9a9fd6",
      tint: "#e4e9ff",
    };
    box3(rooms.corridor);
  }
  return rooms;
}

function box3(room) {
  const a = router("#ff8a4c");
  a.position.set(...room.tx);
  const b = router("#58b07a");
  b.position.set(...room.rx);
  a.rotation.y = room.tx[0] < 0 ? 1.0 : -1.0;
  b.rotation.y = -0.7;
  room.group.add(a, b);
}
