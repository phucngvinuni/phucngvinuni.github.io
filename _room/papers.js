/* One drawing for every paper, made with the same engine as the room. Run "npm run papers", open papers.html,
   and call paper("sempose") for the painted one or paper("sempose", true) for the Wi-Fi view. */
import { Eye, Node, Painter, Shape, Vec, along, at, box, cylinder, disc, ink, pack, picture, plane, sphere, toon, torus, tube } from "./ink.js";
import { EDGES, animate } from "./character.js";
import { LUT, makeLink, limits } from "./channel.js";
import { getHero, drawHero } from "./stage.js";
import { kit, router } from "./rooms.js";
import { rooms } from "./places.js";
import { step, stroll } from "./walker.js";

const { sin, cos, PI, abs, max, min, floor, hypot } = Math;
export const WIDTH = 1200;
export const HEIGHT = 900;

/* ---------- Tools ---------- */
const place = (node, x = 0, y = 0, z = 0, rx = 0, ry = 0, rz = 0) => {
  node.position.set(x, y, z);
  node.rotation.set(rx, ry, rz);
  return node;
};
const LINE = 0.011;
/* The parts that matter are marked as body, so that they glow in the Wi-Fi view. */
const lit = (color, o = {}) => toon(color, { body: true, ...o });
const hsl = (h, s, l) => {
  const f = (n) => {
    const k = (n + h / 30) % 12;
    return l - s * min(l, 1 - l) * max(-1, min(k - 3, 9 - k, 1));
  };
  return (
    "#" +
    [0, 8, 4]
      .map((n) =>
        Math.round(f(n) * 255)
          .toString(16)
          .padStart(2, "0")
      )
      .join("")
  );
};

/* A flat outline, given as points around the origin, with some thickness. */
function cut(outline, depth, shared = false) {
  const n = outline.length;
  const s = new Shape();
  const turned = outline.reduce((a, [x, y], i) => a + x * outline[(i + 1) % n][1] - y * outline[(i + 1) % n][0], 0);
  if (turned < 0) outline = outline.toReversed();
  const add = (x, y, z, u = 0, v = 0) => {
    s.points.push(x, y, z);
    s.uv.push(u, v);
    return s.points.length / 3 - 1;
  };
  const cx = outline.reduce((a, p) => a + p[0], 0) / n;
  const cy = outline.reduce((a, p) => a + p[1], 0) / n;
  const rims = [];
  for (const side of [1, -1]) {
    const middle = add(cx, cy, (side * depth) / 2);
    const rim = outline.map(([x, y]) => add(x, y, (side * depth) / 2));
    rims.push(rim);
    for (let i = 0; i < n; i++) {
      const [a, b] = [rim[i], rim[(i + 1) % n]];
      s.index.push(middle, ...(side > 0 ? [a, b] : [b, a]));
    }
  }
  for (let i = 0; i < n; i++) {
    const next = (i + 1) % n;
    const [p, q] = [outline[i], outline[next]];
    const [a, b, c, d] = shared
      ? [rims[0][i], rims[0][next], rims[1][next], rims[1][i]]
      : [add(...p, depth / 2), add(...q, depth / 2), add(...q, -depth / 2), add(...p, -depth / 2)];
    s.index.push(a, d, c, a, c, b);
  }
  return s.smooth();
}
/* A smooth closed outline through a few corners. */
function round(corners, steps = 8) {
  const n = corners.length;
  const out = [];
  for (let i = 0; i < n; i++) {
    const [a, b, c, d] = [-1, 0, 1, 2].map((k) => corners[(i + k + n) % n]);
    for (let j = 0; j < steps; j++) {
      const t = j / steps;
      out.push(
        [0, 1].map(
          (k) =>
            0.5 * (2 * b[k] + (c[k] - a[k]) * t + (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k]) * t * t + (3 * b[k] - a[k] - 3 * c[k] + d[k]) * t * t * t)
        )
      );
    }
  }
  return out;
}
/* A tube whose thickness changes along the way. */
function taper(curve, rows, thickness, columns) {
  const s = tube(curve, rows, 1, columns);
  for (let i = 0; i < s.points.length / 3; i++) {
    const r = thickness(floor(i / (columns + 1)) / rows) - 1;
    for (let k = 0; k < 3; k++) s.points[i * 3 + k] += s.normals[i * 3 + k] * r;
  }
  return s;
}

/* The signal of somebody walking, as a picture for the side of a box. */
function signal(room, columns, rows, start = 0) {
  const link = makeLink(room);
  const s = { phase: start, along: start };
  const list = [];
  for (let i = 0; i < columns; i++) {
    list.push(link(stroll(room, s)));
    step(room, s, 1 / 60);
  }
  const [low, high] = limits(list);
  return picture(columns, rows, (c) => {
    const image = c.createImageData(columns, rows);
    for (let x = 0; x < columns; x++)
      for (let y = 0; y < rows; y++) {
        const row = list[x];
        const v = row[floor((y / rows) * row.length)];
        const k = max(0, min(255, floor(((v - low) / (high - low)) * 255))) * 3;
        image.data.set([LUT[k], LUT[k + 1], LUT[k + 2], 255], (y * columns + x) * 4);
      }
    c.putImageData(image, 0, 0);
  });
}

/* A pose as a solid figure of sticks and balls. */
function figure(pose, thick, bone, ball) {
  const g = new Node();
  const stick = (a, b) => {
    const node = ink(cylinder(1, 1, 1, 14), toon(bone), LINE);
    const m = along(a, b, thick);
    node.local = () => m;
    /* The normals of a stretched cylinder point straight out all the same. */
    return node;
  };
  for (const [a, b] of EDGES) g.add(stick(pose[a], pose[b]));
  pose.forEach((p, i) => i !== 9 && g.add(place(ink(sphere(i === 10 ? thick * 4.2 : thick * 2.1, 18, 14), toon(ball), LINE), ...p)));
  return g;
}

/* A fish seen from the side: a body with its colors painted on, and fins cut from sheets. */
function fish({ size = 1, body, stripe = body, head = body, fin, tail = fin, belly = fin, mouth = true }) {
  const g = new Node();
  const high = (x) => 0.86 * (0.5 + 0.5 * sin(PI * min(1, max(0, (x + 0.5) * 0.8 + 0.14))));
  const trunk = sphere(0.5, 40, 30);
  /* The picture is laid on from the side. */
  for (let i = 0; i < trunk.uv.length / 2; i++) {
    trunk.uv[i * 2] = trunk.points[i * 3] + 0.5;
    trunk.uv[i * 2 + 1] = trunk.points[i * 3 + 1] + 0.5;
  }
  trunk.bend((x, y, z) => [x * 1.16, y * high(x), z * 0.44 * (0.72 + 0.28 * sin(PI * (x + 0.5)))]);
  const skin = picture(512, 512, (c) => {
    c.fillStyle = body;
    c.fillRect(0, 0, 512, 512);
    c.lineWidth = 26;
    c.strokeStyle = stripe;
    for (let i = 0; i < 6; i++) {
      c.beginPath();
      c.moveTo(20 + i * 58, 0);
      c.quadraticCurveTo(-6 + i * 58, 256, 20 + i * 58, 512);
      c.stroke();
    }
    if (head === body) return;
    c.fillStyle = head;
    c.strokeStyle = "#2a2024";
    c.lineWidth = 7;
    c.beginPath();
    c.moveTo(372, -10);
    c.quadraticCurveTo(306, 256, 372, 522);
    c.lineTo(530, 522);
    c.lineTo(530, -10);
    c.closePath();
    c.fill();
    c.stroke();
  });
  g.add(ink(trunk, lit("#ffffff", { map: skin }), LINE));
  const piece = (corners, color, x, y, z = 0, rx = 0, ry = 0, rz = 0) => {
    const outline = round(corners);
    const node = place(ink(cut(outline, 0.036), lit(color), 0), x, y, z, rx, ry, rz);
    /* The ink line comes from a second sheet inside, whose points are shared, so that it has no gaps. */
    node.add(ink(cut(outline, 0.024, true), lit(color), LINE * 1.35));
    g.add(node);
  };
  piece(
    [
      [0.28, -0.02],
      [0.1, 0.2],
      [-0.26, 0.3],
      [-0.46, 0.26],
      [-0.38, 0.06],
      [-0.4, -0.1],
      [-0.1, -0.12],
    ],
    fin,
    0.0,
    0.38
  );
  piece(
    [
      [0.16, 0.06],
      [0.06, -0.14],
      [-0.2, -0.28],
      [-0.4, -0.24],
      [-0.32, -0.04],
      [-0.34, 0.12],
    ],
    fin,
    -0.06,
    -0.34
  );
  piece(
    [
      [0.14, 0.0],
      [-0.08, 0.16],
      [-0.4, 0.34],
      [-0.33, 0.12],
      [-0.31, 0],
      [-0.33, -0.12],
      [-0.4, -0.34],
      [-0.08, -0.16],
    ],
    tail,
    -0.58,
    0
  );
  for (const s of [1, -1]) {
    piece(
      [
        [0.05, 0.05],
        [-0.12, 0.08],
        [-0.27, -0.03],
        [-0.2, -0.13],
        [-0.04, -0.06],
      ],
      belly,
      0.12,
      -0.1,
      s * 0.225,
      0,
      s * 0.5,
      0.2
    );
    piece(
      [
        [0.05, 0.05],
        [0, -0.12],
        [-0.12, -0.3],
        [-0.16, -0.1],
        [-0.08, 0.05],
      ],
      belly,
      0.24,
      -0.34,
      s * 0.07,
      s * 0.35
    );
    g.add(place(ink(sphere(0.068, 20, 16), lit("#fffdf6"), 0.008), 0.375, 0.075, s * 0.118));
    g.add(place(ink(sphere(0.04, 16, 12), toon("#2a2024", { flat: 1 }), 0), 0.398, 0.082, s * 0.157));
    if (mouth)
      g.add(
        ink(
          tube((t) => new Vec(0.575 - 0.12 * t, -0.075 - 0.035 * sin(t * 2.4), s * (0.028 + 0.06 * t)), 10, 0.0085, 6),
          toon("#2a2024", { flat: 1 }),
          0
        )
      );
  }
  g.size = size;
  return g;
}
/* The colors of the signal, from 0 to 1. */
const heat = (v) => {
  const k = floor(max(0, min(1, v)) * 255) * 3;
  return "#" + [0, 1, 2].map((i) => LUT[k + i].toString(16).padStart(2, "0")).join("");
};
/* The same picture in the colors of the signal. */
const heated = (from) =>
  picture(from.width, from.height, (c, w, h) => {
    c.drawImage(from, 0, 0);
    const image = c.getImageData(0, 0, w, h);
    const d = image.data;
    for (let i = 0; i < d.length; i += 4) {
      const k = floor(min(255, 0.36 * d[i] + 0.52 * d[i + 1] + 0.12 * d[i + 2])) * 3;
      d.set([LUT[k], LUT[k + 1], LUT[k + 2]], i);
    }
    c.putImageData(image, 0, 0);
  });

/* ---------- The drawings ---------- */
const view = (turn, height, distance, target, angle = 24) => {
  const eye = new Eye(angle, WIDTH / HEIGHT);
  const t = new Vec(...target);
  eye.look(t.clone().add(new Vec(sin(turn) * cos(height), sin(height), cos(turn) * cos(height)), distance), t);
  return eye;
};

/* Each one gives a tree, the camera and the background. What hangs from "own" keeps its colors in the Wi-Fi view. */
export const DRAWINGS = {
  /* The room stays behind, the pose travels. */
  sempose(wifi) {
    const g = new Node();
    const k = kit(g);
    const hero = getHero();
    animate(hero.rig, "wave", 0.62);
    hero.setMood("happy");
    place(hero.root, -0.72, 0, 0.1, 0, 0.3);
    k.box(1.72, 0.12, 1.62, "#b9895e", -0.8, -0.122, 0, { r: 0.03, line: LINE });
    k.box(1.6, 0.012, 1.5, "#e3b98a", -0.78, -0.006, 0.03, { r: 0.004, line: 0 });
    k.box(1.72, 1.72, 0.08, "#fbf3e2", -0.8, 0, -0.77, { r: 0.012, line: LINE });
    k.box(0.08, 1.72, 1.62, "#fbf3e2", -1.62, 0, 0, { r: 0.012, line: LINE });
    k.box(0.72, 0.6, 0.05, "#fffaf0", -0.42, 0.86, -0.72, { r: 0.01 });
    k.box(0.62, 0.5, 0.05, toon("#7cc1ea", { flat: 1 }), -0.42, 0.91, -0.71, { r: 0.004, line: 0.005 });
    k.box(0.026, 0.5, 0.06, "#fffaf0", -0.42, 0.91, -0.7, { r: 0.004, line: 0 });
    k.box(0.3, 0.42, 0.3, "#5f86b8", -1.36, 0, -0.5, { r: 0.02 });
    const r = place(router("#ff8a4c"), -1.36, 0.48, -0.5, 0, 0.8);
    r.size = 1.35;
    g.add(r);
    const pose = hero.pose();
    const own = new Node();
    const o = kit(own);
    const far = 1.8;
    own.add(
      figure(
        pose.map(([x, y, z]) => [x + far, y, z]),
        0.026,
        "#fff6e4",
        wifi ? "#ff9a52" : "#d9603c"
      )
    );
    k.put(cylinder(0.36, 0.38, 0.07, 48), "#40568f", 1.08, -0.05, 0.1, { line: LINE });
    (wifi ? [0.62, 0.86, 0.42, 0.74].map(heat) : ["#d9603c", "#f2a24a", "#7c4a9e", "#d9603c"]).forEach((color, i) =>
      o.put(box(0.13, 0.13, 0.13, 0.014), toon(color), -0.14 + i * 0.235, 0.66 + 0.06 * sin(i * 1.05), 0.5, { ry: 0.3 })
    );
    return { root: g, own, hero: true, eye: view(0.3, 0.26, 6.75, [-0.1, 0.74, 0]), back: ["#c9d6ee", "#151145"], source: [-1.36, 0.6, -0.5] };
  },

  /* Before and after, drawn to scale: the small box is 535 times smaller. */
  tinysense() {
    const g = new Node();
    const k = kit(g);
    const hero = getHero();
    animate(hero.rig, "stand", 0);
    hero.setMood("happy");
    const { L, R, head } = hero.rig;
    place(hero.root, 0.72, 0, 0.3, 0, -0.12);
    R.arm.shoulder.rotation.set(-0.62, 0, -0.12);
    R.arm.elbow.rotation.set(-0.85, 0, 0.1);
    L.arm.shoulder.rotation.set(0.25, 0, 0.62);
    L.arm.elbow.rotation.set(-0.2, 0, -1.55);
    head.rotation.set(0.1, -0.2, 0.05);
    hero.root.settle();
    const side = 1.36;
    const small = side / Math.cbrt(535);
    const [x, y, z] = [-0.62, side / 2, -0.35];
    const wall = signal(rooms.lab, 256, 128, 0.4);
    const own = new Node();
    const o = kit(own);
    k.put(box(side, side, side, 0.03), "#1a1640", x, y, z, { line: 0.014 });
    o.card(side - 0.05, side - 0.05, wall, x, y, z + side / 2 + 0.002);
    o.card(side - 0.05, side - 0.05, signal(rooms.bedroom, 256, 128, 1.1), x + side / 2 + 0.002, y, z, { ry: PI / 2 });
    o.card(side - 0.05, side - 0.05, signal(rooms.corridor, 256, 128, 0.2), x, side + 0.002, z, { rx: -PI / 2 });
    const hand = R.arm.wrist.out(0, -0.03, 0.02);
    const tiny = new Node();
    const q = kit(tiny);
    q.put(box(small, small, small, 0.012), lit("#1a1640"), 0, 0, 0, { line: 0.009 });
    q.card(small - 0.012, small - 0.012, wall, 0, 0, small / 2 + 0.001);
    q.card(small - 0.012, small - 0.012, wall, small / 2 + 0.001, 0, 0, { ry: PI / 2 });
    q.card(small - 0.012, small - 0.012, wall, 0, small / 2 + 0.001, 0, { rx: -PI / 2 });
    own.add(place(tiny, hand[0], hand[1] + small / 2 + 0.035, hand[2] + 0.02, 0, -0.35));
    return {
      root: g,
      own,
      hero: true,
      ground: [
        [x, z, 0.95],
        [0.72, 0.3, 0.28],
      ],
      eye: view(0.32, 0.2, 6.2, [-0.02, 0.7, 0]),
      back: ["#f6d9a8", "#151145"],
      source: [-1.6, 1.4, 1.4],
    };
  },

  /* Patches with a fish in them stand out and stay sharp. The rest gets few bits. */
  aquasc(wifi) {
    const g = new Node();
    const k = kit(g);
    const [N, M] = [8, 6];
    const cell = 128;
    const sea = picture(N * cell, M * cell, (c, w, h) => {
      const water = c.createLinearGradient(0, 0, 0, h);
      water.addColorStop(0, "#8fdcd6");
      water.addColorStop(0.45, "#3fa3bd");
      water.addColorStop(1, "#1f5c8c");
      c.fillStyle = water;
      c.fillRect(0, 0, w, h);
      c.fillStyle = "rgba(255,255,255,.16)";
      for (const [x, b] of [
        [120, 110],
        [360, 70],
        [600, 150],
        [880, 80],
      ]) {
        c.beginPath();
        c.moveTo(x, 0);
        c.lineTo(x + b, 0);
        c.lineTo(x + b - 190, h);
        c.lineTo(x - 260, h);
        c.fill();
      }
      c.fillStyle = "#e6cf9c";
      c.beginPath();
      c.moveTo(0, h);
      for (let x = 0; x <= w; x += 16) c.lineTo(x, h - 74 - 20 * sin(x * 0.008) - 7 * sin(x * 0.03));
      c.lineTo(w, h);
      c.fill();
      c.lineWidth = 26;
      c.lineCap = "round";
      for (const [x, color, s] of [
        [90, "#4f9a72", 1],
        [150, "#6fb87e", 0.8],
        [930, "#4f9a72", 1.15],
      ]) {
        c.strokeStyle = color;
        c.beginPath();
        c.moveTo(x, h - 60);
        c.bezierCurveTo(x - 50 * s, h - 160 * s, x + 60 * s, h - 230 * s, x, h - 330 * s);
        c.stroke();
      }
      const swim = (x, y, s, color, light) => {
        c.save();
        c.translate(x, y);
        c.scale(s, abs(s));
        c.lineWidth = 9;
        c.lineJoin = "round";
        c.strokeStyle = "#2a2024";
        const shape = (color, f) => {
          c.fillStyle = color;
          c.beginPath();
          f();
          c.closePath();
          c.fill();
          c.stroke();
        };
        shape(
          light,
          () => (
            c.moveTo(-78, 0), c.quadraticCurveTo(-120, -20, -150, -58), c.quadraticCurveTo(-136, 0, -150, 58), c.quadraticCurveTo(-120, 20, -78, 0)
          )
        );
        shape(light, () => (c.moveTo(-40, -40), c.quadraticCurveTo(-10, -92, 48, -84), c.quadraticCurveTo(30, -60, 40, -36)));
        shape(light, () => (c.moveTo(-20, 44), c.quadraticCurveTo(-30, 86, -60, 88), c.quadraticCurveTo(-2, 84, 20, 46)));
        shape(color, () => c.ellipse(0, 0, 96, 54, 0, 0, 7));
        c.fillStyle = light;
        c.beginPath();
        c.ellipse(-14, 0, 13, 50, 0, 0, 7);
        c.fill();
        c.beginPath();
        c.ellipse(28, 0, 9, 48, 0, 0, 7);
        c.fill();
        c.fillStyle = "#fffdf6";
        c.beginPath();
        c.arc(58, -10, 15, 0, 7);
        c.fill();
        c.stroke();
        c.fillStyle = "#2a2024";
        c.beginPath();
        c.arc(62, -9, 7, 0, 7);
        c.fill();
        c.restore();
      };
      swim(352, 236, 1.32, "#e0633c", "#fff0d8");
      swim(748, 424, -1.0, "#f2b544", "#fff6e0");
    });
    const keep = new Set(["1,1", "2,1", "3,1", "1,2", "2,2", "3,2", "5,2", "6,2", "5,3", "6,3"]);
    const rough = picture(N, M, (c) => {
      c.imageSmoothingQuality = "high";
      c.drawImage(sea, 0, 0, N, M);
    });
    const size = 0.36;
    const own = new Node();
    const o = kit(own);
    for (let i = 0; i < N; i++)
      for (let j = 0; j < M; j++) {
        const fine = keep.has(`${i},${j}`);
        const x = (i - (N - 1) / 2) * size;
        const y = ((M - 1) / 2 - j) * size;
        const deep = fine ? 0.46 : 0.12;
        const face = picture(fine ? cell : 16, fine ? cell : 16, (c, w, h) => {
          c.imageSmoothingEnabled = fine;
          if (fine) c.drawImage(sea, i * cell, j * cell, cell, cell, 0, 0, w, h);
          else c.drawImage(rough, i, j, 1, 1, 0, 0, w, h);
        });
        k.put(box(size - 0.012, size - 0.012, deep, 0.014, 1), fine ? lit("#fffaf0") : "#3a7f9e", x, y, deep / 2, { line: fine ? LINE : 0.006 });
        if (fine || !wifi) o.card(size - 0.034, size - 0.034, wifi ? heated(face) : face, x, y, deep + 0.0015);
      }
    return { root: g, own, eye: view(0.5, 0.3, 6.9, [0.05, 0.0, 0.15]), back: ["#d7ecdf", "#151145"], source: [-2, 1.4, 1.6] };
  },

  /* A mamba in the shape of a complex signal, with its real and imaginary parts as shadows. */
  cmambapose(wifi) {
    const g = new Node();
    const k = kit(g);
    const [from, to, turns, r] = [-1.5, 1.32, 2.75, 0.5];
    const angle = (t) => t * turns * 2 * PI + 0.35;
    const grow = (t) => r * (0.55 + 0.45 * min(1, t * 1.7));
    const coil = (t) => new Vec(from + (to - from) * t, grow(t) * sin(angle(t)), grow(t) * cos(angle(t)));
    const [low, deep] = [-0.86, -0.92];
    const sheet = (lines) =>
      picture(1024, 512, (c, w, h) => {
        c.fillStyle = "#fffdf6";
        c.fillRect(0, 0, w, h);
        c.strokeStyle = lines;
        c.lineWidth = 3;
        for (let x = 0; x <= 12; x++) c.strokeRect((x * w) / 12, -5, 0, h + 10);
        for (let y = 0; y <= 6; y++) c.strokeRect(-5, (y * h) / 6, w + 10, 0);
      });
    k.box(3.5, 1.76, 0.05, "#fffdf6", 0, low, deep - 0.03, { r: 0.01, line: LINE });
    k.card(3.46, 1.72, sheet("#d9dcec"), 0, low + 0.88, deep);
    k.box(3.5, 0.05, 1.76, "#fffdf6", 0, low - 0.05, deep + 0.85, { r: 0.01, line: LINE });
    k.card(3.46, 1.72, sheet("#efdccb"), 0, low + 0.004, deep + 0.86, { rx: -PI / 2 });
    const own = new Node();
    const o = kit(own);
    for (const [shade, color] of [
      [(p) => new Vec(p.x, p.y, deep + 0.03), wifi ? "#7f9cf0" : "#40568f"],
      [(p) => new Vec(p.x, low + 0.03, p.z), wifi ? "#ff9a52" : "#e08a4c"],
    ])
      o.put(
        tube((t) => shade(coil(t)), 160, 0.027, 8),
        toon(color, { flat: 1 }),
        0,
        0,
        0,
        { line: 0 }
      );
    k.put(cylinder(0.014, 0.014, 3.2, 12), "#8a8494", -0.02, 0, 0, { rz: PI / 2, line: 0 });
    const scales = picture(64, 1024, (c, w, h) => {
      c.fillStyle = "#5fa06a";
      c.fillRect(0, 0, w, h);
      c.fillStyle = "#3f7d55";
      for (let y = 0; y < h; y += 46) c.fillRect(0, y, w, 17);
    });
    const body = (t) => 0.024 + 0.1 * min(1, t * 2.1) - 0.018 * max(0, (t - 0.9) * 10);
    k.put(taper(coil, 260, body, 20), lit("#ffffff", { map: scales }), 0, 0, 0, { line: 0.013 });
    /* The head looks where the body goes. */
    const [end, before] = [coil(1), coil(0.985)];
    const way = end.clone().sub(before).unit();
    const head = new Node();
    const q = kit(head);
    q.put(
      sphere(0.215, 28, 20).bend((x, y, z) => [x * (1 + 0.12 * (z > 0 ? 1 - z / 0.215 : 1)), y * 0.7, z * 1.25]),
      lit("#5fa06a"),
      0,
      0,
      0.1,
      { line: 0.013 }
    );
    for (const s of [1, -1]) {
      q.put(sphere(0.068, 18, 14), lit("#fffdf6"), s * 0.12, 0.105, 0.17, { line: 0.008 });
      q.put(sphere(0.041, 14, 10), toon("#2a2024", { flat: 1 }), s * 0.133, 0.118, 0.211, { line: 0 });
    }
    const tongue = (s) => tube((t) => new Vec(s * 0.05 * max(0, t - 0.55) * 2.2, -0.03 - 0.03 * t, 0.32 + 0.2 * t), 12, 0.011, 8);
    for (const s of [1, -1]) q.put(tongue(s), lit("#d9413c", { flat: 0.6 }), 0, 0, 0, { line: 0.004 });
    place(head, end.x, end.y, end.z, 0, 0, 0);
    head.rotation.set(0, 0, 0);
    const turnY = Math.atan2(way.x, way.z);
    head.rotation.y = turnY * 0.55;
    head.rotation.x = -0.05;
    g.add(head);
    return { root: g, own, eye: view(0.5, 0.32, 8.0, [0.02, -0.13, -0.1]), back: ["#f3c9b4", "#151145"], source: [-1.6, 1.2, 1.4] };
  },

  /* Eight moments in one picture. The color says when. */
  chronosc() {
    const g = new Node();
    const k = kit(g);
    const hue = (i) => hsl((350 - i * 33.5 + 360) % 360, 0.78, i > 5 ? 0.42 : 0.55);
    k.box(12, 0.1, 9, "#3b3848", 0, -0.1, -0.6, { r: 0.03, line: 0 });
    const own = new Node();
    const o = kit(own);
    const steps = 8;
    for (let i = 0; i < steps; i++) {
      const t = i / (steps - 1);
      o.put(sphere(0.25, 36, 26), lit(hue(i)), -1.75 + 3.0 * t, 0.25, -0.75 + 1.35 * t * t + 0.1 * t, { line: LINE });
    }
    for (let i = 0; i < steps; i++) {
      const t = i / (steps - 1);
      o.put(box(0.25, 0.32, 0.32, 0.03), lit(hue(i)), 1.8 - 1.9 * t, 0.16, -1.26, { line: LINE });
    }
    k.put(cylinder(0.24, 0.24, 0.5, 40), "#6d6980", -1.35, 0.25, 0.95, { line: LINE });
    return { root: g, own, eye: view(0.12, 0.66, 7.4, [0.02, 0.05, -0.1]), back: ["#24212f", "#151145"], source: [-2, 1.2, 1.4] };
  },

  /* Body parts first, then the species. */
  fisher(wifi) {
    const own = new Node();
    const parts = wifi
      ? { body: heat(0.24), stripe: heat(0.16), head: heat(0.92), fin: heat(0.72), tail: heat(0.42), belly: heat(0.58) }
      : { body: "#5f86c4", stripe: "#40568f", head: "#e0633c", fin: "#f2c14e", tail: "#9b78c4", belly: "#5fa06a" };
    own.add(place(fish({ size: 1.72, ...parts }), 0.12, -0.06, 0, 0.03, -0.18, 0.07));
    const g = new Node();
    const k = kit(g);
    for (const [x, y, r] of [
      [1.3, 0.5, 0.085],
      [1.42, 0.78, 0.056],
      [1.33, 0.96, 0.036],
    ])
      k.put(sphere(r, 20, 16), "#ffffff", x, y, 0, { line: 0.009 });
    return { root: g, own, eye: view(0.2, 0.1, 6.2, [0, 0.02, 0]), back: ["#bfe0e6", "#151145"], source: [-1.6, 1.2, 1.4] };
  },

  /* The dial is one time slot: yellow to charge, blue to send. */
  energy(wifi) {
    const g = new Node();
    const k = kit(g);
    const [yellow, blue] = wifi ? ["#ffb43c", "#7f9cf0"] : ["#f2b52f", "#4b74c9"];
    const own = new Node();
    const o = kit(own);
    /* the power beacon */
    k.put(cylinder(0.05, 0.13, 1.25, 20), "#6b5748", -1.62, 0.62, 0, { line: LINE });
    k.put(cylinder(0.32, 0.34, 0.08, 36), "#6b5748", -1.62, 0.04, 0, { line: LINE });
    o.put(sphere(0.17, 28, 20), toon(yellow), -1.62, 1.33, 0, { line: LINE });
    /* the node */
    k.put(box(1.0, 1.0, 0.44, 0.12, 4), "#fffaf0", 0, 0.86, 0, { line: 0.013 });
    for (const x of [-0.3, 0.3]) k.put(cylinder(0.055, 0.055, 0.36, 18), "#40466b", x, 0.2, 0, { line: LINE });
    k.put(cylinder(0.024, 0.024, 0.42, 14), "#40466b", 0.28, 1.54, 0, { line: 0.009 });
    o.put(sphere(0.065, 18, 14), toon(blue), 0.28, 1.78, 0, { line: 0.009 });
    const dial = picture(512, 512, (c) => {
      c.lineWidth = 20;
      c.strokeStyle = "#2a2024";
      const cut = -PI / 2 + 2 * PI * 0.4;
      for (const [a, b, color] of [
        [-PI / 2, cut, yellow],
        [cut, PI * 1.5, blue],
      ]) {
        c.fillStyle = color;
        c.beginPath();
        c.moveTo(256, 256);
        c.arc(256, 256, 236, a, b);
        c.closePath();
        c.fill();
        c.stroke();
      }
      c.fillStyle = "#fffaf0";
      /* a flash for charging */
      c.beginPath();
      for (const [x, y] of [
        [372, 96],
        [308, 196],
        [348, 196],
        [326, 280],
        [402, 172],
        [360, 172],
      ])
        c.lineTo(x, y);
      c.closePath();
      c.lineWidth = 12;
      c.stroke();
      c.fill();
    });
    o.card(0.74, 0.74, dial, 0, 0.86, 0.2225);
    /* the access point */
    const ap = place(router("#4b74c9"), 1.62, 0.76, 0);
    ap.size = 2.7;
    g.add(ap);
    k.put(cylinder(0.05, 0.05, 0.6, 18), "#6b5748", 1.62, 0.3, 0, { line: LINE });
    k.put(cylinder(0.3, 0.32, 0.08, 36), "#6b5748", 1.62, 0.04, 0, { line: LINE });
    const arc = (x, y, r, a, b, color) =>
      o.put(
        tube((t) => new Vec(x + r * cos(a + (b - a) * t), y + r * sin(a + (b - a) * t), 0), 40, 0.034, 10),
        toon(color),
        0,
        0,
        0,
        { line: 0.009 }
      );
    for (const r of [0.36, 0.58, 0.8]) arc(-1.62, 1.33, r, -0.95, 0.42, yellow);
    for (const r of [0.34, 0.56, 0.78]) arc(0.28, 1.78, r, -1.2, 0.12, blue);
    return {
      root: g,
      own,
      ground: [
        [-1.62, 0, 0.36],
        [0, 0, 0.62],
        [1.62, 0, 0.36],
      ],
      eye: view(0.1, 0.16, 7.9, [0.04, 0.95, 0]),
      back: ["#dfe9c9", "#151145"],
      source: [-1.62, 1.33, 0],
    };
  },

  /* A cage that watches its fish, and feeds them by itself. */
  survey() {
    const g = new Node();
    const k = kit(g);
    const [w, d, h] = [3.3, 2.5, 1.35];
    /* a block of sea, open at the front */
    k.box(w, 0.1, d, "#d9c08c", 0, -h - 0.1, 0, { r: 0.02, line: LINE });
    k.box(w, h, 0.05, "#2f7ea6", 0, -h, -d / 2, { r: 0.008, line: LINE });
    k.box(0.05, h, d, "#2a7399", -w / 2, -h, 0, { r: 0.008, line: LINE });
    k.put(box(w, 0.03, d, 0.008), toon("#7fd0d8", { alpha: 0.45, flat: 1 }), 0, -0.015, 0, { line: 0 });
    /* the collar and the net */
    const R = 0.98;
    for (const y of [0.05]) k.put(torus(R, 0.075, 16, 80).turnX(PI / 2), lit("#e0633c"), 0, y, 0, { line: LINE });
    k.put(torus(R * 0.99, 0.022, 8, 80).turnX(PI / 2), "#f7f1e4", 0, 0.36, 0, { line: 0.006 });
    for (let i = 0; i < 10; i++) {
      const a = (i / 10) * 2 * PI + 0.2;
      k.put(cylinder(0.02, 0.02, 0.34, 10), "#f7f1e4", R * cos(a), 0.21, R * sin(a), { line: 0.005 });
    }
    for (let i = 0; i < 20; i++) {
      const a = (i / 20) * 2 * PI;
      k.put(cylinder(0.008, 0.008, 1.0, 6), "#cfe3ea", R * 0.98 * cos(a), -0.5, R * 0.98 * sin(a), { line: 0 });
    }
    for (const y of [-0.34, -0.67, -1.0]) k.put(torus(R * 0.98, 0.009, 6, 72).turnX(PI / 2), "#cfe3ea", 0, y, 0, { line: 0 });
    for (const [x, y, z, ry, s] of [
      [-0.3, -0.42, 0.42, 0.1, 0.62],
      [0.4, -0.86, 0.46, -0.1, 0.56],
    ])
      g.add(place(fish({ size: s, body: "#f2b544", stripe: "#f7cf7c", fin: "#e0633c", mouth: false }), x, y, z, 0, ry));
    /* the feeder and its pellets */
    k.box(0.62, 0.05, 0.44, "#b9895e", -0.1, 0.1, -R - 0.1, { r: 0.01, line: 0.008 });
    k.box(0.4, 0.46, 0.36, "#fffaf0", -0.1, 0.15, -R - 0.1, { r: 0.05, line: LINE });
    k.put(cylinder(0.21, 0.07, 0.18, 28), "#40568f", -0.1, 0.7, -R - 0.1, { line: LINE });
    k.put(cylinder(0.055, 0.055, 0.34, 16), "#40568f", -0.1, 0.46, -R + 0.2, { line: 0.008, rx: PI / 2 });
    for (let i = 0; i < 11; i++) {
      const t = (i + 1) / 12;
      k.put(sphere(0.034, 10, 8), lit("#8c5a3c"), -0.1 + 0.34 * sin(i * 2.4) * t, 0.46 + 0.36 * t - 0.8 * t * t, -R + 0.36 + 0.85 * t, {
        line: 0.006,
      });
    }
    /* the buoy that measures */
    k.put(sphere(0.17, 26, 18).scale(1, 0.72, 1), lit("#f2c14e"), 1.32, 0.03, 0.72, { line: LINE });
    k.put(cylinder(0.016, 0.016, 0.52, 10), "#40466b", 1.32, 0.38, 0.72, { line: 0.007 });
    k.put(sphere(0.045, 16, 12), lit("#e0633c"), 1.32, 0.66, 0.72, { line: 0.007 });
    k.put(cylinder(0.012, 0.012, 0.55, 8), "#40466b", 1.32, -0.36, 0.72, { line: 0.004 });
    k.put(cylinder(0.05, 0.05, 0.18, 16), "#fffaf0", 1.32, -0.68, 0.72, { line: 0.008 });
    return { root: g, eye: view(0.4, 0.4, 9.9, [0.02, -0.36, 0]), back: ["#f6e2b8", "#151145"], source: [1.32, 0.66, 0.72] };
  },
};

/* ---------- Drawing ---------- */
const shadow = disc(1, 40).turnX(-PI / 2);
export function paint(painter, drawing, wifi) {
  const { root, own, eye, hero, ground = [], source } = drawing;
  const matrices = at([0, 0, 0]);
  painter.begin(eye);
  painter.vector("uSource", source);
  const light = [-0.413, 0.661, 0.62];
  painter.vector(
    "uLight",
    light.map((v) => v / hypot(...light))
  );
  painter.color("uShade", "#b9a3bd");
  painter.color("uTint", "#ffffff");
  painter.number("uTime", 0.7);
  painter.number("uReveal", 0);
  painter.number("uReach", 0);
  if (own) painter.draw(pack(own), { matrices });
  painter.number("uReach", wifi ? 99 : 0);
  const packed = pack(root);
  painter.draw(packed, { matrices });
  if (hero) drawHero(painter);
  if (!wifi && ground.length) {
    const g = new Node();
    for (const [x, z, r] of ground) {
      const one = place(ink(shadow, toon("#3a2c44", { alpha: 0.16, flat: 1 }), 0), x + 0.05, 0.004, z + 0.02);
      one.size = r;
      g.add(one);
    }
    painter.draw(pack(g), { clear: true, matrices });
  }
  painter.draw(packed, { clear: true, matrices });
  if (hero) drawHero(painter, true);
}

const canvas = document.querySelector("canvas");
const painter = new Painter(canvas, true);
painter.resize(WIDTH, HEIGHT);
window.names = Object.keys(DRAWINGS);
window.paper = (name, wifi = false) => {
  const drawing = DRAWINGS[name](wifi);
  paint(painter, drawing, wifi);
  return drawing.back[wifi ? 1 : 0];
};
window.ready = true;
