/* The character: black hair, black glasses, a clay-coloured hoodie. Drawn from scratch for this site.
   Every limb hangs from a joint, so the same rig drives the drawing and the simulated Wi-Fi channel. */
import { Vec, Node, Shape, toon, ink, picture, sphere, cylinder, torus, lathe, tube, through } from "./ink.js";

const { sin, cos, PI, pow, min, max, abs } = Math;
const SKIN = "#ffdcc4";
const HAIR = "#2b2733";
const HOODIE = "#d9603c";
const TROUSERS = "#34384f";
const LINE = 0.0085;

/* A tapered limb with round ends, from the origin down to -length. */
function limb(r0, r1, length) {
  const pts = [];
  for (let i = 0; i <= 6; i++) {
    const a = (i / 6) * (PI / 2);
    pts.push([r1 * sin(a) + 1e-4, -length - r1 * cos(a)]);
  }
  for (let i = 6; i >= 0; i--) {
    const a = (i / 6) * (PI / 2);
    pts.push([r0 * sin(a) + 1e-4, r0 * cos(a)]);
  }
  return lathe(pts, 20);
}

const HEAD = 0.272;
/* A soft anime skull: round above, narrowing to a small chin. */
const skull = (shape, grow = 1) =>
  shape.bend((x, y, z) => {
    const t = y < 0 ? min(1, -y / HEAD) : 0;
    return [x * (1 - 0.27 * pow(t, 1.7)) * grow, y * (y < 0 ? 1.03 : 1) * grow, z * (1 - 0.16 * pow(t, 2)) * 0.96 * grow];
  });
const onFace = (x, y, r = HEAD * 1.045) => {
  const t = y < 0 ? min(1, -y / HEAD) : 0;
  const sx = 1 - 0.27 * pow(t, 1.7);
  return new Vec(x, y, Math.sqrt(max(0.0001, r * r - (x / sx) ** 2 - y * y)) * 0.96 * (1 - 0.16 * t * t));
};

function face(mood) {
  return picture(512, 512, (c) => {
    c.scale(0.5, 0.5);
    c.lineCap = "round";
    c.lineJoin = "round";
    const eye = (s) => {
      c.save();
      c.translate(512 + s * 205, 500);
      c.scale(s * 1.2, 1.26);
      if (mood === "blink" || mood === "happy") {
        c.strokeStyle = "#2a2024";
        c.lineWidth = 17;
        c.beginPath();
        if (mood === "happy") {
          c.moveTo(-74, 26);
          c.quadraticCurveTo(0, -66, 78, 22);
        } else {
          c.moveTo(-74, 20);
          c.quadraticCurveTo(0, 58, 80, 8);
        }
        c.stroke();
      } else {
        const open = mood === "wow" ? 1.08 : 1;
        c.scale(1, open);
        c.fillStyle = "#fffdf8";
        c.beginPath();
        c.moveTo(-72, -24);
        c.quadraticCurveTo(-8, -100, 76, -30);
        c.quadraticCurveTo(80, 40, 40, 92);
        c.quadraticCurveTo(-20, 104, -50, 78);
        c.quadraticCurveTo(-76, 30, -72, -24);
        c.fill();
        c.save();
        c.clip();
        const g = c.createLinearGradient(0, -80, 0, 100);
        g.addColorStop(0, "#2c1c22");
        g.addColorStop(0.5, "#5d3528");
        g.addColorStop(1, "#c98347");
        c.fillStyle = g;
        c.beginPath();
        c.ellipse(2, 8, mood === "wow" ? 44 : 54, mood === "wow" ? 68 : 82, 0, 0, 7);
        c.fill();
        c.fillStyle = "#1c1216";
        c.beginPath();
        c.ellipse(2, 4, 24, 38, 0, 0, 7);
        c.fill();
        c.fillStyle = "rgba(42,32,36,.22)";
        c.fillRect(-90, -110, 190, 66);
        c.restore();
        c.fillStyle = "#fff";
        c.beginPath();
        c.ellipse(s * -18, -32, 19, 24, 0, 0, 7);
        c.fill();
        c.beginPath();
        c.ellipse(s * 22, 42, 10, 12, 0, 0, 7);
        c.fill();
        c.fillStyle = "#2a2024";
        c.beginPath();
        c.moveTo(-84, -8);
        c.quadraticCurveTo(-14, -120, 82, -44);
        c.lineTo(100, -50);
        c.quadraticCurveTo(94, -14, 78, -8);
        c.quadraticCurveTo(-8, -92, -70, -10);
        c.closePath();
        c.fill();
        c.strokeStyle = "rgba(42,32,36,.65)";
        c.lineWidth = 7;
        c.beginPath();
        c.moveTo(-26, 101);
        c.quadraticCurveTo(12, 108, 40, 94);
        c.stroke();
      }
      c.restore();
      c.save();
      c.translate(512 + s * 205, mood === "wow" ? 286 : 316);
      c.scale(s, 1);
      c.strokeStyle = "#2a2024";
      c.lineWidth = 16;
      c.beginPath();
      c.moveTo(-62, 12);
      c.quadraticCurveTo(6, -24, 72, 10);
      c.stroke();
      c.restore();
      c.fillStyle = "rgba(240,120,100,.34)";
      c.beginPath();
      c.ellipse(512 + s * 288, 648, 62, 30, 0, 0, 7);
      c.fill();
    };
    eye(-1);
    eye(1);
    c.strokeStyle = "#b8715c";
    c.lineWidth = 9;
    c.beginPath();
    c.moveTo(508, 640);
    c.lineTo(518, 652);
    c.stroke();
    c.strokeStyle = "#7c3a34";
    c.fillStyle = "#a8433c";
    c.lineWidth = 11;
    c.beginPath();
    if (mood === "wow") {
      c.ellipse(512, 752, 26, 32, 0, 0, 7);
      c.fill();
    } else if (mood === "happy") {
      c.moveTo(456, 728);
      c.quadraticCurveTo(512, 746, 568, 728);
      c.quadraticCurveTo(552, 808, 512, 808);
      c.quadraticCurveTo(472, 808, 456, 728);
      c.fill();
    } else {
      c.moveTo(470, 738);
      c.quadraticCurveTo(514, 768, 556, 736);
    }
    c.stroke();
  });
}

/* A lock of hair: a tapered, slightly flat tube along the curve from a to c, pulled towards b. */
function lock(a, b, c, width, depth, root = 0.7) {
  const rings = 14;
  const sides = 10;
  const points = [];
  const index = [];
  for (let i = 0; i <= rings; i++) {
    const t = i / rings;
    const p = a
      .clone()
      .times((1 - t) ** 2)
      .add(b, 2 * t * (1 - t))
      .add(c, t * t);
    const forward = b
      .clone()
      .sub(a)
      .times(1 - t)
      .add(c.clone().sub(b), t)
      .unit();
    const out = new Vec(p.x, p.y * 0.6, p.z).unit();
    out.add(forward, -out.dot(forward)).unit();
    const side = new Vec().cross(forward, out);
    const s = pow(1 - t, 0.62) * min(1, root + t * 2.2) + 0.002;
    for (let j = 0; j < sides; j++) {
      const angle = (j / sides) * PI * 2;
      const q = p
        .clone()
        .add(side, cos(angle) * width * s)
        .add(out, sin(angle) * depth * s);
      points.push(q.x, q.y, q.z);
      if (i < rings) {
        const k = i * sides + j;
        const n = i * sides + ((j + 1) % sides);
        index.push(k, k + sides, n, n, k + sides, n + sides);
      }
    }
  }
  return new Shape(points, new Array((points.length / 3) * 2).fill(0), index);
}

/* Point on the hair shell: phi 0 is the front, theta 0 is the crown. */
const shell = (phi, theta, r) => new Vec(sin(phi) * sin(theta) * r, cos(theta) * r + 0.012, cos(phi) * sin(theta) * r * 0.98 - 0.008);

export function buildCharacter() {
  const skin = toon(SKIN, { body: true, flat: 0.45 });
  const faceSkin = toon(SKIN, { body: true, flat: 0.82 });
  const hair = toon(HAIR, { body: true, gloss: 1 });
  const cloth = toon(HOODIE, { body: true });
  const clothDark = toon("#b84a2c", { body: true });
  const trousers = toon(TROUSERS, { body: true });
  const white = toon("#fbf6ec", { body: true });
  const black = toon("#1f1b22", { body: true });
  const add = (parent, shape, paint, line = LINE) => parent.add(ink(shape, paint, line));
  const joint = (parent, x, y, z) => {
    const o = new Node();
    o.joint = true;
    o.position.set(x, y, z);
    parent.add(o);
    return o;
  };

  const root = new Node();
  const hips = joint(root, 0, 0.545, 0);
  const spine = joint(hips, 0, 0.03, 0);

  /* Hoodie body */
  const profile = [
    [0.002, -0.075],
    [0.115, -0.075],
    [0.152, -0.06],
    [0.165, -0.02],
    [0.166, 0.06],
    [0.163, 0.14],
    [0.157, 0.22],
    [0.138, 0.285],
    [0.1, 0.33],
    [0.055, 0.352],
    [0.002, 0.355],
  ].map(([x, y]) => new Vec(x, y));
  const outline = through(profile);
  const body = lathe(
    Array.from({ length: 41 }, (_, i) => outline(i / 40)).map((p) => [max(0.001, p.x), p.y]),
    28
  );
  add(spine, body.scale(1, 1, 0.8), cloth);
  add(
    spine,
    torus(0.146, 0.021, 10, 28)
      .turnX(PI / 2)
      .scale(1, 1, 0.8)
      .move(0, -0.06, 0),
    clothDark
  );
  const logo = picture(256, 200, (c) => {
    c.strokeStyle = "#fff4e2";
    c.lineCap = "round";
    c.lineWidth = 17;
    for (const r of [44, 80, 116]) {
      c.beginPath();
      c.arc(128, 168, r, PI * 1.24, PI * 1.76);
      c.stroke();
    }
    c.fillStyle = "#fff4e2";
    c.beginPath();
    c.arc(128, 162, 14, 0, 7);
    c.fill();
  });
  const emblem = cylinder(0.1635, 0.1665, 0.15, 16, { open: true, theta: -0.52, span: 1.04 });
  add(spine, emblem.scale(1, 1, 0.815).move(0, 0.15, 0), toon("#ffffff", { body: true, map: logo, order: 1 }), 0);
  add(
    spine,
    torus(0.108, 0.047, 12, 26)
      .turnX(PI / 2 - 0.42)
      .scale(1.1, 1, 1)
      .move(0, 0.335, -0.035),
    clothDark
  );
  for (const s of [-1, 1]) {
    const cord = through([new Vec(s * 0.045, 0.3, 0.103), new Vec(s * 0.052, 0.25, 0.131), new Vec(s * 0.05, 0.2, 0.136)]);
    add(spine, tube(cord, 10, 0.0062, 6), white, 0.004);
  }

  const neck = joint(spine, 0, 0.36, 0.005);
  add(neck, limb(0.05, 0.05, 0.05), skin, 0);
  const head = joint(neck, 0, 0.225, 0.02);

  /* Head */
  add(head, skull(sphere(HEAD, 40, 30)), faceSkin);
  const moods = {};
  const mood = {};
  const setMood = (name) => (mood.now = moods[name] ??= face(name));
  setMood("calm");
  add(head, skull(sphere(HEAD, 40, 30, PI / 2 - 0.98, 1.96, 0.86, 1.6), 1.004), toon("#ffffff", { body: true, map: mood, flat: 0.9, order: 2 }), 0);
  for (const s of [-1, 1])
    add(
      head,
      sphere(0.052, 14, 12)
        .scale(0.5, 1, 0.75)
        .move(s * 0.262, -0.045, -0.005),
      skin
    );

  /* Glasses, bent to the face */
  for (const s of [-1, 1]) {
    const e = (v) => Math.sign(v) * pow(abs(v), 0.55);
    const rim = Array.from({ length: 28 }, (_, i) => {
      const a = (i / 28) * PI * 2;
      return onFace(s * 0.108 + e(cos(a)) * 0.082, -0.028 + e(sin(a)) * 0.068, HEAD * 1.1);
    });
    add(head, tube(through(rim, true), 60, 0.0088, 8), black, 0);
    const temple = through([onFace(s * 0.188, -0.005, HEAD * 1.1), new Vec(s * 0.272, 0.0, 0.1), new Vec(s * 0.285, -0.01, -0.03)]);
    add(head, tube(temple, 12, 0.0072, 6), black, 0);
  }
  const bridge = through([onFace(-0.028, -0.012, HEAD * 1.1), onFace(0, -0.002, HEAD * 1.12), onFace(0.028, -0.012, HEAD * 1.1)]);
  add(head, tube(bridge, 8, 0.0076, 6), black, 0);

  /* Hair */
  add(
    head,
    sphere(HEAD * 1.085, 36, 20, 0, PI * 2, 0, 1.62)
      .turnX(-0.52)
      .move(0, 0.018, -0.012),
    hair
  );
  const R = HEAD * 1.1;
  const strand = (phi, t0, t1, w, d, lift = 1.16, twist = 0) =>
    add(
      head,
      lock(shell(phi, t0, R * 0.97), shell(phi + twist * 0.5, (t0 + t1) / 2, R * lift), shell(phi + twist, t1, R * 1.05), w, d),
      hair,
      0.0075
    );
  /* fringe */
  for (const [phi, t1, w, tw] of [
    [-1.12, 1.62, 0.07, -0.05],
    [-0.82, 1.5, 0.076, 0.1],
    [-0.5, 1.4, 0.08, 0.12],
    [-0.17, 1.46, 0.078, 0.1],
    [0.14, 1.36, 0.076, 0.1],
    [0.46, 1.45, 0.08, -0.08],
    [0.78, 1.44, 0.078, -0.1],
    [1.1, 1.6, 0.072, 0.05],
  ])
    strand(phi, 0.42, t1, w, 0.036, 1.17, tw);
  for (const [phi, t1] of [
    [-0.66, 1.3],
    [-0.02, 1.24],
    [0.62, 1.28],
  ])
    strand(phi, 0.3, t1, 0.07, 0.034, 1.24, 0.14);
  /* sides and back */
  for (let i = 0; i < 9; i++) {
    const phi = 1.42 + (i / 8) * (PI * 2 - 2.84);
    const mid = abs(phi - PI) < 0.9;
    strand(phi, 0.8, mid ? 2.2 : 1.98, 0.088, 0.042, 1.13, (i % 2 ? 1 : -1) * 0.08);
  }
  for (let i = 0; i < 9; i++) strand(1.2 + (i / 8) * (PI * 2 - 2.4), 0.3, 1.5, 0.092, 0.045, 1.2, (i % 2 ? -1 : 1) * 0.13);
  /* crown tufts */
  for (const [phi, out, up] of [
    [0.5, 0.2, 0.36],
    [2.4, 0.23, 0.33],
    [4.1, 0.22, 0.34],
    [5.6, 0.19, 0.37],
  ]) {
    const a = shell(phi, 0.2, R * 0.95);
    add(
      head,
      lock(a, new Vec(sin(phi) * 0.1, up - 0.015, cos(phi) * 0.1), new Vec(sin(phi) * out, up - 0.035, cos(phi) * out - 0.01), 0.055, 0.036),
      hair,
      0.0075
    );
  }
  add(head, lock(new Vec(0.01, 0.28, 0), new Vec(-0.02, 0.4, 0.02), new Vec(0.085, 0.385, 0.05), 0.022, 0.014), hair, 0.0065);

  /* Arms */
  const arm = (s) => {
    const shoulder = joint(spine, s * 0.142, 0.268, 0);
    add(shoulder, limb(0.056, 0.05, 0.17), cloth);
    const elbow = joint(shoulder, 0, -0.17, 0);
    add(elbow, limb(0.05, 0.046, 0.12), cloth);
    add(
      elbow,
      torus(0.037, 0.016, 8, 18)
        .turnX(PI / 2)
        .move(0, -0.142, 0),
      clothDark
    );
    const wrist = joint(elbow, 0, -0.165, 0);
    add(wrist, sphere(0.043, 16, 12).scale(0.8, 1.1, 0.95).move(0, -0.027, 0), skin);
    add(wrist, limb(0.0155, 0.013, 0.028).turnX(-0.9).move(0, -0.012, 0.03), skin, 0.006);
    return { shoulder, elbow, wrist };
  };
  const leg = (s) => {
    const hip = joint(hips, s * 0.074, -0.02, 0);
    add(hip, limb(0.078, 0.064, 0.225), trousers);
    const knee = joint(hip, 0, -0.225, 0);
    add(knee, limb(0.063, 0.052, 0.19), trousers);
    add(knee, cylinder(0.041, 0.041, 0.05, 14).move(0, -0.228, 0), white, 0.006);
    const ankle = joint(knee, 0, -0.245, 0);
    const shoe = sphere(0.075, 20, 14).scale(0.78, 0.66, 1.3).move(0, -0.004, 0.03);
    add(
      ankle,
      shoe.bend((x, y, z) => [x, max(y, -0.034), z]),
      white
    );
    add(ankle, cylinder(0.062, 0.064, 0.02, 22).scale(0.97, 1, 1.55).move(0, -0.042, 0.03), cloth, 0.004);
    return { hip, knee, ankle };
  };
  const L = { arm: arm(1), leg: leg(1) };
  const RR = { arm: arm(-1), leg: leg(-1) };

  const rig = { root, hips, spine, neck, head, L, R: RR };
  const joints = [
    hips,
    RR.leg.hip,
    RR.leg.knee,
    RR.leg.ankle,
    L.leg.hip,
    L.leg.knee,
    L.leg.ankle,
    spine,
    neck,
    head,
    head,
    RR.arm.shoulder,
    RR.arm.elbow,
    RR.arm.wrist,
    L.arm.shoulder,
    L.arm.elbow,
    L.arm.wrist,
  ];
  const offsets = { 7: [0, 0.16, 0], 8: [0, -0.02, 0], 9: [0, -0.1, 0.03], 10: [0, 0.16, 0] };
  return {
    root,
    rig,
    setMood,
    /* The 17 joints used by Wi-Fi pose datasets, in the world. */
    pose() {
      root.settle();
      return joints.map((o, i) => o.out(...(offsets[i] || [])));
    },
  };
}

export const EDGES = [
  [0, 1],
  [1, 2],
  [2, 3],
  [0, 4],
  [4, 5],
  [5, 6],
  [0, 7],
  [7, 8],
  [8, 9],
  [9, 10],
  [8, 11],
  [11, 12],
  [12, 13],
  [8, 14],
  [14, 15],
  [15, 16],
];

/* Set every joint for one instant of a movement. t is a phase in radians. */
export function animate(rig, kind, t) {
  const { hips, spine, neck, head, L, R } = rig;
  const both = [
    [L, 1],
    [R, -1],
  ];
  for (const [side, s] of both) {
    side.arm.shoulder.rotation.set(0, 0, s * 0.2);
    side.arm.elbow.rotation.set(-0.25, 0, 0);
    side.arm.wrist.rotation.set(0, 0, 0);
    side.leg.hip.rotation.set(0, 0, 0);
    side.leg.knee.rotation.set(0, 0, 0);
    side.leg.ankle.rotation.set(0, 0, 0);
  }
  hips.position.set(0, 0.545, 0);
  hips.rotation.set(0, 0, 0);
  spine.rotation.set(0, 0, 0);
  neck.rotation.set(0, 0, 0);
  head.rotation.set(0, 0, 0);

  if (kind === "walk") {
    for (const [side, s] of both) {
      const a = t + (s > 0 ? 0 : PI);
      const swing = sin(a);
      side.leg.hip.rotation.x = -0.52 * swing;
      side.leg.knee.rotation.x = 0.12 + 0.92 * pow(max(0, cos(a)), 1.4);
      side.leg.ankle.rotation.x = 0.16 * swing - 0.22 * max(0, cos(a));
      side.arm.shoulder.rotation.x = 0.62 * swing;
      side.arm.elbow.rotation.x = -0.55 + 0.25 * swing;
    }
    hips.position.y = 0.53 + 0.017 * cos(2 * t);
    hips.rotation.y = 0.1 * sin(t);
    spine.rotation.set(0.06, -0.17 * sin(t), 0.025 * sin(t));
    head.rotation.set(-0.03 + 0.03 * cos(2 * t), 0.09 * sin(t), 0.02 * sin(t));
  } else if (kind === "wave") {
    const w = sin(t * 2.6);
    R.arm.shoulder.rotation.set(-0.12, 0, -2.08 - 0.05 * w);
    R.arm.elbow.rotation.set(-0.12, 0, -0.42 - 0.36 * w);
    L.arm.shoulder.rotation.z = 0.24 + 0.03 * w;
    hips.position.y = 0.543 + 0.006 * cos(t * 2.6);
    spine.rotation.z = 0.05 + 0.015 * w;
    head.rotation.z = 0.09 + 0.03 * w;
  } else if (kind === "crouch") {
    const b = 0.5 - 0.5 * cos(t * 0.62);
    hips.position.set(0, 0.545 - 0.225 * b, -0.09 * b);
    for (const [side, s] of both) {
      side.leg.hip.rotation.set(-1.5 * b, s * 0.12 * b, 0);
      side.leg.knee.rotation.x = 2.02 * b;
      side.leg.ankle.rotation.x = -0.52 * b;
      side.arm.shoulder.rotation.set(-1.05 * b, 0, s * (0.2 - 0.05 * b));
      side.arm.elbow.rotation.x = -0.25 - 0.55 * b;
    }
    spine.rotation.x = 0.42 * b;
    head.rotation.x = -0.28 * b;
  }
}
