/* The panels of the page /story/, drawn like the room. sprites.js turns them into files, and manga.js lets them move.
   At time 0 every panel is the picture in the file. */
import { Eye, Node, Vec, at, box, cylinder, disc, ink, pack, picture, sheet, sphere, toon, torus, tube } from "./ink.js";
import { LUT } from "./channel.js";
import { DRAWINGS, fish, free, lit, place, ramp } from "./drawings.js";
import { animate } from "./character.js";
import { strike } from "./poses.js";
import { furnish, kit, router } from "./rooms.js";
import { rooms } from "./places.js";
import { drawHero, drawSkeleton, getHero } from "./stage.js";

const { sin, cos, PI, min, max, abs, floor, hypot } = Math;
const LINE = 0.011;
const hero = getHero();
const canvasOf = (w, h) => Object.assign(document.createElement("canvas"), { width: w, height: h });

/* Clouds with a flat shadow, for skies that are painted behind the 3D part. */
function cloud(c, x, y, s, light, shade) {
  for (const [dy, color] of [
    [0, shade],
    [-0.2, light],
  ]) {
    c.fillStyle = color;
    c.beginPath();
    for (const [px, py, r] of [
      [-1.5, 0, 0.6],
      [-0.8, -0.4, 0.78],
      [0.1, -0.7, 1],
      [0.95, -0.3, 0.8],
      [1.6, 0, 0.55],
      [0, 0, 0.9],
    ])
      c.moveTo(x + px * s + r * s, y + (py + dy) * s), c.arc(x + px * s, y + (py + dy) * s, r * s, 0, 7);
    c.fill();
  }
}
const fill = (color) => (c, w, h) => {
  c.fillStyle = color;
  c.fillRect(0, 0, w, h);
};
/* Lines that run to one point, the way a manga shows a big moment. */
const burst = (light, dark, x, y) => (c, w, h) => {
  fill(light)(c, w, h);
  c.fillStyle = dark;
  const n = 74;
  for (let i = 0; i < n; i++) {
    const a = ((i + 0.35 * sin(i * 7.1)) / n) * 2 * PI;
    const wide = 0.011 + 0.017 * (0.5 + 0.5 * sin(i * 12.9));
    const near = (0.27 + 0.13 * sin(i * 5.3)) * w;
    c.beginPath();
    c.moveTo(x * w + near * cos(a), y * h + near * sin(a) * 0.72);
    c.lineTo(x * w + 2 * w * cos(a - wide), y * h + 2 * w * sin(a - wide));
    c.lineTo(x * w + 2 * w * cos(a + wide), y * h + 2 * w * sin(a + wide));
    c.fill();
  }
};
const chalk = (c, color, width) => {
  c.strokeStyle = c.fillStyle = color;
  c.lineWidth = width;
  c.lineCap = c.lineJoin = "round";
};
/* Waves that leave an antenna one after the other. */
const pulse = (rings, t) =>
  rings.forEach((r, i) => {
    const beat = (t * 1.5) % 1;
    r.size = !t || (beat > i * 0.22 && beat < 0.75 + i * 0.1) ? 1 : 0;
  });
const line = (c, ...points) => {
  c.beginPath();
  points.forEach(([x, y]) => c.lineTo(x, y));
  c.stroke();
};

export const PANELS = {
  /* A classroom with a yellow wall and a green skirting, as in most Vietnamese schools. */
  desk(wifi) {
    const g = new Node();
    const own = new Node();
    const k = kit(g);
    k.box(9, 2.2, 0.1, "#f7dfa4", 0, 0.95, -1.35, { line: 0 });
    k.box(9, 0.95, 0.14, "#8dbb9a", 0, 0, -1.35, { line: 0 });
    k.box(9, 0.03, 0.17, "#5f8f74", 0, 0.95, -1.35, { line: 0 });
    k.box(9, 0.05, 5, "#d8a77c", 0, -0.05, 1, { line: 0 });
    const board = picture(1200, 520, (c, w, h) => {
      c.fillStyle = wifi ? "#17144a" : "#2f5d4b";
      c.fillRect(0, 0, w, h);
      const white = wifi ? "#ff9a52" : "#f4f1e2";
      chalk(c, white, 8);
      /* a block on a slope */
      line(c, [70, 440], [470, 440], [70, 200], [70, 440]);
      c.save();
      c.translate(250, 306);
      c.rotate(0.54);
      c.strokeRect(-46, -84, 92, 76);
      c.restore();
      chalk(c, wifi ? "#a9bdff" : "#f2c14e", 8);
      line(c, [272, 262], [272, 400]);
      line(c, [252, 376], [272, 402], [292, 376]);
      line(c, [285, 250], [352, 138]);
      line(c, [324, 150], [354, 136], [356, 168]);
      chalk(c, white, 7);
      c.font = "600 74px Georgia, serif";
      c.fillText("T = 2π", 610, 170);
      line(c, [856, 150], [872, 134], [896, 206], [920, 84], [1010, 84]);
      c.font = "600 52px Georgia, serif";
      c.fillText("ℓ", 950, 134);
      c.fillText("g", 946, 206);
      line(c, [932, 150], [990, 150]);
      c.beginPath();
      for (let x = 0; x <= 470; x += 6) c.lineTo(620 + x, 372 - 74 * sin(x * 0.034) * Math.exp(-x * 0.0034));
      c.stroke();
      line(c, [610, 270], [610, 470]);
      line(c, [610, 372], [1110, 372]);
    });
    k.box(2.86, 1.3, 0.06, "#a8764b", -0.28, 1.08, -1.25, { r: 0.012, line: LINE });
    kit(own).card(2.74, 1.18, board, -0.28, 1.73, -1.215);
    /* the desk */
    k.box(2.5, 0.06, 0.8, "#dba86f", 0.12, 0.6, 0.32, { r: 0.015, line: LINE });
    k.box(2.3, 0.5, 0.05, "#c08d57", 0.12, 0.1, 0.02, { r: 0.01, line: LINE });
    for (const x of [-1.02, 1.26]) k.box(0.07, 0.6, 0.6, "#a8764b", x, 0, 0.32, { r: 0.012, line: LINE });
    for (const [y, w, color, turn] of [
      [0.66, 0.46, "#5f86b8", 0.08],
      [0.72, 0.42, "#d9603c", -0.1],
      [0.78, 0.44, "#f2c14e", 0.16],
    ])
      k.box(w, 0.056, 0.32, color, -0.86, y, 0.3, { r: 0.012, ry: turn, line: 0.009 });
    k.box(0.5, 0.012, 0.36, "#fffaf0", -0.12, 0.662, 0.46, { r: 0.004, line: 0.007, ry: 0.06 });
    /* the pendulum, at four moments */
    k.box(0.42, 0.05, 0.3, "#40466b", 0.98, 0.66, 0.26, { r: 0.015, line: LINE });
    k.put(cylinder(0.018, 0.018, 0.92, 14), "#40466b", 1.14, 1.16, 0.2, { line: 0.008 });
    k.put(cylinder(0.014, 0.014, 0.36, 12), "#40466b", 0.98, 1.6, 0.2, { rz: PI / 2, line: 0.008 });
    const long = 0.66;
    const beads = [0, 1.066, 1.652, 2.314].map((ahead, i) => {
      const bob = free(place(new Node(), 0.84, 1.59, 0.2));
      const q = kit(bob);
      const thin = i ? 0.004 : 0.007;
      q.put(cylinder(thin, thin, long, 6), lit(i ? "#cfb98d" : "#40466b"), 0, -long / 2, 0, { line: 0 });
      q.put(sphere(i ? 0.07 : 0.085, 24, 18), lit(["#d9603c", "#eeb08a", "#f3c9a4", "#f6d9b6"][i]), 0, -long, 0, { line: i ? 0.004 : LINE });
      g.add(bob);
      return { bob, ahead };
    });
    /* a medal on the wall */
    k.box(0.05, 0.3, 0.012, "#d9413c", 1.62, 1.62, -1.29, { r: 0.004, rz: 0.22, line: 0.006 });
    k.box(0.05, 0.3, 0.012, "#d9413c", 1.72, 1.62, -1.29, { r: 0.004, rz: -0.22, line: 0.006 });
    k.put(cylinder(0.115, 0.115, 0.03, 32), lit("#f2c14e"), 1.67, 1.54, -1.27, { rx: PI / 2, line: LINE });
    return {
      size: [1420, 860],
      camera: [0.16, 0.1, 5.9, [0.16, 1.04, 0]],
      back: fill(wifi ? "#0e0c2e" : "#f7dfa4"),
      root: g,
      own,
      who: { pose: "stand", at: [0.05, 0.07, -0.32], turn: 0.18, mood: "calm" },
      set({ head, spine, L, R }) {
        for (const [arm, s] of [
          [L.arm, 1],
          [R.arm, -1],
        ]) {
          arm.shoulder.rotation.set(-0.82, 0, s * 0.02);
          arm.elbow.rotation.set(-0.62, 0, -s * 0.5);
        }
        spine.rotation.x = 0.1;
        head.rotation.set(0.12, 0.42, -0.06);
      },
      /* It swings with the period on the blackboard. */
      tick(t, { head }) {
        const speed = Math.sqrt(9.81 / long);
        for (const { bob, ahead } of beads) bob.rotation.z = -0.62 * cos(speed * t + ahead);
        head.rotation.y = 0.52 - 0.1 * cos(speed * t);
      },
    };
  },

  lab(wifi) {
    return {
      size: [1020, 860],
      camera: [0.36, 0.17, 5.5, [0.74, 0.86, 0]],
      back: fill(wifi ? "#0e0c2e" : "#fbf3e2"),
      room: rooms.lab,
      who: { pose: "build", at: [0.34, 0, 0.35], turn: 0.05, mood: "wow" },
      tick(t, { root, head }) {
        head.rotation.z += 0.12 * sin(t * 1.9);
        head.rotation.x += 0.05 * sin(t * 1.3);
        root.rotation.y += 0.22 * sin(t * 0.95);
      },
    };
  },

  first(wifi) {
    const d = DRAWINGS.energy(wifi);
    d.tick(0);
    /* Without the receiver, which would stand behind him. */
    d.root.children = d.root.children.filter((n) => n.position.x < 1);
    for (const tree of [d.root, d.own[0]]) tree.position.set(-0.5, 0, -0.5);
    return {
      size: [960, 900],
      camera: [0.12, 0.14, 6.5, [-0.12, 0.98, 0]],
      back: burst(wifi ? "#151145" : "#e9f0d6", wifi ? "#1f1a5c" : "#d3e0b4", 0.62, 0.45),
      root: d.root,
      own: d.own[0],
      ground: [
        [-2.12, -0.5, 0.36],
        [-0.5, -0.5, 0.62],
        [0.66, 0.3, 0.3],
      ],
      who: { pose: "cv", at: [0.66, 0, 0.3], turn: -0.1 },
      tick(t, { root }) {
        d.tick(t);
        root.position.y = 0.09 * abs(sin(t * 5.2));
        root.rotation.z = 0.05 * sin(t * 5.2);
      },
    };
  },

  sea(wifi) {
    const g = new Node();
    const k = kit(g);
    const water = picture(1024, 1024, (c, w, h) => {
      fill("#3aa0bb")(c, w, h);
      for (let i = 0; i < 260; i++) {
        const [x, y] = [(i * 397) % w, (i * 611) % h];
        const s = 16 + ((i * 7) % 5) * 7;
        chalk(c, i % 3 ? "#2f8dab" : "#a5e2e0", i % 3 ? 7 : 5);
        c.beginPath();
        c.arc(x, y, s, PI * 1.18, PI * 1.82);
        c.arc(x + s * 1.62, y, s, PI * 1.18, PI * 1.82);
        c.stroke();
      }
    });
    const waves = (t) =>
      sheet(48, 32, (u, v) => {
        const [x, z] = [(u - 0.5) * 16, (v - 0.72) * 12];
        return [x, 0.05 * sin(x * 2.3 + z + t * 1.7) + 0.045 * sin(z * 2.9 - x * 0.8 - t * 2.1), z, 0, 1, 0];
      }).smooth();
    /* What floats: the platform and everything on it. */
    const float = free(new Node());
    const f = kit(float);
    g.add(float);
    /* the platform: barrels under planks */
    for (let i = 0; i < 4; i++) f.put(cylinder(0.2, 0.2, 0.66, 28), "#2f6fc4", -1.65 + i * 0.98, 0.08, 0.98, { rz: PI / 2, line: LINE });
    for (let i = 0; i < 13; i++) f.box(0.27, 0.06, 1.7, i % 2 ? "#c79a68" : "#b98a58", -1.8 + i * 0.29, 0.22, 0.32, { r: 0.012, line: 0.008 });
    /* two cages behind it */
    for (const [x, z] of [
      [-2.1, -2.2],
      [1.05, -2.5],
    ]) {
      k.put(torus(1.12, 0.085, 14, 70).turnX(PI / 2), lit("#2f2b38"), x, 0.08, z, { line: LINE });
      k.put(torus(1.1, 0.024, 8, 70).turnX(PI / 2), "#f7f1e4", x, 0.46, z, { line: 0.006 });
      for (let i = 0; i < 12; i++) {
        const a = (i / 12) * 2 * PI;
        k.put(cylinder(0.02, 0.02, 0.4, 8), "#f7f1e4", x + 1.1 * cos(a), 0.27, z + 1.1 * sin(a), { line: 0.005 });
      }
    }
    /* the station */
    const cells = picture(512, 300, (c, w, h) => {
      fill(wifi ? "#17144a" : "#27356f")(c, w, h);
      chalk(c, wifi ? "#7f9cf0" : "#8ea2dc", 5);
      for (let x = 0; x <= 8; x++) line(c, [(x * w) / 8, 0], [(x * w) / 8, h]);
      for (let y = 0; y <= 4; y++) line(c, [0, (y * h) / 4], [w, (y * h) / 4]);
    });
    const panel = place(new Node(), 1.02, 0.95, 0.42, -0.72);
    kit(panel).box(1.42, 0.86, 0.05, "#e9edf5", 0, -0.43, 0, { r: 0.012, line: LINE });
    kit(panel).card(1.34, 0.78, cells, 0, 0, 0.0265);
    float.add(panel);
    for (const x of [0.42, 1.62]) f.box(0.05, 0.58, 0.05, "#d3d8e4", x, 0.28, 0.44, { r: 0.01, line: 0.008 });
    f.box(0.62, 0.34, 0.34, "#fffaf0", 1.02, 0.28, 0.5, { r: 0.03, line: LINE });
    f.put(cylinder(0.018, 0.018, 1.25, 12), "#40466b", 1.78, 0.9, 0.1, { line: 0.008 });
    f.put(sphere(0.055, 18, 14), lit("#d9603c"), 1.78, 1.55, 0.1, { line: 0.009 });
    const rings = [0.18, 0.32, 0.46].map((r) => {
      const arc = tube((t) => new Vec(r * cos(-0.55 + 1.1 * t), r * sin(-0.55 + 1.1 * t), 0), 24, 0.017, 8);
      return free(f.put(arc, lit("#fffaf0"), 1.8, 1.55, 0.1, { line: 0.006 }));
    });
    /* somebody jumps out of the water */
    const jumper = free(fish({ size: 0.62, body: "#f2b544", stripe: "#f7cf7c", fin: "#d9603c", mouth: false }));
    g.add(jumper);
    const drops = [
      [-2.34, 0.42, 0.045],
      [-2.12, 0.3, 0.032],
      [-2.52, 0.26, 0.036],
      [-2.26, 0.62, 0.026],
      [-1.9, 0.44, 0.03],
    ].map(([x, y, r]) => ({ x, y, drop: free(k.put(sphere(r, 14, 10), "#e8fbfa", x, y, -0.6, { line: 0.006 })) }));
    return {
      size: [1560, 900],
      camera: [-0.1, 0.13, 8.3, [-0.42, 1.28, 0]],
      back(c, w, h) {
        if (wifi) return fill("#0e0c2e")(c, w, h);
        const sky = c.createLinearGradient(0, 0, 0, h * 0.62);
        sky.addColorStop(0, "#57a9de");
        sky.addColorStop(1, "#d9f1ee");
        c.fillStyle = sky;
        c.fillRect(0, 0, w, h);
        cloud(c, w * 0.2, h * 0.2, 62, "#ffffff", "#c4e1f0");
        cloud(c, w * 0.72, h * 0.13, 46, "#ffffff", "#c4e1f0");
        /* the hills around the bay */
        for (const [color, base, high, f] of [
          ["#8fc3a6", 0.5, 0.15, 0.0042],
          ["#62a583", 0.52, 0.09, 0.0068],
        ]) {
          c.fillStyle = color;
          c.beginPath();
          c.moveTo(0, h);
          for (let x = 0; x <= w; x += 12) c.lineTo(x, h * (base - high * (0.5 + 0.5 * sin(x * f + base * 40)) * (0.7 + 0.3 * sin(x * f * 2.7))));
          c.lineTo(w, h);
          c.fill();
        }
      },
      root: g,
      ground: [[-0.55, 0.42, 0.3, 0.285]],
      who: { pose: "wave", at: [-0.55, 0.28, 0.42], turn: 0.1 },
      tick(t, rig) {
        this.fresh = ink(waves(t), toon("#ffffff", { map: water }), 0);
        const calm = min(1, t);
        place(float, 0, 0.03 * sin(t * 1.9) * calm, 0, 0, 0, 0.022 * sin(t * 1.4) * calm);
        animate(rig, "wave", 0.62 + t * 2.3);
        rig.root.position.y += float.position.y - 0.55 * float.rotation.z;
        rig.root.rotation.z = float.rotation.z;
        /* One jump takes 1.8 seconds, and then it stays under water for a while. */
        const u = ((0.63 + t) % 3.6) / 1.8;
        place(jumper, -2.47 + 1.5 * u, u < 1 ? -0.4 + 6.2 * u * (1 - u) : -1, -0.65, 0, 0.35, 0.8 * Math.atan2(6.2 * (1 - 2 * u), 1.5));
        for (const { drop, x, y } of drops) {
          const v = u - 0.35;
          drop.position.set(x + (x + 2.2) * v * 0.9, y + 1.7 * v - 5 * v * abs(v), -0.6);
          drop.size = u < 1 ? max(0, min(1, u * 8, (0.85 - u) * 5)) : 0;
        }
        pulse(rings, t);
      },
    };
  },

  /* What the thermal camera sees: 80 by 62 pixels. */
  heat(wifi) {
    const g = new Node();
    kit(g).box(9, 0.05, 6, "#777777", 0, -0.05, 0, { line: 0 });
    return {
      size: [1040, 806],
      camera: [0.25, 0.5, 5.3, [-0.02, -0.06, 0]],
      back: fill("#000000"),
      root: g,
      own: null,
      thermal: true,
      who: { pose: "stand", at: [0.72, 0.17, 0.12], turn: 0, mood: "calm" },
      /* He lies there, gets up, stands, and falls again. */
      tick(t, { root, head, spine, L, R }) {
        const s = t % 5.4;
        const up = ramp(s, 1.3, 2.3) - ramp(s, 3.7, 4.15) ** 2;
        const mix = (down, stand) => down.map((v, i) => v + (stand[i] - v) * up);
        root.rotation.set(...mix([-0.35, 0.25, 1.36], [0, 0.35 + 0.3 * sin(t * 2), 0]));
        root.position.set(...mix([0.72, 0.17, 0.12], [0.1, -0.8, 0.3]));
        L.arm.shoulder.rotation.set(...mix([-0.3, 0, 2.2], [0, 0, 0.25]));
        L.arm.elbow.rotation.set(...mix([-0.3, 0, 0.5], [-0.25, 0, 0]));
        R.arm.shoulder.rotation.set(...mix([-1.1, 0, -0.9], [0, 0, -0.25]));
        R.arm.elbow.rotation.set(...mix([-0.5, 0, 0], [-0.25, 0, 0]));
        L.leg.hip.rotation.set(...mix([-0.2, 0, 0.75], [0, 0, 0]));
        L.leg.knee.rotation.x = 0.7 * (1 - up);
        R.leg.hip.rotation.set(...mix([-0.95, 0, -0.1], [0, 0, 0]));
        R.leg.knee.rotation.x = 1.5 * (1 - up);
        spine.rotation.x = 0.12 * (1 - up);
        head.rotation.set(...mix([0.05, 0.1, -0.12], [0, 0.4 * sin(t * 2.4), 0]));
        this.fallen = up < 0.25;
      },
    };
  },

  night(wifi) {
    const g = new Node();
    const own = new Node();
    const k = kit(g);
    /* The picture that the model draws. It has very few pixels, and stretching them makes it blurry. */
    const seen = canvasOf(640, 400);
    const few = canvasOf(48, 30);
    const paintSeen = (arm) => {
      const c = few.getContext("2d");
      const back = c.createLinearGradient(0, 0, 48, 30);
      back.addColorStop(0, "#b9b3a6");
      back.addColorStop(1, "#8d8a86");
      c.fillStyle = back;
      c.fillRect(0, 0, 48, 30);
      for (const [color, ...where] of [
        ["#d8d3c8", 29, 11, 19, 2],
        ["#a9715a", 36, 13, 5, 17],
        ["#5d7aa6", 32, 5, 7, 6],
      ]) {
        c.fillStyle = color;
        c.fillRect(...where);
      }
      chalk(c, "#23202a", 4);
      c.beginPath();
      c.ellipse(17.5, 9, 4.2, 5, 0, 0, 7);
      c.fill();
      c.beginPath();
      c.moveTo(11, 31);
      c.quadraticCurveTo(10, 15, 17.5, 14);
      c.quadraticCurveTo(25, 15, 24, 31);
      c.fill();
      const elbow = [12.5 - 6 * sin(arm), 17 + 6 * cos(arm)];
      line(c, [12.5, 17], elbow, [elbow[0] - 5 * sin(arm + 0.5), elbow[1] + 5 * cos(arm + 0.5)]);
      const big = seen.getContext("2d");
      big.imageSmoothingQuality = "high";
      big.drawImage(few, 0, 0, 640, 400);
    };
    paintSeen(0.12);
    const screen = place(new Node(), -1.18, 1.22, -0.62, 0, 0.42);
    kit(screen).box(1.02, 0.68, 0.05, "#23202a", 0, -0.34, 0, { r: 0.02, line: LINE });
    g.add(screen);
    const shown = place(new Node(), -1.18, 1.22, -0.62, 0, 0.42);
    kit(shown).card(0.94, 0.59, seen, 0, 0, 0.027);
    own.add(shown);
    k.box(0.12, 0.24, 0.08, "#23202a", -1.2, 0.665, -0.66, { r: 0.01, line: 0.008 });
    const other = place(router("#ff8a4c"), 0.42, 0.6, 0.9, 0, -0.3);
    other.size = 1.5;
    g.add(other);
    k.put(cylinder(0.02, 0.02, 0.5, 12), "#4a4658", 0.42, 0.26, 0.9, { line: 0.007 });
    k.put(cylinder(0.15, 0.16, 0.03, 24), "#4a4658", 0.42, 0.015, 0.9, { line: 0.008 });
    return {
      size: [1400, 860],
      camera: [0.24, 0.17, 5.4, [-0.36, 0.86, 0]],
      back: fill(wifi ? "#0e0c2e" : "#4d5795"),
      room: rooms.bedroom,
      shade: "#6d70b8",
      tint: "#aab0ee",
      root: g,
      own,
      who: { pose: "think", at: [-0.06, 0, 0.14], turn: -0.4, mood: "calm" },
      /* He waves, and the picture follows a moment later. */
      tick(t, rig, painter) {
        const s = t % 6;
        const go = ramp(s, 0.5, 1.1) - ramp(s, 4.4, 5);
        const { shoulder, elbow } = rig.R.arm;
        shoulder.rotation.set(-0.5 + 0.35 * go, 0, -0.16 - 1.95 * go);
        elbow.rotation.set(-1.0 + 0.85 * go, 0, 1.05 - go * (1.5 + 0.4 * sin(t * 6.5)));
        rig.head.rotation.z += 0.1 * go;
        paintSeen(0.12 + (ramp(s, 0.7, 1.3) - ramp(s, 4.6, 5.2)) * (2.3 + 0.35 * sin(t * 6.5 - 1.2)));
        painter.renew(seen);
      },
    };
  },

  jump(wifi) {
    const g = new Node();
    const k = kit(g);
    const colors = ["#d9603c", "#40568f", "#f2c14e", "#5fa06a", "#fffaf0"];
    for (let i = 0; i < 46; i++) {
      const x = -1.75 + 3.5 * ((i * 0.618034) % 1);
      const y = 0.1 + 1.9 * ((i * 0.754878) % 1);
      /* None in front of him. */
      if (abs(x) < 0.42 && y < 1.75) continue;
      k.put(box(0.085, 0.048, 0.012, 0.004, 1), lit(colors[i % 5]), x, y, -0.3 + 0.5 * sin(i * 3.3), {
        rx: i,
        ry: i * 1.7,
        rz: i * 0.9,
        line: 0.007,
      });
    }
    /* The confetti falls in groups, because only a few things can move at once. */
    const groups = Array.from({ length: 12 }, () => free(new Node()));
    g.children.forEach((one, i) => groups[i % 12].add(one));
    g.children = groups;
    /* Three versions of the lines, shown in turn, make them flicker. */
    const backs = [0.5, 0.47, 0.53].map((x, i) => {
      const c = canvasOf(1500, 900);
      burst(wifi ? "#151145" : "#fbd98b", wifi ? "#2a1f66" : "#f3b35a", x, 0.5 + 0.02 * i)(c.getContext("2d"), 1500, 900);
      return c;
    });
    return {
      size: [1500, 900],
      camera: [0.1, -0.02, 4.7, [0, 1.02, 0]],
      flicker: true,
      back(c, w, h, t) {
        c.drawImage(backs[floor(t * 9) % 3], 0, 0);
      },
      root: g,
      who: { pose: "stand", at: [0, 0.3, 0], turn: 0.12, mood: "happy" },
      tick(t, { root, L, R }) {
        const high = abs(cos((PI * t) / 0.82));
        root.position.y = 0.3 * high;
        root.rotation.y = 0.12 + 0.12 * sin(t * 3.8);
        /* The higher he is, the more he pulls up his legs. */
        L.leg.hip.rotation.x = -0.25 - 0.75 * high;
        L.leg.knee.rotation.x = 0.5 + 1.25 * high;
        R.leg.knee.rotation.x = 0.35 + 0.6 * high;
        groups.forEach((one, i) => {
          const down = (t * (0.35 + 0.04 * (i % 4))) % 2.2;
          one.position.set(0.06 * sin(t * 2 + i) * min(1, t), down > 1.1 ? 2.2 - down : -down, 0);
        });
      },
      set({ head, spine, L, R }) {
        L.arm.shoulder.rotation.set(-0.15, 0, 2.55);
        L.arm.elbow.rotation.set(-0.1, 0, 0.35);
        R.arm.shoulder.rotation.set(-0.15, 0, -2.35);
        R.arm.elbow.rotation.set(-0.1, 0, -0.45);
        L.leg.hip.rotation.set(-1.0, 0.1, 0.12);
        L.leg.knee.rotation.x = 1.75;
        L.leg.ankle.rotation.x = 0.4;
        R.leg.hip.rotation.set(0.15, 0, -0.16);
        R.leg.knee.rotation.x = 0.95;
        R.leg.ankle.rotation.x = 0.5;
        spine.rotation.set(-0.08, 0, 0.05);
        head.rotation.set(-0.12, 0, 0.08);
      },
    };
  },

  /* Only somebody who looks at the empty panel. */
  empty() {
    return {
      size: [620, 860],
      camera: [0.12, 0.05, 4.3, [0, 0.8, 0]],
      back: null,
      ground: [[0, 0, 0.3]],
      who: { pose: "stand", at: [0, 0, 0], turn: PI + 0.5 },
      /* He turns around and waves. */
      tick(t, rig) {
        rig.root.rotation.y = PI + 0.5 + (PI - 0.35) * ramp(t, 0.35, 1.05);
        if (t > 1.05) animate(rig, "wave", 0.62 + (t - 1.05) * 2.3);
      },
    };
  },
};

/* ---------- Drawing ---------- */
const spot = pack(ink(disc(1, 40).turnX(-PI / 2), toon("#3a2c44", { alpha: 0.18, flat: 1 }), 0));
const { rig } = hero;
const limbs = [rig.hips, rig.spine, rig.neck, rig.head, ...[rig.L, rig.R].flatMap((s) => [...Object.values(s.arm), ...Object.values(s.leg)])];

/* Everything about a panel that has to be made only once. */
export function makePanel(name, wifi) {
  const s = PANELS[name](wifi);
  const [w, h] = s.size;
  const [turn, height, distance, target] = s.camera;
  const t = new Vec(...target);
  s.wifi = wifi;
  s.eye = new Eye(24, w / h);
  s.eye.look(t.clone().add(new Vec(sin(turn) * cos(height), sin(height), cos(turn) * cos(height)), distance), t);
  s.held = strike(s.who.pose).held;
  s.set?.(rig);
  s.pose = limbs.map((n) => [n, n.rotation.clone(), n.position.clone()]);
  s.trees = [s.root, s.own].map((tree) => tree && { tree, drawing: pack(tree) });
  if (s.back && !s.flicker) {
    s.still = canvasOf(w, h);
    s.back(s.still.getContext("2d"), w, h, 0);
  }
  return s;
}

/* Draws a panel to a 2D canvas of its size, t seconds after it began to move. */
export function paintPanel(painter, s, c, t = 0) {
  const [w, h] = s.size;
  const { eye, wifi, room } = s;
  hero.setMood(s.who.mood === "calm" && t % 3.3 > 3.14 ? "blink" : s.who.mood || "happy");
  for (const [n, r, p] of s.pose) {
    n.rotation.copy(r);
    n.position.copy(p);
  }
  hero.root.position.set(...s.who.at);
  hero.root.rotation.set(0, s.who.turn, 0);
  s.tick(t, rig, painter);
  const pose = hero.pose();
  const drawing = room && furnish(room);
  for (const wall of room?.walls || []) {
    const [nx, nz] = wall.inward;
    wall.visible = (eye.position.x + (nx * room.w) / 2) * nx + (eye.position.z + (nz * room.d) / 2) * nz > 0;
  }
  const { width, height } = painter.canvas;
  const [pw, ph] = s.thermal ? [640, 496] : [w, h];
  if (width !== pw || height !== ph) painter.resize(pw, ph);
  painter.begin(eye);
  const light = room?.light || [-0.413, 0.661, 0.62];
  painter.vector(
    "uLight",
    light.map((v) => v / hypot(...light))
  );
  painter.vector("uSource", room?.tx || [-1.6, 0.9, 1.2]);
  painter.color("uShade", s.shade || room?.shade || "#b9a3bd");
  painter.color("uTint", s.tint || room?.tint || "#ffffff");
  painter.number("uTime", 0.7 + t);
  painter.number("uReveal", 0);
  painter.number("uReach", 0);
  if (s.thermal) return thermal(painter, c, s, t);
  const [root, own] = s.trees;
  root?.tree.settle();
  own?.tree.settle();
  if (own) painter.draw(own.drawing);
  painter.number("uReach", wifi ? 99 : 0);
  if (s.fresh) {
    const once = pack(s.fresh);
    painter.draw(once);
    painter.forget(once);
  }
  if (drawing) painter.draw(drawing);
  if (root) painter.draw(root.drawing);
  drawHero(painter);
  if (s.held) painter.draw(s.held, { matrices: hero.root.world });
  const [x, y, z] = [hero.root.position.x, s.who.at[1], hero.root.position.z];
  const ground = s.ground || (room ? [[x, z, 0.27, 0.022]] : []);
  if (!wifi) for (const [a, b, r, up = y + 0.004] of ground) painter.draw(spot, { clear: true, matrices: at([a, up, b], r) });
  if (root) painter.draw(root.drawing, { clear: true });
  drawHero(painter, true);
  if (wifi) drawSkeleton(painter, pose);
  if (s.still) c.drawImage(s.still, 0, 0);
  else if (s.back) s.back(c, w, h, t);
  else c.clearRect(0, 0, w, h);
  c.drawImage(painter.canvas, 0, 0);
}

/* What a thermal camera of 80 by 62 pixels makes of it: warm skin, cooler clothes, a cold floor, and noise. */
let steps = null;
function thermal(painter, c, s, t) {
  const [W, H] = [80, 62];
  const [w, h] = s.size;
  drawHero(painter);
  drawHero(painter, true);
  steps ??= [canvasOf(320, 248), canvasOf(160, 124), canvasOf(W, H)];
  /* Halve it step by step, so that no pixel is skipped. */
  let from = painter.canvas;
  for (const next of steps) {
    const q = next.getContext("2d", { willReadFrequently: next.width === W });
    q.clearRect(0, 0, next.width, next.height);
    q.drawImage(from, 0, 0, next.width, next.height);
    from = next;
  }
  const q = from.getContext("2d");
  const image = q.getImageData(0, 0, W, H);
  const d = image.data;
  const box = [W, H, 0, 0];
  let seed = 7 + floor(t * 9) * 97;
  const noise = () => (seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5;
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 4;
      const cover = d[i + 3] / 255;
      const [r, g, b] = [d[i], d[i + 1], d[i + 2]];
      if (cover > 0.5) [box[0], box[1], box[2], box[3]] = [min(box[0], x), min(box[1], y), max(box[2], x + 1), max(box[3], y + 1)];
      const skin = r > 190 && r - b > 34 && g > 135;
      const hot = skin ? 0.97 : r > g * 1.4 ? 0.74 : 0.56;
      const cold = 0.13 + 0.05 * sin(x * 0.09 + 1) + 0.04 * sin(y * 0.13) + 0.05 * (y / H);
      const v = cold + (hot - cold) * cover + noise() * 0.075;
      const k = floor(max(0, min(0.999, v)) * 256) * 3;
      d.set([LUT[k], LUT[k + 1], LUT[k + 2], 255], i);
    }
  q.putImageData(image, 0, 0);
  c.imageSmoothingEnabled = false;
  c.drawImage(from, 0, 0, w, h);
  if (!s.fallen) return;
  /* the corners that the detector draws */
  const size = w / W;
  const [x0, y0, x1, y1] = box.map((v, i) => (v + (i < 2 ? -3 : 3)) * size);
  c.strokeStyle = "#ff5b45";
  c.lineWidth = 7;
  for (const [x, y, dx, dy] of [
    [x0, y0, 1, 1],
    [x1, y0, -1, 1],
    [x0, y1, 1, -1],
    [x1, y1, -1, -1],
  ])
    line(c, [x + dx * 70, y], [x, y], [x, y + dy * 60]);
}
