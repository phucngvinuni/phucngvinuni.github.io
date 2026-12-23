/* The poses of the character in the page heads, and how each one is looked at.
   sprites.js draws them to files, and host.js makes them move. */
import { Eye, Node, Vec, at, box, cylinder, ink, pack, toon, torus } from "./ink.js";
import { router } from "./rooms.js";
import { animate } from "./character.js";
import { drawHero, drawSkeleton, getHero } from "./stage.js";

const { PI, sin, cos, min } = Math;
const hero = getHero();

/* camera: turn, height, distance and the height it looks at. frame: the part of the picture that is kept. */
export const WIDTH = 1500;
export const HEIGHT = 1000;
const VIEWS = {
  read: { camera: [0.5, 0.12, 4.3, 0.79], frame: [510, 80, 921, 946] },
  build: { camera: [-0.45, 0.14, 4.3, 0.79], frame: [572, 73, 958, 945], mood: "happy" },
  cv: { camera: [0.3, 0.06, 4.3, 0.84], frame: [474, 98, 927, 975], mood: "happy" },
  news: { camera: [-0.75, 0.05, 4.3, 0.79], frame: [568, 79, 1031, 949], mood: "wow" },
  think: { camera: [0.35, 0.08, 4.3, 0.79], frame: [571, 74, 930, 947] },
  stand: { camera: [0.25, 0.05, 4.3, 0.84], frame: [568, 99, 928, 975] },
  wave: { camera: [0.2, 0.06, 4.3, 0.84], frame: [535, 100, 904, 975], mood: "happy" },
  bow: { camera: [-0.6, 0.05, 4.3, 0.75], frame: [637, 131, 1049, 921], mood: "happy" },
  lost: { camera: [0.4, 0.3, 4.3, 0.62], frame: [521, 166, 901, 838], mood: "wow" },
};

const place = (node, x, y, z, rx = 0, ry = 0, rz = 0) => {
  node.position.set(x, y, z);
  node.rotation.set(rx, ry, rz);
  return node;
};
const part = (shape, color, line = 0.007) => ink(shape, toon(color, { body: true }), line);
const slab = (w, h, d, color) => part(box(w, h, d, min(w, h, d) / 2.2, 3), color);
const both = (f) => {
  f(hero.rig.L.arm, 1);
  f(hero.rig.R.arm, -1);
};

/* Each pose moves the joints and returns what the character holds. */
const POSES = {
  stand() {},
  read({ head, spine }) {
    both((a, s) => {
      a.shoulder.rotation.set(-0.75, 0, s * 0.12);
      a.elbow.rotation.set(-0.95, 0, -s * 0.38);
    });
    head.rotation.x = 0.2;
    spine.rotation.x = 0.04;
    const book = new Node();
    for (const k of [-1, 1])
      book.add(
        place(slab(0.2, 0.27, 0.018, "#40568f"), k * 0.098, 0, 0, 0, -k * 0.32),
        place(slab(0.185, 0.25, 0.022, "#fffaf0"), k * 0.095, 0.004, -0.018, 0, -k * 0.32)
      );
    return place(book, 0, 0.77, 0.385, 0.5);
  },
  build({ head, L }) {
    both((a, s) => {
      a.shoulder.rotation.set(-0.62, 0, s * 0.04);
      a.elbow.rotation.set(-0.8, 0, -s * 0.3);
    });
    head.rotation.set(0.1, 0, 0.06);
    L.leg.hip.rotation.x = -0.12;
    const held = place(router("#ff8a4c"), 0, 0.66, 0.36);
    held.size = 1.4;
    return held;
  },
  cv({ head, L, R }) {
    R.arm.shoulder.rotation.set(-0.12, 0, -2.15);
    R.arm.elbow.rotation.set(-0.1, 0, -0.5);
    L.arm.shoulder.rotation.set(0.3, 0, 0.75);
    L.arm.elbow.rotation.set(-0.2, 0, -1.75);
    head.rotation.z = 0.07;
    hero.root.settle();
    const hand = R.arm.wrist.out(0, -0.04, 0.02);
    return new Node().add(
      place(part(cylinder(0.036, 0.036, 0.3, 20), "#fffaf0"), ...hand, 0, 0, 1.15),
      place(part(cylinder(0.039, 0.039, 0.05, 20), "#40568f", 0.004), ...hand, 0, 0, 1.15)
    );
  },
  news({ head, spine, L, R }) {
    R.arm.shoulder.rotation.set(-1.55, 0, -0.1);
    R.arm.elbow.rotation.set(-0.75, 0, 0.42);
    L.arm.shoulder.rotation.set(-0.1, 0, 0.7);
    L.arm.elbow.rotation.set(-0.2, 0, -1.7);
    spine.rotation.x = -0.05;
    head.rotation.x = -0.1;
    hero.root.settle();
    const [x, y, z] = R.arm.wrist.out(0, -0.03, 0);
    const rim = torus(0.15, 0.014, 10, 30)
      .turnX(PI / 2)
      .move(0, 0.15, 0);
    const horn = new Node().add(part(cylinder(0.15, 0.04, 0.3, 28), "#fffaf0"), part(rim, "#d9603c", 0.005));
    return place(horn, x + 0.05, y + 0.05, z + 0.11, 1.25);
  },
  think({ head, L, R }) {
    L.arm.shoulder.rotation.set(-1.02, 0, -0.16);
    L.arm.elbow.rotation.set(-1.95, 0, -0.42);
    R.arm.shoulder.rotation.set(-0.5, 0, -0.16);
    R.arm.elbow.rotation.set(-1.0, 0, 1.05);
    head.rotation.set(-0.06, -0.1, -0.1);
    R.leg.hip.rotation.x = -0.1;
  },
  bow({ head, spine, hips }) {
    both((a, s) => {
      a.shoulder.rotation.set(-0.5, 0, s * 0.1);
      a.elbow.rotation.set(-0.5, 0, -s * 0.55);
    });
    spine.rotation.x = 0.62;
    head.rotation.x = 0.1;
    hips.position.z = -0.05;
  },
  lost({ head }) {
    animate(hero.rig, "crouch", PI / 0.62);
    both((a, s) => {
      a.shoulder.rotation.set(-1.2, 0, s * 0.1);
      a.elbow.rotation.set(-1.0, 0, -s * 0.5);
    });
    head.rotation.set(-0.32, 0, 0.12);
  },
  wave() {
    animate(hero.rig, "wave", 0.62);
  },
};

/* Puts the character in a pose. Returns what it holds, and the camera. */
export function strike(name) {
  animate(hero.rig, "stand", 0);
  hero.root.position.set(0, 0, 0);
  hero.root.rotation.set(0, 0, 0);
  const { camera, frame, mood = "calm" } = VIEWS[name];
  hero.setMood(mood);
  const held = POSES[name](hero.rig);
  const [turn, height, distance, y] = camera;
  const eye = new Eye(24, WIDTH / HEIGHT);
  const target = new Vec(0, y, 0);
  eye.look(target.clone().add(new Vec(sin(turn) * cos(height), sin(height), cos(turn) * cos(height)), distance), target);
  return { held: held && pack(new Node().add(held)), eye, frame, mood };
}

export function paintPose(painter, { eye, held }, wifi, time = 0.7, lift = 0) {
  const pose = hero.pose();
  painter.begin(eye);
  painter.vector("uSource", [-1.6, 0.9, 1.2]);
  painter.vector("uLight", [-0.413, 0.661, 0.62]);
  painter.color("uShade", "#b9a3bd");
  painter.color("uTint", "#ffffff");
  painter.number("uReach", wifi ? 99 : 0);
  painter.number("uTime", time);
  painter.number("uReveal", 0);
  drawHero(painter);
  if (held) painter.draw(held, { matrices: at([0, lift, 0]) });
  drawHero(painter, true);
  if (wifi) drawSkeleton(painter, pose);
}
