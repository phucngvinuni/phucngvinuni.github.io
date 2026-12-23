/* Draws the still poses in assets/img/phuc. Open poses.html after "npm run poses" and call
   sprite("read", [0.5, 0.12, 4.3, 0.79]) for the painted one, or sprite(..., true) for the Wi-Fi view.
   The four numbers are the camera: turn, height, distance and the height it looks at. */
import { Eye, Node, Painter, Vec, box, cylinder, ink, pack, toon, torus } from "./ink.js";
import { router } from "./rooms.js";
import { animate } from "./character.js";
import { drawHero, drawSkeleton, getHero } from "./stage.js";

const { PI, sin, cos, min } = Math;
const painter = new Painter(document.querySelector("canvas"), true);
painter.resize(1500, 1000);
const hero = getHero();
const eye = new Eye(24, 1.5);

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
    hero.setMood("happy");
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
    hero.setMood("happy");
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
    hero.setMood("wow");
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
    hero.setMood("happy");
  },
  lost({ head }) {
    animate(hero.rig, "crouch", PI / 0.62);
    both((a, s) => {
      a.shoulder.rotation.set(-1.2, 0, s * 0.1);
      a.elbow.rotation.set(-1.0, 0, -s * 0.5);
    });
    hero.setMood("wow");
    head.rotation.set(-0.32, 0, 0.12);
  },
  wave() {
    animate(hero.rig, "wave", 0.62);
    hero.setMood("happy");
  },
};

window.sprite = (name, [turn, height, distance, y], wifi = false) => {
  animate(hero.rig, "stand", 0);
  hero.root.position.set(0, 0, 0);
  hero.root.rotation.set(0, 0, 0);
  hero.setMood("calm");
  const held = POSES[name](hero.rig);
  const pose = hero.pose();
  const target = new Vec(0, y, 0);
  eye.look(target.clone().add(new Vec(sin(turn) * cos(height), sin(height), cos(turn) * cos(height)), distance), target);
  painter.begin(eye);
  painter.vector("uSource", [-1.6, 0.9, 1.2]);
  painter.vector("uLight", [-0.413, 0.661, 0.62]);
  painter.color("uShade", "#b9a3bd");
  painter.color("uTint", "#ffffff");
  painter.number("uReach", wifi ? 99 : 0);
  painter.number("uTime", 0.7);
  painter.number("uReveal", 0);
  drawHero(painter);
  if (held) painter.draw(pack(new Node().add(held)));
  drawHero(painter, true);
  if (wifi) drawSkeleton(painter, pose);
};
window.ready = true;
