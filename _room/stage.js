/* The world (three rooms and the character) and a stage that draws it to one canvas.
   Two stages can share the world: each sets the scene up again before it draws. */
import { Eye, Node, Painter, Vec, along, at, cylinder, disc, ink, pack, sphere, toon } from "./ink.js";
import { buildCharacter, animate, EDGES } from "./character.js";
import { rooms } from "./places.js";
import { furnish } from "./rooms.js";
import { distance } from "./channel.js";

const { sin, cos, max, min, hypot, atan2 } = Math;
export const FAR = 7;

let hero;
export const getHero = () => (hero ??= buildCharacter());

/* The estimated skeleton and the pulses on their way: many copies of one shape, each with its own matrix. */
export const copies = (n, shape, color) => {
  const root = new Node();
  for (let i = 0; i < n; i++) {
    const one = ink(shape, toon(color), 0);
    one.joint = true;
    root.add(one);
  }
  return pack(root);
};
const NOWHERE = at([0, -9, 0], 0);
let parts;
const getParts = () =>
  (parts ??= {
    hero: pack(getHero().root),
    shadow: pack(
      ink(
        disc(0.24, 32)
          .turnX(-Math.PI / 2)
          .scale(1, 1, 0.86),
        toon("#3a2c44", { alpha: 0.26, flat: 1 }),
        0
      )
    ),
    bones: copies(EDGES.length, cylinder(0.011, 0.011, 1, 8), "#fff3dc"),
    dots: copies(17, sphere(0.026, 14, 10), "#ff9a52"),
    pulses: copies(5, sphere(0.021, 12, 10), "#ff8a4c"),
  });
/* pose: 17 points. seen: which of them to draw. The neck and the nose share a spot, so one dot is enough. */
export function drawSkeleton(painter, pose, seen = pose.map(() => true), { bones, dots } = getParts()) {
  painter.over(bones, [NOWHERE, ...EDGES.map(([a, b]) => (seen[a] && seen[b] ? along(pose[a], pose[b]) : NOWHERE))]);
  painter.over(dots, [NOWHERE, ...pose.map((p, i) => (seen[i] && i !== 9 ? at(p) : NOWHERE))]);
}
export function drawHero(painter, clear) {
  painter.draw(getParts().hero, { clear });
}

/* Where the character is and how it stands, for one instant. s = { phase, along } */
export function place(room, motion, s, facing) {
  const { root, rig } = getHero();
  const [a, b] = room.path;
  const x = room.centre[0] + a * cos(s.along);
  const z = room.centre[1] + b * sin(s.along);
  animate(rig, motion, s.phase);
  root.position.set(x, 0, z);
  root.rotation.y = motion === "walk" ? atan2(-a * sin(s.along), b * cos(s.along)) : facing;
  return [x, z];
}
export function advance(room, motion, s, dt) {
  if (motion === "walk") {
    const [a, b] = room.path;
    s.phase += dt * 4.3;
    s.along += (dt * 0.6) / hypot(a * sin(s.along), b * cos(s.along));
  } else s.phase += dt * (motion === "wave" ? 2.3 : 2.6);
}

export class Stage {
  /* reveal: the wave uncovers the painted room and the person instead of the Wi-Fi view */
  constructor(canvas, { reveal = false } = {}) {
    this.painter = new Painter(canvas);
    this.canvas = canvas;
    this.eye = new Eye(22);
    this.target = new Vec();
    this.reveal = reveal;
    this.distance = 12;
    this.yaw = 0.5;
    this.pitch = 0.4;
    this.turn = null;
    this.reach = 0;
    this.clock = 0;
    this.motion = "walk";
    this.at = { phase: 0.9, along: -0.55 };
    this.room = rooms.lab;
    this.sharp = 2;
    this.frames = 0;
  }
  /* Called with the length of every frame. A weak graphics chip gets a coarser picture after the first second. */
  pace(seconds) {
    this.spent = (this.frames++ ? this.spent : 0) + seconds;
    if (this.frames !== 30) return;
    this.frames = 0;
    if (this.spent > 1.1 && this.sharp > 1) {
      this.sharp = 1;
      this.resize();
    }
  }
  get facing() {
    return this.turn ?? this.yaw * 0.7;
  }
  setRoom(name) {
    this.room = rooms[name];
    this.distance = 12;
  }
  resize() {
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    if (!w || !h) return false;
    const sharp = min(this.sharp, devicePixelRatio || 1);
    this.painter.resize(Math.round(w * sharp), Math.round(h * sharp));
    this.eye.shape = w / h;
    this.aimed = null;
    return true;
  }
  /* Frame the whole room, whatever the angle and the shape of the canvas. */
  aim() {
    const { eye, target, room, yaw, pitch } = this;
    if (this.aimed?.room === room && this.aimed.yaw === yaw && this.aimed.pitch === pitch) return;
    this.aimed = { room, yaw, pitch };
    const back = new Vec(sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch));
    target.set(0, 0.8, 0);
    for (let k = 0; k < 5; k++) {
      eye.look(target.clone().add(back, this.distance), target);
      const xs = [];
      const ys = [];
      for (const sx of [-1, 1])
        for (const sz of [-1, 1])
          for (const y of [-0.17, room.h]) {
            const [px, py] = eye.project(sx * (room.w / 2 + 0.1), y, sz * (room.d / 2 + 0.1));
            xs.push(px);
            ys.push(py);
          }
      const [x0, x1, y0, y1] = [min(...xs), max(...xs), min(...ys), max(...ys)];
      const half = eye.half * this.distance;
      target.add(eye.right, ((x0 + x1) / 2) * half * eye.shape).add(eye.up, ((y0 + y1) / 2) * half);
      this.distance *= max((x1 - x0) / 2, (y1 - y0) / 2) / 0.985;
    }
  }
  /* The transmitter in page pixels, so that a wave on the page can start there. */
  source() {
    const box = this.canvas.getBoundingClientRect();
    const [x, y] = this.eye.project(...this.room.tx);
    return [box.left + ((x + 1) / 2) * box.width, box.top + ((1 - y) / 2) * box.height];
  }
  /* Everything before the first stroke: the camera, the light, and where the character stands. */
  begin() {
    const { room, reach, clock, reveal, painter, eye } = this;
    const furniture = furnish(room);
    this.aim();
    /* Walls between the camera and the room are left out. */
    for (const wall of room.walls) {
      const [nx, nz] = wall.inward;
      wall.visible = (eye.position.x + (nx * room.w) / 2) * nx + (eye.position.z + (nz * room.d) / 2) * nz > 0;
    }
    const spot = place(room, this.motion === "empty" ? "walk" : this.motion, this.at, this.facing);
    painter.begin(eye);
    painter.vector("uSource", room.tx);
    painter.vector(
      "uLight",
      room.light.map((v) => v / hypot(...room.light))
    );
    painter.color("uShade", room.shade);
    painter.color("uTint", room.tint);
    painter.number("uReach", reach);
    painter.number("uTime", clock);
    painter.number("uReveal", reveal ? 1 : 0);
    return { furniture, spot, pose: getHero().pose() };
  }
  /* Five pulses on their way from the transmitter to the body and on to the receiver. */
  drawPulses(pose) {
    const { room, clock, painter } = this;
    painter.draw(getParts().pulses, {
      plain: true,
      matrices: [
        NOWHERE,
        ...[10, 13, 16, 3, 7].map((j, n) => {
          const l1 = distance(room.tx, pose[j]);
          const l2 = distance(pose[j], room.rx);
          const s = ((clock * 0.36 + n * 0.2) % 1) * (l1 + l2);
          const [from, to, u] = s < l1 ? [room.tx, pose[j], s / l1] : [pose[j], room.rx, (s - l1) / l2];
          return at(from.map((v, i) => v + (to[i] - v) * u));
        }),
      ],
    });
  }
  draw() {
    if (!this.canvas.clientWidth) return;
    const { room, reach, reveal, painter } = this;
    const { shadow } = getParts();
    const someone = this.motion !== "empty";
    const { furniture, spot, pose } = this.begin();
    const [x, z] = spot;
    painter.draw(furniture);
    if (someone) drawHero(painter);
    if (!reveal) this.drawPulses(pose);
    if (!someone) return;
    if (!reveal || distance([x, 0, z], room.tx) < reach) painter.draw(shadow, { clear: true, matrices: at([x, 0.022, z]) });
    drawHero(painter, true);
    if (!reveal && reach)
      drawSkeleton(
        painter,
        pose,
        pose.map((v) => distance(v, room.tx) < reach)
      );
  }
  /* Drag, or use the arrow keys, to look around. */
  orbit(changed) {
    const { canvas } = this;
    const level = (v) => max(0.12, min(1.15, v));
    let drag = null;
    canvas.addEventListener("pointerdown", (e) => {
      if (!e.isPrimary || e.button !== 0) return;
      canvas.setPointerCapture(e.pointerId);
      drag = { x: e.clientX, y: e.clientY, yaw: this.yaw, pitch: this.pitch };
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!drag || !canvas.hasPointerCapture(e.pointerId)) return;
      this.yaw = drag.yaw - (e.clientX - drag.x) * 0.0075;
      if (e.pointerType === "mouse") this.pitch = level(drag.pitch + (e.clientY - drag.y) * 0.005);
      changed();
    });
    canvas.addEventListener("lostpointercapture", () => (drag = null));
    canvas.addEventListener("keydown", (e) => {
      const turn = { ArrowLeft: 0.12, ArrowRight: -0.12 }[e.key] || 0;
      const rise = { ArrowUp: 0.08, ArrowDown: -0.08 }[e.key] || 0;
      if (!turn && !rise) return;
      this.yaw += turn;
      this.pitch = level(this.pitch + rise);
      e.preventDefault();
      changed();
    });
  }
}
