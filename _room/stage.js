/* The world (three rooms and the character) and a stage that draws it to one canvas.
   Two stages can share the world: each sets the scene up again before it draws. */
import * as THREE from "three";
import { shared, toon } from "./toon.js";
import { buildCharacter, animate, EDGES } from "./character.js";
import { buildRooms } from "./rooms.js";
import { distance } from "./channel.js";

const { sin, cos, max, min, hypot, atan2, tan, PI } = Math;
export const FAR = 7;

let world;
export function getWorld() {
  if (world) return world;
  const scene = new THREE.Scene();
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
  const pulseMaterial = new THREE.MeshBasicMaterial({ color: "#ff8a4c" });
  const many = (n, geometry, material, order) =>
    Array.from({ length: n }, () => {
      const m = new THREE.Mesh(geometry, material);
      m.renderOrder = order;
      scene.add(m);
      return m;
    });
  const bones = many(EDGES.length, new THREE.CylinderGeometry(0.011, 0.011, 1, 8), boneMaterial, 10);
  const dots = many(17, new THREE.SphereGeometry(0.026, 14, 10), jointMaterial, 11);
  const pulses = many(5, new THREE.SphereGeometry(0.021, 12, 10), pulseMaterial, 0);
  world = { scene, rooms, hero, shadow, bones, dots, pulses };
  return world;
}

/* Where the character is and how it stands, for one instant. s = { phase, along } */
export function place(room, motion, s, facing) {
  const { hero } = getWorld();
  const [a, b] = room.path;
  const x = room.centre[0] + a * cos(s.along);
  const z = room.centre[1] + b * sin(s.along);
  animate(hero.rig, motion, s.phase);
  hero.root.position.set(x, 0, z);
  hero.root.rotation.y = motion === "walk" ? atan2(-a * sin(s.along), b * cos(s.along)) : facing;
  return [x, z];
}
export function advance(room, motion, s, dt) {
  if (motion === "walk") {
    const [a, b] = room.path;
    s.phase += dt * 4.3;
    s.along += (dt * 0.6) / hypot(a * sin(s.along), b * cos(s.along));
  } else s.phase += dt * (motion === "wave" ? 2.3 : 2.6);
}

const right = new THREE.Vector3();
const up = new THREE.Vector3();
const corner = new THREE.Vector3();
const a3 = new THREE.Vector3();
const b3 = new THREE.Vector3();
const Y = new THREE.Vector3(0, 1, 0);

export class Stage {
  /* reveal: the wave uncovers the painted room and the person instead of the Wi-Fi view */
  constructor(canvas, { reveal = false } = {}) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "low-power" });
    this.canvas = canvas;
    this.world = getWorld();
    this.camera = new THREE.PerspectiveCamera(22, 1, 1, 60);
    this.look = new THREE.Vector3();
    this.reveal = reveal;
    this.distance = 12;
    this.yaw = 0.5;
    this.pitch = 0.4;
    this.turn = null;
    this.reach = 0;
    this.clock = 0;
    this.motion = "walk";
    this.at = { phase: 0.9, along: -0.55 };
    this.room = this.world.rooms.lab;
  }
  get facing() {
    return this.turn ?? this.yaw * 0.7;
  }
  setRoom(name) {
    this.room = this.world.rooms[name];
    this.distance = 12;
  }
  resize() {
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    if (!w || !h) return false;
    this.renderer.setPixelRatio(min(2, devicePixelRatio || 1));
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    return true;
  }
  /* Frame the whole room, whatever the angle and the shape of the canvas. */
  aim() {
    const { camera, look, room, yaw, pitch } = this;
    const dir = new THREE.Vector3(sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch));
    look.set(0, 0.8, 0);
    for (let k = 0; k < 5; k++) {
      camera.position.copy(look).addScaledVector(dir, this.distance);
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
      const half = tan((camera.fov * PI) / 360) * this.distance;
      right.setFromMatrixColumn(camera.matrixWorld, 0);
      up.setFromMatrixColumn(camera.matrixWorld, 1);
      look.addScaledVector(right, ((x0 + x1) / 2) * half * camera.aspect).addScaledVector(up, ((y0 + y1) / 2) * half);
      this.distance *= max((x1 - x0) / 2, (y1 - y0) / 2) / 0.985;
    }
    for (const w of room.walls) {
      const n = w.userData.normal;
      const dx = camera.position.x + (n.x * room.w) / 2;
      const dz = camera.position.z + (n.z * room.d) / 2;
      w.visible = dx * n.x + dz * n.z > 0;
    }
  }
  /* The transmitter in page pixels, so that a wave on the page can start there. */
  source() {
    const box = this.canvas.getBoundingClientRect();
    corner.set(...this.room.tx).project(this.camera);
    return [box.left + ((corner.x + 1) / 2) * box.width, box.top + ((1 - corner.y) / 2) * box.height];
  }
  draw() {
    if (!this.canvas.width) return;
    const { room, reach, clock, reveal } = this;
    const { scene, rooms, hero, shadow, bones, dots, pulses } = this.world;
    for (const r of Object.values(rooms)) r.group.visible = r === room;
    shared.uSource.value.set(...room.tx);
    shared.uLight.value.set(...room.light).normalize();
    shared.uShade.value.set(room.shade);
    shared.uTint.value.set(room.tint);
    shared.uReach.value = reach;
    shared.uTime.value = clock;
    shared.uReveal.value = reveal ? 1 : 0;
    const someone = this.motion !== "empty";
    hero.root.visible = someone;
    const [x, z] = place(room, someone ? this.motion : "walk", this.at, this.facing);
    const pose = hero.pose();
    shadow.position.set(x, 0.022, z);
    shadow.visible = someone && (!reveal || distance([x, 0, z], room.tx) < reach);
    const seen = pose.map((v) => someone && !reveal && distance(v, room.tx) < reach);
    dots.forEach((m, i) => {
      m.visible = seen[i] && i !== 9;
      m.position.set(...pose[i]);
    });
    bones.forEach((m, i) => {
      const [a, b] = EDGES[i];
      m.visible = seen[a] && seen[b];
      a3.set(...pose[a]);
      b3.set(...pose[b]);
      m.position.copy(a3).add(b3).multiplyScalar(0.5);
      b3.sub(a3);
      m.scale.set(1, max(0.001, b3.length()), 1);
      m.quaternion.setFromUnitVectors(Y, b3.normalize());
    });
    [10, 13, 16, 3, 7].forEach((j, n) => {
      const m = pulses[n];
      m.visible = !reveal;
      const l1 = distance(room.tx, pose[j]);
      const l2 = distance(pose[j], room.rx);
      const s = ((clock * 0.36 + n * 0.2) % 1) * (l1 + l2);
      const [from, to, u] = s < l1 ? [room.tx, pose[j], s / l1] : [pose[j], room.rx, (s - l1) / l2];
      m.position.set(from[0] + (to[0] - from[0]) * u, from[1] + (to[1] - from[1]) * u, from[2] + (to[2] - from[2]) * u);
    });
    this.aim();
    this.renderer.render(scene, this.camera);
  }
}
