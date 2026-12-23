import * as THREE from "three";
import { shared } from "./toon.js";
import { buildCharacter, animate, EDGES } from "./character.js";
import { buildRooms } from "./rooms.js";
const r = new THREE.WebGLRenderer({ canvas: document.querySelector("#c"), antialias: true, alpha: true, preserveDrawingBuffer: true });
r.setSize(1500, 1000, false);
const s = new THREE.Scene();
const ch = buildCharacter();
const rooms = buildRooms();
for (const k in rooms) {
  rooms[k].group.visible = false;
  s.add(rooms[k].group);
}
s.add(ch.root);
const cam = new THREE.PerspectiveCamera(24, 1.5, 0.1, 60);
const cam_ = cam;
window.shot = (o) => {
  for (const k in rooms) rooms[k].group.visible = k === o.room;
  const R = rooms[o.room];
  if (R) {
    shared.uSource.value.set(...R.tx);
    shared.uLight.value.set(...R.light).normalize();
    shared.uShade.value.set(R.shade);
    shared.uTint.value.set(R.tint);
    ch.root.position.set(R.centre[0], 0, R.centre[1]);
  } else ch.root.position.set(0, 0, 0);
  shared.uReach.value = o.reach || 0;
  shared.uTime.value = 1;
  animate(ch.rig, o.kind || "walk", o.t || 0);
  ch.setMood(o.mood || "calm");
  ch.root.rotation.y = o.turn || 0;
  if (window.sprite) window.clearProp();
  const [az, el, dist] = o.cam;
  const c = o.look || [0, 0.8, 0];
  cam.position.set(c[0] + dist * Math.sin(az) * Math.cos(el), c[1] + dist * Math.sin(el), c[2] + dist * Math.cos(az) * Math.cos(el));
  cam.lookAt(...c);
  if (R)
    for (const w of R.walls) {
      const p = new THREE.Vector3().subVectors(
        cam.position,
        new THREE.Vector3((-w.userData.normal.x * R.w) / 2, 1, (-w.userData.normal.z * R.d) / 2)
      );
      w.visible = p.dot(w.userData.normal) > 0;
    }
  r.render(s, cam);
};

import { toon, ink } from "./toon.js";
import { router } from "./rooms.js";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
const prop = new THREE.Group();
s.add(prop);
const rb = (w, h, d, c, x, y, z) => {
  const m = ink(new RoundedBoxGeometry(w, h, d, 3, Math.min(w, h, d) / 2.2), toon(c, { body: true }), 0.007, true);
  m.position.set(x, y, z);
  return m;
};
window.clearProp = () => prop.clear();
/* The skeleton that the Wi-Fi view shows. */
const skeleton = new THREE.Group();
s.add(skeleton);
function drawSkeleton() {
  const at = ch.pose().map((v) => new THREE.Vector3(...v));
  for (const [a, b] of EDGES) {
    const m = new THREE.Mesh(
      new THREE.CylinderGeometry(0.0105, 0.0105, at[a].distanceTo(at[b]) || 0.001, 8),
      new THREE.MeshBasicMaterial({ color: "#fff3dc", depthTest: false, transparent: true })
    );
    m.position.copy(at[a]).add(at[b]).multiplyScalar(0.5);
    m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), at[b].clone().sub(at[a]).normalize());
    m.renderOrder = 10;
    skeleton.add(m);
  }
  at.forEach((v, i) => {
    if (i === 9) return;
    const m = new THREE.Mesh(
      new THREE.SphereGeometry(0.024, 14, 10),
      new THREE.MeshBasicMaterial({ color: "#ff9a52", depthTest: false, transparent: true })
    );
    m.position.copy(v);
    m.renderOrder = 11;
    skeleton.add(m);
  });
}
window.sprite = (name, cam, wifi) => {
  for (const k in rooms) rooms[k].group.visible = false;
  prop.clear();
  skeleton.clear();
  shared.uReach.value = wifi ? 99 : 0;
  shared.uTime.value = 0.7;
  shared.uSource.value.set(-1.6, 0.9, 1.2);
  shared.uTint.value.set("#ffffff");
  shared.uShade.value.set("#b9a3bd");
  shared.uLight.value.set(-0.5, 0.8, 0.75).normalize();
  const g = ch.rig,
    A = g.L.arm,
    B = g.R.arm;
  animate(g, "stand", 0);
  ch.root.position.set(0, 0, 0);
  ch.root.rotation.y = 0;
  ch.setMood("calm");
  const both = (f) => {
    f(A, 1);
    f(B, -1);
  };
  if (name === "read") {
    both((a, s) => {
      a.shoulder.rotation.set(-0.75, 0, s * 0.12);
      a.elbow.rotation.set(-0.95, 0, -s * 0.38);
    });
    g.head.rotation.x = 0.2;
    g.spine.rotation.x = 0.04;
    const b = new THREE.Group();
    for (const k of [-1, 1]) {
      const c = rb(0.2, 0.27, 0.018, "#40568f", k * 0.098, 0, 0);
      c.rotation.y = -k * 0.32;
      b.add(c);
      const p = rb(0.185, 0.25, 0.022, "#fffaf0", k * 0.095, 0.004, -0.018);
      p.rotation.y = -k * 0.32;
      b.add(p);
    }
    b.position.set(0, 0.77, 0.385);
    b.rotation.x = 0.5;
    prop.add(b);
  }
  if (name === "build") {
    both((a, s) => {
      a.shoulder.rotation.set(-0.62, 0, s * 0.04);
      a.elbow.rotation.set(-0.8, 0, -s * 0.3);
    });
    g.head.rotation.set(0.1, 0, 0.06);
    g.L.leg.hip.rotation.x = -0.12;
    const r = router("#ff8a4c");
    r.scale.setScalar(1.4);
    r.position.set(0, 0.66, 0.36);
    prop.add(r);
    ch.setMood("happy");
  }
  if (name === "cv") {
    B.shoulder.rotation.set(-0.12, 0, -2.15);
    B.elbow.rotation.set(-0.1, 0, -0.5);
    A.shoulder.rotation.set(0.3, 0, 0.75);
    A.elbow.rotation.set(-0.2, 0, -1.75);
    g.head.rotation.z = 0.07;
    ch.setMood("happy");
    ch.root.updateMatrixWorld(true);
    const v = B.wrist.localToWorld(new THREE.Vector3(0, -0.04, 0.02));
    const roll = ink(new THREE.CylinderGeometry(0.036, 0.036, 0.3, 20), toon("#fffaf0", { body: true }), 0.007, true);
    roll.position.copy(v);
    roll.rotation.z = 1.15;
    prop.add(roll);
    const band = ink(new THREE.CylinderGeometry(0.039, 0.039, 0.05, 20), toon("#40568f", { body: true }), 0.004, true);
    band.position.copy(v);
    band.rotation.z = 1.15;
    prop.add(band);
  }
  if (name === "news") {
    B.shoulder.rotation.set(-1.55, 0, -0.1);
    B.elbow.rotation.set(-0.75, 0, 0.42);
    A.shoulder.rotation.set(-0.1, 0, 0.7);
    A.elbow.rotation.set(-0.2, 0, -1.7);
    g.spine.rotation.x = -0.05;
    g.head.rotation.x = -0.1;
    ch.setMood("wow");
    const cone = ink(new THREE.CylinderGeometry(0.15, 0.04, 0.3, 28, 1), toon("#fffaf0", { body: true }), 0.007, true);
    const rim = ink(
      new THREE.TorusGeometry(0.15, 0.014, 10, 30).rotateX(Math.PI / 2).translate(0, 0.15, 0),
      toon("#d9603c", { body: true }),
      0.005,
      true
    );
    const m = new THREE.Group();
    m.add(cone, rim);
    ch.root.updateMatrixWorld(true);
    m.position.copy(B.wrist.localToWorld(new THREE.Vector3(0, -0.03, 0))).add(new THREE.Vector3(0.05, 0.05, 0.11));
    m.rotation.set(1.25, 0, 0);
    prop.add(m);
  }
  if (name === "think") {
    A.shoulder.rotation.set(-1.02, 0, -0.16);
    A.elbow.rotation.set(-1.95, 0, -0.42);
    B.shoulder.rotation.set(-0.5, 0, -0.16);
    B.elbow.rotation.set(-1.0, 0, 1.05);
    g.head.rotation.set(-0.06, -0.1, -0.1);
    g.R.leg.hip.rotation.x = -0.1;
  }
  if (name === "bow") {
    both((a, s) => {
      a.shoulder.rotation.set(-0.5, 0, s * 0.1);
      a.elbow.rotation.set(-0.5, 0, -s * 0.55);
    });
    g.spine.rotation.x = 0.62;
    g.head.rotation.x = 0.1;
    g.hips.position.z = -0.05;
    ch.setMood("happy");
  }
  if (name === "lost") {
    animate(g, "crouch", Math.PI / 0.62);
    both((a, s) => {
      a.shoulder.rotation.set(-1.2, 0, s * 0.1);
      a.elbow.rotation.set(-1.0, 0, -s * 0.5);
    });
    ch.setMood("wow");
    g.head.rotation.x = -0.32;
    g.head.rotation.z = 0.12;
  }
  if (wifi) drawSkeleton();
  const [az, el, dist, y] = cam;
  cam_.position.set(dist * Math.sin(az) * Math.cos(el), y + dist * Math.sin(el), dist * Math.cos(az) * Math.cos(el));
  cam_.lookAt(0, y, 0);
  r.render(s, cam_);
};
window.ready = 1;
