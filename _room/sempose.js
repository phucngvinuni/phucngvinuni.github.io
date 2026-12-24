/* The page of SemPose-Fi. The figure at the top: somebody walks through a room, a small computer turns the signal into
   codes, and a server far away draws the skeleton from the codes for the pose. In a new room the skeleton goes wrong until
   the computer has adapted. How wrong it looks is made up. The numbers are from the paper.
   Further down: the chart, which reads the table on the page, and the sum of what would be sent. */
import { Node, Vec, box, cylinder, ink, pack, sphere, toon, tube, along, at } from "./ink.js";
import { EDGES, animate as pose } from "./character.js";
import { figure, free, lit, ramp } from "./drawings.js";
import { Stage, advance, copies, getHero } from "./stage.js";
import { kit } from "./rooms.js";
import { rooms } from "./places.js";
import { $, TAU, animate, mix, reduced } from "./figure.js";

const { sin, cos, max, min, round, PI } = Math;
const YAW = 0.45;
const COLORS = { lab: "#5f86b8", bedroom: "#b5618b", corridor: "#3f9a8f" };
const [CODES, KEPT] = [6, 5];
const START = -1.35; // where on his way through the room he is at first
const LAND = 1.42;
const SERVER = 2.95;
const HOME = [SERVER - 0.2, 0.05, 0.1]; // where the skeleton stands
const wifi = () => document.documentElement.dataset.view === "wifi";

/* Three small islands in a row: the computer, 24.6 km of northern Vietnam, and the server. */
function islands() {
  const g = new Node();
  g.rotation.y = YAW;
  const k = kit(g);
  const edge = 0.012;
  k.put(cylinder(0.46, 0.48, 0.09, 44), "#e9dcc2", 0, -0.045, 0, { line: edge });
  k.box(0.5, 0.36, 0.36, "#d99a63", 0, 0, 0, { r: 0.02 });
  k.box(0.44, 0.03, 0.3, "#4f9a63", 0, 0.38, 0, { r: 0.012 });
  k.box(0.11, 0.028, 0.11, "#2d2a36", -0.05, 0.41, 0.01, { r: 0.006, line: 0.005 });
  k.box(0.07, 0.02, 0.05, "#2d2a36", -0.15, 0.41, -0.08, { r: 0.004, line: 0.004 });
  for (const z of [-0.1, -0.01, 0.08]) k.box(0.11, 0.07, 0.07, "#cfd4e2", 0.17, 0.41, z, { r: 0.006, line: 0.005 });

  k.box(1.36, 0.1, 0.94, "#b9895e", LAND, -0.1, 0, { r: 0.03, line: edge });
  k.box(1.33, 0.03, 0.91, "#a9d18c", LAND, -0.012, 0, { r: 0.012, line: 0 });
  const river = tube((t) => new Vec((t - 0.5) * 1.3, 0, 0.09 * sin(t * 7 + 0.6)), 26, 0.075, 10).scale(1, 0.1, 1);
  k.put(river, toon("#6fb6e2", { flat: 0.6 }), LAND, 0.02, 0.17, { line: 0 });
  [
    [-0.42, -0.24, 0.19, 0.3],
    [-0.16, -0.3, 0.15, 0.44],
    [0.1, -0.22, 0.2, 0.27],
    [0.38, -0.28, 0.17, 0.37],
  ].forEach(([x, z, wide, high], i) =>
    k.put(sphere(1, 24, 12, 0, TAU, 0, PI / 2).scale(wide, high, wide * 0.8), i % 2 ? "#5fa06a" : "#7dbb74", LAND + x, 0.012, z, { line: 0.008 })
  );
  for (const [x, z] of [
    [-0.24, 0.36],
    [-0.06, 0.38],
    [0.32, 0.35],
  ]) {
    k.box(0.11, 0.07, 0.09, "#fbf3e2", LAND + x, 0.015, z, { r: 0.004, line: 0.005 });
    k.put(cylinder(0.004, 0.088, 0.06, 4, { theta: PI / 4 }), "#c9694a", LAND + x, 0.115, z, { line: 0.005 });
  }
  for (const x of [-0.56, 0.56]) {
    k.cyl(0.01, 0.026, 0.7, "#fbf3e2", LAND + x, 0.01, 0.02, { line: 0.005 });
    for (const y of [0.16, 0.36, 0.54]) k.cyl(0.024 - y * 0.02, 0.026 - y * 0.02, 0.07, "#d9603c", LAND + x, y, 0.02, { line: 0 });
    k.ball(0.028, lit("#ff8a4c"), LAND + x, 0.73, 0.02, { line: 0.005 });
  }

  k.box(1.28, 0.1, 0.96, "#40568f", SERVER, -0.1, 0, { r: 0.03, line: edge });
  k.put(cylinder(0.4, 0.42, 0.05, 44), "#7f8fc7", HOME[0], 0.02, HOME[2], { line: 0.008 });
  k.box(0.34, 1.02, 0.42, "#40466b", SERVER + 0.42, 0, -0.18, { r: 0.02, line: edge });
  for (let i = 0; i < 4; i++) {
    k.box(0.27, 0.18, 0.02, "#6f7fb8", SERVER + 0.42, 0.08 + i * 0.235, 0.035, { r: 0.006, line: 0.005 });
    k.ball(0.014, lit(i === 1 ? "#ff8a4c" : "#8fe0a8"), SERVER + 0.51, 0.17 + i * 0.235, 0.048, { line: 0 });
  }
  return g;
}

/* Cubes of one color. The ones that are not needed have no size. */
function cubes(n, color) {
  const root = new Node();
  for (let i = 0; i < n; i++) root.add(free(ink(box(0.12, 0.12, 0.12, 0.014), lit(color), 0.009)));
  return { root, pack: pack(root) };
}

/* The room, with the three islands beside it or, on a phone, under it. */
class Route extends Stage {
  constructor(canvas) {
    super(canvas);
    this.yaw = YAW;
    this.pitch = 0.3;
    this.at.along = START;
    this.row = islands();
    this.packed = pack(this.row);
  }
  resize() {
    this.tall = this.canvas.clientHeight > this.canvas.clientWidth;
    return super.resize();
  }
  /* r goes to the right in the picture and f comes towards the reader. */
  floor(r, f, y = 0) {
    return [r * cos(YAW) + f * sin(YAW), y, f * cos(YAW) - r * sin(YAW)];
  }
  aim() {
    const { eye, target, room, yaw, pitch, tall, row } = this;
    if (this.aimed?.room === room && this.aimed.yaw === yaw && this.aimed.pitch === pitch) return;
    this.aimed = { room, yaw, pitch };
    /* The right edge of the room runs from its far corner to its near one. */
    const [w, d] = [room.w / 2 + 0.1, room.d / 2 + 0.1];
    const far = [w * cos(YAW) + d * sin(YAW), w * sin(YAW) - d * cos(YAW)];
    const near = [w * cos(YAW) - d * sin(YAW), w * sin(YAW) + d * cos(YAW)];
    const f = 0.95;
    const beside = far[0] + ((near[0] - far[0]) * (f - far[1])) / (near[1] - far[1]);
    row.position.set(...(tall ? this.floor(-1.58, 0, -2.45) : this.floor(beside + 0.62, f)));
    row.settle();
    const corners = [];
    for (const x of [-w, w]) for (const z of [-d, d]) for (const y of [-0.17, room.h]) corners.push([x, y, z]);
    for (const x of [-0.5, SERVER + 0.68]) for (const z of [-0.5, 0.5]) for (const y of [-0.36, 1.5]) corners.push(row.out(x, y, z));
    const back = new Vec(sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch));
    if (!this.placed) target.set(...(tall ? [0, -0.4, 0] : this.floor(2, 0, 0.7)));
    this.placed = true;
    for (let k = 0; k < 7; k++) {
      eye.look(target.clone().add(back, this.distance), target);
      const seen = corners.map((c) => eye.project(...c));
      const [x0, x1] = [min(...seen.map((p) => p[0])), max(...seen.map((p) => p[0]))];
      const [y0, y1] = [min(...seen.map((p) => p[1])), max(...seen.map((p) => p[1]))];
      const half = eye.half * this.distance;
      target.add(eye.right, ((x0 + x1) / 2) * half * eye.shape).add(eye.up, ((y0 + y1) / 2) * half);
      this.distance *= max((x1 - x0) / 2, (y1 - y0) / 2) / 0.985;
    }
  }
}

function startRoute(root) {
  const canvas = $("canvas", root);
  const pins = [...root.querySelectorAll(".pin")];
  const button = $("#adapt", root);
  const says = $("[role=status]", root);
  let stage;
  try {
    stage = new Route(canvas);
  } catch (err) {
    root.classList.add("still");
    return;
  }
  const { painter } = stage;
  const hero = getHero();
  const still = () => reduced.matches || painter.slow;

  /* How the model stands when it does not know better. */
  hero.root.position.set(0, 0, 0);
  hero.root.rotation.y = 0;
  pose(hero.rig, "stand", 0);
  const usual = hero.pose();

  const answer = figure(0.027, "#fff6e4", "#d9603c");
  const answers = [answer.sticks, answer.balls].map((n) => [n, pack(n)]);
  const truth = {
    paper: copies(EDGES.length, cylinder(0.01, 0.01, 1, 6), "#7a6d75"),
    wifi: copies(EDGES.length, cylinder(0.009, 0.009, 1, 6), "#a9bdff"),
  };
  const good = cubes(CODES, "#e8743f");
  const lost = cubes(CODES, "#9a92a6");
  const kept = Object.fromEntries(Object.entries(COLORS).map(([name, color]) => [name, cubes(KEPT, color)]));
  const beads = copies(4, sphere(0.021, 12, 10), "#ff8a4c");
  const nowhere = at([0, -9, 0], 0);

  let here = "lab";
  let progress = 0; // how far the computer has adapted to this room
  let adapting = false;
  let playing = !painter.slow;

  /* Where a joint ends up on the server. q is 0 when it is right and 1 when the room is new. */
  function guess(real, [x, z], q, t) {
    const [ox, oy, oz] = stage.row.out(...HOME);
    const facing = hero.root.rotation.y;
    const turn = q * (0.75 + 0.3 * sin(t * 0.8));
    const [c, s] = [cos(turn), sin(turn)];
    const [cf, sf] = [cos(facing), sin(facing)];
    return real.map(([px, py, pz], i) => {
      const [ux, uy, uz] = usual[i];
      const a = mix(px - x, ux * cf + uz * sf, 0.6 * q) + q * 0.1 * sin(t * 1.9 + i * 2.1);
      const y = mix(py, uy, 0.6 * q) + q * 0.05 * sin(t * 1.4 + i * 1.7);
      const b = mix(pz - z, uz * cf - ux * sf, 0.6 * q) + q * 0.1 * sin(t * 2.3 + i * 2.9) + q * 0.13 * y;
      return [ox + a * c + b * s, oy + y, oz + b * c - a * s];
    });
  }
  function draw() {
    const t = stage.clock;
    const night = wifi();
    stage.reach = night ? 99 : 0;
    stage.draw();
    const { row, eye, room } = stage;
    const real = hero.pose();
    const { x, z } = hero.root.position;
    const learned = here === "lab" ? 1 : ramp(progress, 0, 1);
    const q = here === "lab" ? 0.03 : mix(1, 0.24, learned);

    painter.color("uShade", "#b9a3bd");
    painter.color("uTint", "#ffffff");
    painter.draw(stage.packed);
    painter.number("uReach", 0);

    answer.follow(guess(real, [x, z], q, t));
    for (const [node, one] of answers) {
      node.settle();
      painter.draw(one);
    }
    /* The codes for the pose fly to the server. Some of them are wrong in a new room. */
    const wrong = here === "lab" ? 0 : round(4 * (1 - learned));
    for (let i = 0; i < CODES; i++) {
      const u = (0.08 + i / CODES + t * 0.2) % 1;
      const size = min(1, u * 9, (1 - u) * 9);
      const spot = row.out(mix(0.05, HOME[0], u), mix(0.55, 0.95, u) + 2.1 * u * (1 - u), mix(0, HOME[2], u));
      const bad = (i * 5) % CODES < wrong;
      [good, lost].forEach(({ root: g }, n) => {
        g.children[i].position.set(...spot);
        g.children[i].rotation.set(0.3 * sin(t + i), YAW + t * 0.6 + i, 0);
        g.children[i].size = n === +bad ? size : 0;
      });
    }
    /* The codes for the room stay. They take the color of the room that the computer knows. */
    for (let i = 0; i < KEPT; i++) {
      const a = (i / KEPT) * TAU + t * (adapting ? 2.6 : 0.7);
      const spot = row.out(0.43 * cos(a), 0.58 + 0.05 * sin(a * 2 + i), 0.43 * sin(a));
      const color = i < round(KEPT * learned) ? here : "lab";
      for (const [name, { root: g }] of Object.entries(kept)) {
        g.children[i].position.set(...spot);
        g.children[i].rotation.y = -a;
        g.children[i].size = name === color ? 0.8 : 0;
      }
    }
    for (const one of [good, lost, ...Object.values(kept)]) {
      if (!one.root.children.some((c) => c.size)) continue;
      one.root.settle();
      painter.draw(one.pack);
    }
    /* The signal runs from the receiver to the computer. The thin lines are the true pose. */
    const computer = row.out(0, 0.5, 0);
    const beadsAt = [0, 1, 2, 3].map((i) => {
      const u = (i / 4 + t * 0.45) % 1;
      return at(
        room.rx.map((v, k) => mix(v, computer[k], u) + (k === 1 ? 0.5 * u * (1 - u) : 0)),
        1.1
      );
    });
    painter.draw(beads, { plain: true, matrices: [nowhere, ...beadsAt] });
    const [ox, oy, oz] = row.out(...HOME);
    const line = real.map(([a, b, c]) => [a - x + ox, b + oy, c - z + oz]);
    if (q > 0.1)
      painter.draw(night ? truth.wifi : truth.paper, { plain: true, matrices: [nowhere, ...EDGES.map(([a, b]) => along(line[a], line[b]))] });

    [0, LAND, SERVER].forEach((r, i) => {
      const [px, py] = eye.project(...row.out(r, -0.2, 0.5));
      pins[i].style.left = `${((px + 1) / 2) * 100}%`;
      pins[i].style.top = `${((1 - py) / 2) * 100}%`;
    });
  }

  const words = JSON.parse($("script", root).textContent);
  function tell() {
    const state = here === "lab" ? "known" : adapting ? "adapting" : progress ? "adapted" : "new";
    says.textContent = words[state];
    button.disabled = here === "lab" || adapting;
    button.setAttribute("aria-pressed", String(here !== "lab" && progress > 0));
  }
  $(".choice", root).addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    for (const other of b.parentElement.children) other.setAttribute("aria-pressed", String(other === b));
    if (here === b.dataset.value) return;
    here = b.dataset.value;
    stage.setRoom(here);
    [progress, adapting] = [0, false];
    tell();
    draw();
  });
  button.addEventListener("click", () => {
    if (progress) progress = 0;
    else if (still() || !playing) progress = 1;
    else adapting = true;
    tell();
    draw();
  });
  stage.orbit(() => {
    stage.yaw = max(YAW - 0.45, min(YAW + 0.45, stage.yaw));
    stage.pitch = max(0.16, min(0.62, stage.pitch));
    draw();
  });
  canvas.addEventListener("webglcontextlost", (e) => {
    e.preventDefault();
    root.classList.add("still");
  });

  let first = true;
  let blink = 2.4;
  const go = animate(root, (dt) => {
    if (first || !dt) stage.resize();
    first = false;
    if (dt && playing) {
      stage.pace(dt);
      stage.clock += dt;
      advance(rooms[here], "walk", stage.at, dt);
      blink -= dt;
      hero.setMood(blink < 0.11 ? "blink" : "calm");
      if (blink < 0) blink = 2.2 + ((stage.clock * 7.3) % 2.4);
      if (adapting) {
        progress = min(1, progress + dt / 2.8);
        if (progress === 1) {
          adapting = false;
          tell();
        }
      }
    }
    draw();
    return playing;
  });
  const play = $(".play", root);
  play.hidden = still();
  play.addEventListener("click", () => {
    playing = !playing;
    if (!playing && adapting) [progress, adapting] = [1, false];
    play.textContent = playing ? "Pause" : "Play";
    tell();
    go();
  });
  tell();
  root.classList.add("ready");
}

/* ---------- The chart ---------- */
function startChart(root) {
  const rows = [...document.querySelectorAll("#numbers tbody tr")].map((tr) => ({
    name: $("th", tr).textContent.trim(),
    kind: tr.className,
    values: [...tr.querySelectorAll("td")].map((td) => td.textContent.split("±").map(Number)),
  }));
  const list = $("ol", root);
  const items = new Map(
    rows.map((row) => {
      const li = document.createElement("li");
      li.className = row.kind;
      li.innerHTML = "<span></span><i aria-hidden='true'><b></b><u></u></i><strong></strong>";
      li.firstChild.textContent = row.name;
      return [row, li];
    })
  );
  const pick = { protocol: 0, metric: 0 };
  function plot() {
    const column = pick.protocol * 2 + pick.metric;
    const full = pick.metric ? 70 : 400;
    const order = [...rows].sort((a, b) => (a.values[column][0] - b.values[column][0]) * (pick.metric ? -1 : 1));
    list.append(...order.map((row) => items.get(row)));
    for (const [row, li] of items) {
      const [mean, spread] = row.values[column];
      li.style.setProperty("--mean", mean / full);
      li.style.setProperty("--spread", spread / full);
      $("strong", li).textContent = `${mean.toFixed(1)} ± ${spread.toFixed(1)}`;
    }
    for (const p of root.querySelectorAll("[data-metric]")) p.hidden = +p.dataset.metric !== pick.metric;
  }
  for (const group of root.querySelectorAll(".choice"))
    group.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      for (const other of group.children) other.setAttribute("aria-pressed", String(other === b));
      pick[group.dataset.pick] = +b.dataset.value;
      plot();
    });
  plot();
  root.hidden = false;
}

/* ---------- What would be sent ---------- */
function startSum(root) {
  const range = $("input", root);
  const [raw, codes] = root.querySelectorAll("[data-size]");
  let seconds = 3600;
  const size = (bytes) => {
    const k = Math.floor(Math.log10(bytes) / 3);
    return `${(bytes / 1000 ** k).toLocaleString("en-US", { maximumSignificantDigits: 3 })} ${["B", "kB", "MB", "GB", "TB"][k]}`;
  };
  function show() {
    const frames = range.value * seconds * 9;
    $("output", root).textContent = range.value;
    for (const one of [raw, codes]) one.textContent = size(frames * one.dataset.size);
  }
  range.addEventListener("input", show);
  $(".choice", root).addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    for (const other of b.parentElement.children) other.setAttribute("aria-pressed", String(other === b));
    seconds = +b.dataset.value;
    show();
  });
  show();
  root.hidden = false;
}

startChart($("#chart"));
startSum($("#sum"));
requestAnimationFrame(() => setTimeout(() => startRoute($("#route"))));
