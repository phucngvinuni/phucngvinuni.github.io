/* The small working models on the Research page. Each one computes the idea of a paper in a few lines.
   They are explanations with made-up inputs, not the trained models. Build: see README.md in this folder. */
import { Strip, SUB, makeLink, limits } from "./channel.js";

const { sin, cos, abs, max, min, round, floor, log2, hypot, random, PI } = Math;
const TAU = PI * 2;
const $ = (s, root = document) => root.querySelector(s);
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const ratio = () => min(2, devicePixelRatio || 1);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const mix = (a, b, t) => a + (b - a) * t;

/* Calls draw(dt) on every frame while the figure is on screen, or once when motion is reduced. */
function animate(root, draw) {
  let raf = 0;
  let last = 0;
  let seen = false;
  const tick = (now) => {
    raf = requestAnimationFrame(tick);
    const dt = min(0.06, (now - last) / 1000);
    if (dt < 0.015) return;
    last = now;
    draw(dt);
  };
  const sync = () => {
    cancelAnimationFrame(raf);
    if (seen && !document.hidden && !reduced.matches) {
      last = performance.now();
      raf = requestAnimationFrame(tick);
    }
  };
  new IntersectionObserver((e) => {
    seen = e[e.length - 1].isIntersecting;
    sync();
  }).observe(root);
  document.addEventListener("visibilitychange", sync);
  reduced.addEventListener("change", sync);
  const still = () => draw(0);
  new ResizeObserver(still).observe(root);
  new MutationObserver(still).observe(document.documentElement, { attributes: true, attributeFilter: ["data-view"] });
}
function fit(canvas) {
  const r = ratio();
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (canvas.width !== round(w * r) || canvas.height !== round(h * r)) {
    canvas.width = round(w * r);
    canvas.height = round(h * r);
  }
  const c = canvas.getContext("2d");
  c.setTransform(r, 0, 0, r, 0, 0);
  c.clearRect(0, 0, w, h);
  return [c, w, h];
}

/* ---------- rooms and a walking stick figure ---------- */
const ROOMS = {
  lab: { w: 3.7, d: 3, h: 2, tx: [-1.5, 0.79, 0.12], rx: [1.5, 1, 0.95], path: [0.72, 0.52], centre: [0.22, 0.16] },
  bedroom: { w: 3.2, d: 2.9, h: 2, tx: [-1.32, 0.74, -0.18], rx: [1.22, 1.2, 1.05], path: [0.5, 0.36], centre: [-0.38, 0.5] },
  corridor: { w: 4.9, d: 1.75, h: 2, tx: [-2.2, 1.3, 0.48], rx: [2.2, 1.3, 0.42], path: [1.45, 0.2], centre: [0, 0.3] },
};
ROOMS.lab.reflectors = [[-1.47, 0.68, -0.55, 0.9], [1.2, 0.35, -1.36, 0.8], [1.2, 1.3, -1.48, 0.7]];
ROOMS.bedroom.reflectors = [[0.83, 0.3, -0.5, 1.3], [-1.3, 0.6, -0.62, 0.8], [-0.08, 0.3, -1.22, 0.4]];
ROOMS.corridor.reflectors = [[0.95, 0.77, -0.7, 1.3], [2.1, 0.8, -0.86, 1], [-1.1, 0.4, -0.65, 0.6]];

/* 17 joints of a person of about 1.4 m, walking along z = facing direction, at x, z */
function walker(x, z, turn, t) {
  const s = sin(t);
  const local = [
    [0, 0.55, 0],
    [-0.07, 0.53, 0],
    [-0.07, 0.3, 0.12 * s],
    [-0.07, 0.06 + 0.05 * max(0, -cos(t)), 0.24 * s],
    [0.07, 0.53, 0],
    [0.07, 0.3, -0.12 * s],
    [0.07, 0.06 + 0.05 * max(0, cos(t)), -0.24 * s],
    [0, 0.73, 0],
    [0, 0.92, 0],
    [0, 1.05, 0.03],
    [0, 1.3, 0.02],
    [-0.14, 0.84, 0],
    [-0.17, 0.68, -0.1 * s],
    [-0.17, 0.55, -0.17 * s + 0.06],
    [0.14, 0.84, 0],
    [0.17, 0.68, 0.1 * s],
    [0.17, 0.55, 0.17 * s + 0.06],
  ];
  const c = cos(turn);
  const q = sin(turn);
  return local.map(([a, y, b]) => [x + a * c + b * q, y + 0.012 * cos(2 * t), z - a * q + b * c]);
}
function stroll(room, s) {
  const [a, b] = room.path;
  const x = room.centre[0] + a * cos(s.along);
  const z = room.centre[1] + b * sin(s.along);
  return walker(x, z, Math.atan2(-a * sin(s.along), b * cos(s.along)), s.phase);
}
function step(room, s, dt) {
  const [a, b] = room.path;
  s.phase += dt * 4.3;
  s.along += (dt * 0.6) / hypot(a * sin(s.along), b * cos(s.along));
}

/* ---------- 1. Clock errors in the phase ---------- */
function clocks(root) {
  const canvas = $("canvas", root);
  const button = $("button", root);
  const link = makeLink(ROOMS.lab);
  const KEEP = 26;
  const s = { phase: 0, along: 0.4 };
  const packets = [];
  let clean = 0;
  let goal = 0;
  let wait = 0;
  const mid = (SUB - 1) / 2;
  const spread = Array.from({ length: SUB }, (_, k) => k - mid).reduce((a, v) => a + v * v, 0);
  function packet() {
    const phase = link.phase(stroll(ROOMS.lab, s));
    const tilt = (random() - 0.5) * 0.42;
    const shift = (random() - 0.5) * 11;
    const raw = phase.map((p, k) => p + tilt * (k - mid) + shift);
    let mean = 0;
    let slope = 0;
    for (let k = 0; k < SUB; k++) mean += raw[k] / SUB;
    for (let k = 0; k < SUB; k++) slope += (raw[k] * (k - mid)) / spread;
    packets.push({ raw, mean, slope });
    if (packets.length > KEEP) packets.shift();
  }
  for (let i = 0; i < KEEP; i++) {
    packet();
    step(ROOMS.lab, s, 0.06);
  }
  function draw(dt) {
    wait += dt;
    while (wait > 0.07) {
      step(ROOMS.lab, s, 0.06);
      packet();
      wait -= 0.07;
    }
    if (dt === 0) clean = goal;
    else clean += (goal - clean) * min(1, dt * 4.5);
    const e = clean;
    const [c, w, h] = fit(canvas);
    const half = 13 * (0.34 / 13) ** e;
    const left = 46;
    const right = w - 10;
    const y = (v) => h / 2 - (v / half) * (h / 2 - 16);
    c.font = `12px ${css("--mono")}`;
    c.textBaseline = "middle";
    c.lineWidth = 1;
    for (const v of [1, 0, -1]) {
      const at = v * half * 0.8;
      c.strokeStyle = css("--line");
      c.beginPath();
      c.moveTo(left, y(at));
      c.lineTo(right, y(at));
      c.stroke();
      c.fillStyle = css("--soft");
      c.textAlign = "right";
      c.fillText(v ? at.toFixed(half < 1 ? 2 : half < 3 ? 1 : 0) : "0", left - 8, y(at));
    }
    packets.forEach(({ raw, mean, slope }, i) => {
      const t = i / (packets.length - 1 || 1);
      c.strokeStyle = `rgb(${round(mix(74, 232, t))},${round(mix(66, 92, t))},${round(mix(168, 44, t))})`;
      c.globalAlpha = 0.35 + 0.6 * t;
      c.lineWidth = i === packets.length - 1 ? 3 : 1.7;
      c.beginPath();
      for (let k = 0; k < SUB; k++) {
        const v = raw[k] - e * (mean + slope * (k - mid)) ;
        c.lineTo(mix(left, right, k / (SUB - 1)), y(v));
      }
      c.stroke();
    });
    c.globalAlpha = 1;
  }
  button.addEventListener("click", () => {
    goal = goal ? 0 : 1;
    button.setAttribute("aria-pressed", String(!!goal));
    if (reduced.matches) draw(0);
  });
  animate(root, draw);
}

/* ---------- 2. One walk in three rooms ---------- */
function threeRooms(root) {
  const strips = [...root.querySelectorAll("canvas")].map((canvas) => {
    const room = ROOMS[canvas.dataset.room];
    const link = makeLink(room);
    const strip = new Strip(canvas, 360);
    const s = { phase: 0, along: 0.3 };
    const list = [];
    for (let i = 0; i < strip.columns; i++) {
      list.push(link(stroll(room, s)));
      step(room, s, 1 / 110);
    }
    strip.range = limits(list);
    strip.fill(list);
    return { strip, link, room, s, owed: 0 };
  });
  animate(root, (dt) => {
    for (const r of strips) {
      r.strip.fit(ratio());
      r.owed += dt;
      while (r.owed > 1 / 110) {
        step(r.room, r.s, 1 / 110);
        r.strip.push(r.link(stroll(r.room, r.s)));
        r.owed -= 1 / 110;
      }
      r.strip.draw();
    }
  });
}

/* ---------- 3. Bits per index. Numbers from Table IX of the TinySense+ preprint. ---------- */
const STAGES = [
  { bits: 8, size: 215, pck: 41.21, keep: 1, text: "Every index costs the same 8 bits." },
  { bits: 4.82, size: 356, pck: 41.21, keep: 1, text: "A small Transformer predicts the next index. Likely ones get short codes. The accuracy does not change, because nothing is lost." },
  { bits: 3.21, size: 535, pck: 44.01, keep: 1, text: "The encoder is trained to be predictable, so the codes get shorter still, and the pose gets better too." },
  { bits: 2.42, size: 710, pck: 42.73, keep: 0.75, text: "The device sends the first three quarters. The server fills in the rest with the same predictor." },
  { bits: 1.69, size: 1015, pck: 40.36, keep: 0.5, text: "Only half is sent. The rate can change while running, without retraining the encoder." },
];
function budget(root) {
  const canvas = $("canvas", root);
  const slider = $("input", root);
  const out = (name) => $(`[data-out="${name}"]`, root);
  const N = 32;
  const jitter = Array.from({ length: N }, (_, i) => 0.35 + 1.3 * (0.5 + 0.5 * sin(i * 12.9898 + 4.1 * sin(i * 3.7))));
  const tone = Array.from({ length: N }, (_, i) => floor((((i * 7919) % 97) / 97) * 5));
  const widths = STAGES.map((st, k) => {
    const sent = round(N * st.keep);
    if (!k) return Array(N).fill(8);
    const sum = jitter.slice(0, sent).reduce((a, b) => a + b, 0);
    return jitter.map((j, i) => (i < sent ? (j / sum) * st.bits * N : 0));
  });
  let shown = 0;
  let current = widths[0].slice();
  const colors = ["#3a2c86", "#7a2c78", "#b8325f", "#e4653a", "#f5ab4b"];
  function draw(dt) {
    const k = +slider.value;
    const target = widths[k];
    let moving = 0;
    current = current.map((v, i) => {
      const n = dt === 0 ? target[i] : v + (target[i] - v) * min(1, dt * 7);
      moving += abs(n - target[i]);
      return n;
    });
    if (dt && moving < 0.01 && shown === k) return;
    shown = k;
    const [c, w, h] = fit(canvas);
    const scale = (w - 2) / (8 * N);
    let x = 1;
    current.forEach((bits, i) => {
      const width = bits * scale;
      if (width > 0.4) {
        c.fillStyle = colors[tone[i]];
        c.fillRect(x, 1, max(0.6, width - 1.6), h - 30);
      }
      x += width;
    });
    c.strokeStyle = css("--line");
    c.setLineDash([4, 4]);
    c.strokeRect(x + 1, 1.5, max(0, w - x - 3), h - 31);
    c.setLineDash([]);
    c.fillStyle = css("--soft");
    c.font = `12px ${css("--mono")}`;
    c.textBaseline = "bottom";
    const share = STAGES[k].bits / 8;
    const label = `${round(share * 100)}% of the fixed-length size`;
    const tw = c.measureText(label).width;
    c.fillText(label, min(max(1, x - tw), w - tw - 1), h - 4);
  }
  function show() {
    const st = STAGES[+slider.value];
    out("bits").textContent = st.bits.toFixed(2);
    out("size").textContent = `${st.size.toLocaleString("en")}×`;
    out("pck").textContent = `${st.pck.toFixed(2)}%`;
    out("text").textContent = st.text;
    slider.setAttribute("aria-valuetext", `Step ${+slider.value + 1} of ${STAGES.length}: ${st.bits} bits per index`);
    if (reduced.matches) draw(0);
  }
  slider.addEventListener("input", show);
  show();
  animate(root, draw);
}

/* ---------- 4. Chrono-Color Stacking, equations 4 to 7 of the ChronoSC paper ---------- */
const W = 200;
const H = 150;
const FRAMES = 8;
const TURN = (300 * PI) / 180;
/* Rotates the hue of a color in YIQ space and keeps its brightness. */
function hueMatrix(angle) {
  const c = cos(angle);
  const s = sin(angle);
  const toYIQ = [0.299, 0.587, 0.114, 0.596, -0.274, -0.322, 0.211, -0.523, 0.312];
  const back = [1, 0.956, 0.621, 1, -0.272, -0.647, 1, -1.106, 1.703];
  const spin = [1, 0, 0, 0, c, -s, 0, s, c];
  const times = (a, b) => Array.from({ length: 9 }, (_, i) => [0, 1, 2].reduce((sum, k) => sum + a[floor(i / 3) * 3 + k] * b[k * 3 + (i % 3)], 0));
  return times(back, times(spin, toYIQ));
}
function stacking(root) {
  const video = $("[data-part=video]", root);
  const still = $("[data-part=still]", root);
  const legend = $("[data-part=legend]", root);
  const vctx = video.getContext("2d", { willReadFrequently: true });
  const sctx = still.getContext("2d");
  for (const c of [video, still]) {
    c.width = W;
    c.height = H;
  }
  const spins = Array.from({ length: FRAMES }, (_, t) => hueMatrix((t / FRAMES) * TURN));
  const frames = [];
  const output = sctx.createImageData(W, H);
  const ball = { x: 30, y: 82, r: 13 };
  const box = { x: 118, y: 82, r: 12 };
  let clock = 0;
  let held = null;
  let mine = false;
  let since = 0;
  const FLOOR = "#58545f";
  /* A ball rolls in and knocks a box away, then it starts again. */
  function script() {
    const t = clock % 3.4;
    const hit = 1.25;
    ball.x = t < hit ? mix(16, 97, t / hit) : 97 + 9 * (1 - Math.exp(-(t - hit) * 3));
    ball.y = 92 - (t < hit ? 14 * (t / hit) : 14);
    const go = max(0, t - hit);
    box.x = 122 + 62 * (1 - Math.exp(-go * 1.7));
    box.y = 78 - 34 * (1 - Math.exp(-go * 1.7));
  }
  function paintScene() {
    vctx.fillStyle = FLOOR;
    vctx.fillRect(0, 0, W, H);
    vctx.fillStyle = "#d9603c";
    vctx.beginPath();
    vctx.arc(ball.x, ball.y, ball.r, 0, TAU);
    vctx.fill();
    vctx.fillRect(box.x - box.r, box.y - box.r, box.r * 2, box.r * 2);
  }
  function grab() {
    frames.push(vctx.getImageData(0, 0, W, H).data);
    if (frames.length > FRAMES) frames.shift();
  }
  function stack() {
    const n = frames.length;
    const out = output.data;
    for (let i = 0; i < W * H * 4; i += 4) {
      let mr = 0;
      let mg = 0;
      let mb = 0;
      for (let t = 0; t < n; t++) {
        mr += frames[t][i];
        mg += frames[t][i + 1];
        mb += frames[t][i + 2];
      }
      mr /= n;
      mg /= n;
      mb /= n;
      let r = 0;
      let g = 0;
      let b = 0;
      for (let t = 0; t < n; t++) {
        const fr = abs(frames[t][i] - mr);
        const fg = abs(frames[t][i + 1] - mg);
        const fb = abs(frames[t][i + 2] - mb);
        if (fr + fg + fb < 6) continue;
        const m = spins[t];
        r = max(r, m[0] * fr + m[1] * fg + m[2] * fb);
        g = max(g, m[3] * fr + m[4] * fg + m[5] * fb);
        b = max(b, m[6] * fr + m[7] * fg + m[8] * fb);
      }
      out[i] = min(255, r * 1.7);
      out[i + 1] = min(255, g * 1.7);
      out[i + 2] = min(255, b * 1.7);
      out[i + 3] = 255;
    }
    sctx.putImageData(output, 0, 0);
  }
  const base = [217 - 88, 96 - 84, 95 - 60];
  legend.style.background = `linear-gradient(90deg, ${spins
    .map((m) => {
      const v = [0, 3, 6].map((k) => min(255, max(0, (m[k] * base[0] + m[k + 1] * base[1] + m[k + 2] * base[2]) * 1.7)));
      return `rgb(${v.map(round).join(",")})`;
    })
    .join(",")})`;

  const at = (e) => {
    const r = video.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * W, ((e.clientY - r.top) / r.height) * H];
  };
  const edge = (v, r, size) => max(r, min(size - r, v));
  video.addEventListener("pointerdown", (e) => {
    const [x, y] = at(e);
    held = hypot(x - ball.x, y - ball.y) < hypot(x - box.x, y - box.y) ? ball : box;
    mine = true;
    video.setPointerCapture(e.pointerId);
    held.x = edge(x, held.r, W);
    held.y = edge(y, held.r, H);
    e.preventDefault();
  });
  video.addEventListener("pointermove", (e) => {
    if (!held) return;
    const [x, y] = at(e);
    held.x = edge(x, held.r, W);
    held.y = edge(y, held.r, H);
    if (reduced.matches) sample();
  });
  const drop = () => {
    held = null;
    clock = 0;
    since = 0;
  };
  video.addEventListener("pointerup", drop);
  video.addEventListener("pointercancel", drop);
  video.addEventListener("keydown", (e) => {
    const move = { ArrowLeft: [-9, 0], ArrowRight: [9, 0], ArrowUp: [0, -9], ArrowDown: [0, 9] }[e.key];
    if (!move) return;
    e.preventDefault();
    mine = true;
    since = 0;
    ball.x = edge(ball.x + move[0], ball.r, W);
    ball.y = edge(ball.y + move[1], ball.r, H);
    if (reduced.matches) sample();
  });
  function sample() {
    paintScene();
    grab();
    stack();
  }
  let owed = 0;
  for (let i = 0; i < FRAMES; i++) {
    clock = 0.5 + i * 0.22;
    script();
    sample();
  }
  animate(root, (dt) => {
    if (!dt) return;
    clock += dt;
    owed += dt;
    if (mine && !held) {
      since += dt;
      if (since > 2.6) {
        mine = false;
        clock = 0;
        frames.length = 0;
      }
    }
    if (!mine) script();
    paintScene();
    if (owed > 0.17) {
      owed %= 0.17;
      /* The sent picture stays when a drag ends, so there is time to read it. */
      if (!mine || held) {
        grab();
        stack();
      }
    }
  });
}

/* ---------- 5. Charging or sending ---------- */
function energy(root) {
  const canvas = $("canvas", root);
  const slider = $("input[type=range]", root);
  const auto = $("button", root);
  const out = (name) => $(`[data-out="${name}"]`, root);
  const T = 700;
  const BATTERY = 6;
  const STRONGEST = 4;
  /* The same random channels for every setting, so that only the choice differs. */
  let seed = 7;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  };
  const channel = () => {
    let v = 0;
    return Array.from({ length: T }, () => {
      v = 0.82 * v + 0.57 * (rand() + rand() + rand() - 1.5) * 1.6;
      return Math.exp(v);
    });
  };
  const incoming = channel();
  const outgoing = channel();
  /* One slot: charge for a share a of the time, then send with a part of the stored energy. */
  function slotOf(t, stored, a, part) {
    const have = min(BATTERY, stored + a * 0.6 * incoming[t]);
    const power = min(STRONGEST, (part * have) / max(1e-6, 1 - a));
    return { a, left: have - power * (1 - a), bits: (1 - a) * log2(1 + 5 * power * outgoing[t]) };
  }
  /* share is a fixed split, or null to choose split and power in every slot by weighing bits against stored energy. */
  function run(share) {
    let stored = 1;
    let sent = 0;
    const log = [];
    for (let t = 0; t < T; t++) {
      let best = null;
      if (share === null) {
        let top = -1e9;
        for (let a = 0; a < 0.96; a += 0.05)
          for (const part of [0, 0.15, 0.3, 0.5, 0.75, 1]) {
            const s = slotOf(t, stored, a, part);
            const value = s.bits + 3 * s.left * (1 - (0.5 * stored) / BATTERY);
            if (value > top) {
              top = value;
              best = s;
            }
          }
      } else best = slotOf(t, stored, share, 1);
      stored = best.left;
      sent += best.bits;
      if (t >= 200 && t < 260) log.push([best.a, stored / BATTERY, best.bits]);
    }
    return { mean: sent / T, log };
  }
  const shares = Array.from({ length: 37 }, (_, i) => 0.05 + i * 0.025);
  const curve = shares.map((a) => run(a).mean);
  const smart = run(null);
  const top = max(smart.mean, ...curve) * 1.12;
  let choosing = false;
  let marker = +slider.value / 100;
  function draw(dt) {
    const share = +slider.value / 100;
    marker = dt === 0 ? share : marker + (share - marker) * min(1, dt * 9);
    const now = choosing ? smart : run(share);
    const [c, w, h] = fit(canvas);
    const L = 14;
    const R = w - 14;
    const top1 = 18;
    const base1 = h * 0.56;
    const x = (a) => mix(L, R, (a - 0.05) / 0.9);
    const y = (v) => mix(base1, top1, v / top);
    c.font = `12px ${css("--mono")}`;
    c.lineWidth = 1;
    c.strokeStyle = css("--line");
    c.beginPath();
    c.moveTo(L, base1 + 0.5);
    c.lineTo(R, base1 + 0.5);
    c.stroke();
    c.strokeStyle = css("--ink");
    c.lineWidth = 2.5;
    c.lineJoin = "round";
    c.beginPath();
    curve.forEach((v, i) => c.lineTo(x(shares[i]), y(v)));
    c.stroke();
    c.fillStyle = css("--soft");
    c.textBaseline = "top";
    c.textAlign = "left";
    c.fillText("always sending", L, base1 + 7);
    c.textAlign = "right";
    c.fillText("always charging", R, base1 + 7);
    if (choosing) {
      c.strokeStyle = css("--clay");
      c.setLineDash([7, 5]);
      c.beginPath();
      c.moveTo(L, y(smart.mean));
      c.lineTo(R, y(smart.mean));
      c.stroke();
      c.setLineDash([]);
      c.fillStyle = css("--clay");
      c.textBaseline = "bottom";
      c.fillText("deciding in every slot", R, y(smart.mean) - 5);
    } else {
      const v = run(marker).mean;
      c.strokeStyle = css("--clay");
      c.lineWidth = 1.5;
      c.beginPath();
      c.moveTo(x(marker), base1);
      c.lineTo(x(marker), y(v));
      c.stroke();
      c.fillStyle = css("--clay");
      c.beginPath();
      c.arc(x(marker), y(v), 7, 0, TAU);
      c.fill();
    }
    /* sixty slots: charging part, sending part, and the battery */
    const y0 = h * 0.7;
    const y1 = h - 22;
    const slot = (R - L) / now.log.length;
    now.log.forEach(([a, , bits], i) => {
      const left = L + i * slot;
      c.fillStyle = css("--charge");
      c.fillRect(left, y0, slot * a, y1 - y0);
      c.fillStyle = css("--night");
      c.globalAlpha = 0.25 + 0.75 * min(1, bits / 2.6);
      c.fillRect(left + slot * a, y0, slot * (1 - a) - 1, y1 - y0);
      c.globalAlpha = 1;
    });
    c.strokeStyle = css("--ink");
    c.lineWidth = 2;
    c.beginPath();
    now.log.forEach(([, e], i) => c.lineTo(L + (i + 1) * slot, mix(y1, y0, e)));
    c.stroke();
    c.fillStyle = css("--soft");
    c.textBaseline = "top";
    c.textAlign = "left";
    c.fillText("60 time slots", L, y1 + 6);
    out("rate").textContent = `${now.mean.toFixed(2)} bits per slot`;
    out("share").textContent = choosing ? "varies" : `${round(share * 100)}%`;
    slider.style.opacity = choosing ? 0.45 : 1;
  }
  slider.addEventListener("input", () => {
    choosing = false;
    auto.setAttribute("aria-pressed", "false");
    if (reduced.matches) draw(0);
  });
  auto.addEventListener("click", () => {
    choosing = !choosing;
    auto.setAttribute("aria-pressed", String(choosing));
    if (reduced.matches) draw(0);
  });
  let key = "";
  animate(root, (dt) => {
    const k = `${slider.value}|${choosing}|${marker.toFixed(3)}`;
    if (dt && k === key) return;
    draw(dt);
    key = `${slider.value}|${choosing}|${marker.toFixed(3)}`;
  });
}

/* ---------- 6. Reusing frames that were already encoded ---------- */
function cache(root) {
  const row = $(".frames", root);
  const slider = $("input", root);
  const out = (name) => $(`[data-out="${name}"]`, root);
  const SIZE = 20;
  const CELLS = 32;
  for (let i = 0; i < CELLS; i++) row.append(document.createElement("i"));
  const cells = [...row.children];
  let head = SIZE;
  let owed = 0;
  let previous = 0;
  function paint() {
    const stride = +slider.value;
    cells.forEach((cell, i) => {
      const inside = i >= head - SIZE && i < head;
      const fresh = inside && i >= max(previous, head - SIZE);
      cell.className = inside ? (fresh ? "fresh" : "kept") : "";
    });
    out("new").textContent = stride;
    out("kept").textContent = SIZE - stride;
  }
  function move() {
    const stride = +slider.value;
    if (head + stride > CELLS) {
      head = SIZE;
      previous = SIZE - stride;
    } else {
      previous = head;
      head += stride;
    }
    paint();
  }
  slider.addEventListener("input", () => {
    head = SIZE;
    previous = SIZE - +slider.value;
    owed = 0;
    paint();
  });
  previous = SIZE - +slider.value;
  paint();
  animate(root, (dt) => {
    owed += dt;
    if (owed < 0.85) return;
    owed = 0;
    move();
  });
}

for (const [id, make] of Object.entries({ clocks, "three-rooms": threeRooms, budget, stacking, energy, cache })) {
  const root = document.getElementById(id);
  if (root) make(root);
}
