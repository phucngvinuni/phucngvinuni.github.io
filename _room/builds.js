/* The interactive figures on the project pages. Build: see README.md in this folder. */
import { $, TAU, animate, css, fit, mix, reduced } from "./figure.js";

const { sin, cos, abs, max, min, round, floor, sqrt, exp, log10, hypot, random, PI } = Math;
const clamp = (v, a, b) => max(a, min(b, v));

/* ---------- Pictures sent by light: our trained encoder and decoder ---------- */
const bytes = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
function unpack(layer, axis) {
  const weight = new Int8Array(bytes(layer.weight).buffer);
  const scale = new Float32Array(bytes(layer.scale).buffer);
  const bias = new Float32Array(bytes(layer.bias).buffer);
  const [a, b, c = 1, d = 1] = layer.shape;
  const w = new Float32Array(weight.length);
  for (let i = 0; i < weight.length; i++) {
    const first = floor(i / (b * c * d));
    w[i] = weight[i] * scale[axis ? floor(i / (c * d)) % b : first];
  }
  return { w, bias, a, b };
}
/* Convolution with stride 2 on an n by n image with several channels. */
function shrink(x, n, { w, bias, a: out, b: inn }) {
  const m = n / 2;
  const y = new Float32Array(out * m * m);
  for (let o = 0; o < out; o++)
    for (let r = 0; r < m; r++)
      for (let c = 0; c < m; c++) {
        let sum = bias[o];
        for (let i = 0; i < inn; i++)
          for (let p = 0; p < 3; p++) {
            const row = 2 * r + p - 1;
            if (row < 0 || row >= n) continue;
            for (let q = 0; q < 3; q++) {
              const col = 2 * c + q - 1;
              if (col < 0 || col >= n) continue;
              sum += x[(i * n + row) * n + col] * w[((o * inn + i) * 3 + p) * 3 + q];
            }
          }
        y[(o * m + r) * m + c] = max(0, sum);
      }
  return y;
}
/* The transposed convolution that doubles the size again. */
function grow(x, n, { w, bias, a: inn, b: out }, end) {
  const m = n * 2;
  const y = new Float32Array(out * m * m);
  for (let o = 0; o < out; o++) y.fill(bias[o], o * m * m, (o + 1) * m * m);
  for (let i = 0; i < inn; i++)
    for (let r = 0; r < n; r++)
      for (let c = 0; c < n; c++) {
        const v = x[(i * n + r) * n + c];
        if (!v) continue;
        for (let p = 0; p < 3; p++) {
          const row = 2 * r + p - 1;
          if (row < 0 || row >= m) continue;
          for (let q = 0; q < 3; q++) {
            const col = 2 * c + q - 1;
            if (col < 0 || col >= m) continue;
            for (let o = 0; o < out; o++) y[(o * m + row) * m + col] += v * w[((i * out + o) * 3 + p) * 3 + q];
          }
        }
      }
  return y.map(end);
}
const squash = (v) => 1 / (1 + exp(-v));
const relu = (v) => max(0, v);
function dense(x, { w, bias, a: out, b: inn }, end) {
  const y = new Float32Array(out);
  for (let o = 0; o < out; o++) {
    let sum = bias[o];
    for (let i = 0; i < inn; i++) sum += x[i] * w[o * inn + i];
    y[o] = end(sum);
  }
  return y;
}
export function makeLink(data) {
  const L = data.layers;
  const c1 = unpack(L.c1);
  const c2 = unpack(L.c2);
  const f1 = unpack(L.f1);
  const f2 = unpack(L.f2);
  const t1 = unpack(L.t1, 1);
  const t2 = unpack(L.t2, 1);
  return {
    encode: (image) => dense(shrink(shrink(image, 28, c1), 14, c2), f1, squash),
    decode: (code) => grow(grow(dense(code, f2, relu), 7, t1, relu), 14, t2, squash),
  };
}

/* Centers a drawing the way the MNIST digits are centered: 20 pixels tall or wide, by its center of mass. */
function toDigit(canvas) {
  const n = canvas.width;
  const { data } = canvas.getContext("2d").getImageData(0, 0, n, n);
  let x0 = n;
  let x1 = -1;
  let y0 = n;
  let y1 = -1;
  for (let y = 0; y < n; y++)
    for (let x = 0; x < n; x++)
      if (data[(y * n + x) * 4] > 30) {
        x0 = min(x0, x);
        x1 = max(x1, x);
        y0 = min(y0, y);
        y1 = max(y1, y);
      }
  if (x1 < 0) return null;
  const size = max(x1 - x0, y1 - y0) + 1;
  const small = document.createElement("canvas");
  small.width = small.height = 28;
  const c = small.getContext("2d", { willReadFrequently: true });
  c.imageSmoothingQuality = "high";
  const place = (dx, dy) => {
    c.fillStyle = "#000";
    c.fillRect(0, 0, 28, 28);
    const k = 20 / size;
    /* Halve the drawing first, so thin lines survive the reduction. */
    c.drawImage(canvas, x0, y0, size, size, 14 - ((x1 - x0 + 1) * k) / 2 + dx, 14 - ((y1 - y0 + 1) * k) / 2 + dy, 20, 20);
    return c.getImageData(0, 0, 28, 28).data;
  };
  let d = place(0, 0);
  let sum = 0;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < 784; i++) {
    const v = d[i * 4];
    sum += v;
    mx += v * (i % 28);
    my += v * floor(i / 28);
  }
  d = place(round(13.5 - mx / sum), round(13.5 - my / sum));
  return Float32Array.from({ length: 784 }, (_, i) => d[i * 4] / 255);
}

async function light(root) {
  const pad = $("[data-part=pad]", root);
  const out = $("[data-part=out]", root);
  const beam = $("[data-part=beam]", root);
  const noise = $("input", root);
  const again = $("[data-act=send]", root);
  const clear = $("[data-act=clear]", root);
  const data = await (await fetch(root.dataset.src)).json();
  const net = makeLink(data);
  const levels = data.dac.length;
  const p = pad.getContext("2d", { willReadFrequently: true });
  const o = out.getContext("2d");
  pad.width = pad.height = 280;
  out.width = out.height = 28;
  const picture = o.createImageData(28, 28);
  let sent = [];
  let got = [];
  let shown = 0;
  let clock = 0;
  let drawing = false;
  let empty = true;

  const wipe = () => {
    p.fillStyle = "#000";
    p.fillRect(0, 0, 280, 280);
    empty = true;
  };
  const line = (x0, y0, x1, y1) => {
    p.strokeStyle = "#fff";
    p.lineWidth = 21;
    p.lineCap = "round";
    p.lineJoin = "round";
    p.beginPath();
    p.moveTo(x0, y0);
    p.lineTo(x1, y1);
    p.stroke();
    empty = false;
  };
  function show() {
    /* Levels that have not arrived yet sit in the middle of the range. */
    const code = Float32Array.from({ length: 16 }, (_, i) => (i < shown ? clamp((got[i] - data.low) / (data.high - data.low), 0, 1) : 0.5));
    const image = shown ? net.decode(code) : new Float32Array(784);
    image.forEach((v, i) => {
      const g = round(v * 255);
      picture.data.set([g, g, g, 255], i * 4);
    });
    o.putImageData(picture, 0, 0);
  }
  function send() {
    const digit = empty ? null : toDigit(pad);
    if (!digit) return;
    const code = net.encode(digit);
    const strength = +noise.value;
    sent = Array.from(code, (v) => clamp(round(v * (levels - 1)), 0, levels - 1));
    got = sent.map((level) => {
      const readings = data.readings[level];
      const mean = readings.reduce((a, b) => a + b, 0) / readings.length;
      return mean + (readings[floor(random() * readings.length)] - mean) * strength;
    });
    shown = reduced.matches ? 16 : 0;
    clock = 0;
    show();
    draw(0);
  }
  function draw(dt) {
    if (shown < 16 && sent.length) {
      clock += dt;
      const due = min(16, floor(clock / 0.11));
      if (due !== shown) {
        shown = due;
        show();
      }
    }
    const [c, w, h] = fit(beam);
    const now = shown < 16 ? shown : -1;
    const bar = (w - 8) / 16;
    const base = h - 24;
    const top = 74;
    const glow = now >= 0 && sent.length ? sent[now] / (levels - 1) : 0;
    const cx = w / 2;
    /* the blue LED */
    const g = c.createRadialGradient(cx, 32, 2, cx, 32, 60);
    g.addColorStop(0, `rgba(96,150,255,${0.15 + 0.85 * glow})`);
    g.addColorStop(0.35, `rgba(70,120,255,${0.5 * glow})`);
    g.addColorStop(1, "rgba(70,120,255,0)");
    c.fillStyle = g;
    c.fillRect(cx - 60, 0, 120, 74);
    c.fillStyle = `rgb(${round(mix(120, 220, glow))},${round(mix(140, 235, glow))},255)`;
    c.strokeStyle = css("--ink");
    c.lineWidth = 2;
    c.beginPath();
    c.arc(cx, 28, 11, PI, 0);
    c.lineTo(cx + 11, 40);
    c.lineTo(cx - 11, 40);
    c.closePath();
    c.fill();
    c.stroke();
    c.beginPath();
    c.moveTo(cx - 5, 40);
    c.lineTo(cx - 5, 52);
    c.moveTo(cx + 5, 40);
    c.lineTo(cx + 5, 52);
    c.stroke();
    /* sent level as an outline, received reading as a filled bar */
    for (let i = 0; i < 16; i++) {
      const x = 4 + i * bar;
      c.strokeStyle = css("--line");
      c.lineWidth = 1;
      c.strokeRect(x + 1.5, top + 0.5, bar - 3, base - top);
      if (!sent.length || i >= shown) continue;
      const v = clamp((got[i] - data.low) / (data.high - data.low), 0, 1);
      c.fillStyle = css("--night");
      c.fillRect(x + 2, mix(base, top, v), bar - 4, (base - top) * v);
      const want = data.readings[sent[i]].reduce((a, b) => a + b, 0) / data.readings[sent[i]].length;
      const y = mix(base, top, clamp((want - data.low) / (data.high - data.low), 0, 1));
      c.fillStyle = css("--clay");
      c.fillRect(x + 1, y - 1.5, bar - 2, 3);
    }
    c.fillStyle = css("--soft");
    c.font = `12px ${css("--mono")}`;
    c.textAlign = "center";
    c.textBaseline = "bottom";
    c.fillText("16 light levels", cx, h - 3);
  }
  const at = (e) => {
    const r = pad.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * 280, ((e.clientY - r.top) / r.height) * 280];
  };
  let from = null;
  let fresh = false;
  pad.addEventListener("pointerdown", (e) => {
    if (!fresh) wipe();
    fresh = true;
    drawing = true;
    from = at(e);
    pad.setPointerCapture(e.pointerId);
    line(...from, from[0] + 0.1, from[1]);
    e.preventDefault();
  });
  pad.addEventListener("pointermove", (e) => {
    if (!drawing) return;
    const to = at(e);
    line(...from, ...to);
    from = to;
  });
  let timer = 0;
  const lift = () => {
    if (!drawing) return;
    drawing = false;
    clearTimeout(timer);
    timer = setTimeout(send, 450);
  };
  pad.addEventListener("pointerup", lift);
  pad.addEventListener("pointercancel", lift);
  again.addEventListener("click", send);
  clear.addEventListener("click", () => {
    wipe();
    fresh = true;
    sent = [];
    shown = 0;
    show();
    draw(0);
  });
  noise.addEventListener("change", send);
  wipe();
  /* A seven, so there is something to see at once. */
  line(75, 80, 205, 80);
  line(205, 80, 128, 226);
  root.classList.add("ready");
  let first = true;
  animate(root, (dt) => {
    if (first) {
      first = false;
      send();
    }
    draw(dt);
  });
}

/* ---------- The clip range of a thermal frame ---------- */
const HEAT = [
  [0, 22, 20, 66],
  [0.28, 70, 34, 118],
  [0.52, 178, 48, 108],
  [0.72, 226, 92, 58],
  [0.88, 248, 170, 72],
  [1, 255, 238, 196],
];
function heat(t) {
  let k = 0;
  while (k < HEAT.length - 2 && t > HEAT[k + 1][0]) k++;
  const u = (t - HEAT[k][0]) / (HEAT[k + 1][0] - HEAT[k][0]);
  return [1, 2, 3].map((c) => mix(HEAT[k][c], HEAT[k + 1][c], u));
}
function clip(root) {
  const view = $("[data-part=view]", root);
  const hist = $("[data-part=hist]", root);
  const low = $("[data-part=low]", root);
  const high = $("[data-part=high]", root);
  const out = (name) => $(`[data-out="${name}"]`, root);
  const W = 80;
  const H = 62;
  view.width = W;
  view.height = H;
  /* A made-up scene in degrees: a room at 20.5, a person, a warm laptop and a cold draught. */
  const temp = new Float32Array(W * H);
  const blob = (x, y, rx, ry, t, soft = 1.4) => {
    for (let j = 0; j < H; j++)
      for (let i = 0; i < W; i++) {
        const d = hypot((i - x) / rx, (j - y) / ry);
        const k = 1 / (1 + exp((d - 1) * 8 * soft));
        temp[j * W + i] = mix(temp[j * W + i], t, k);
      }
  };
  temp.fill(20.4);
  blob(66, 12, 13, 9, 17.6, 0.4);
  blob(34, 36, 8.5, 12, 28.6);
  blob(24.5, 36, 3, 11, 25.4);
  blob(43.5, 36, 3, 11, 25.4);
  blob(24, 47, 2.4, 2.6, 18.9);
  blob(44, 47, 2.4, 2.6, 19.1);
  blob(30, 54, 3.6, 11, 24.6);
  blob(38, 54, 3.6, 11, 24.6);
  blob(34, 31, 5.4, 6, 31.6);
  blob(34, 16, 5, 6.4, 34.2);
  blob(66, 44, 6, 4.2, 33.4);
  let seed = 11;
  const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 2 - 1;
  for (let i = 0; i < temp.length; i++) temp[i] += (rand() + rand() + rand()) * 0.42;
  const counts = new Float32Array(56);
  for (const t of temp) counts[clamp(floor((t - 12) * 2), 0, 55)]++;
  const c = view.getContext("2d");
  const image = c.createImageData(W, H);
  function draw() {
    const a = +low.value;
    const b = +high.value;
    for (let i = 0; i < temp.length; i++) {
      const [r, g, bl] = heat(clamp((temp[i] - a) / (b - a), 0, 1));
      image.data.set([r, g, bl, 255], i * 4);
    }
    c.putImageData(image, 0, 0);
    const [k, w, h] = fit(hist);
    const x = (t) => mix(8, w - 8, (t - 12) / 28);
    const top = max(...counts);
    k.fillStyle = css("--wash");
    k.fillRect(x(a), 4, x(b) - x(a), h - 26);
    counts.forEach((n, i) => {
      const t = 12 + i / 2;
      const inside = t >= a && t < b;
      k.fillStyle = inside ? css("--clay") : css("--soft");
      k.globalAlpha = inside ? 1 : 0.55;
      const tall = sqrt(n / top) * (h - 32);
      k.fillRect(x(t) + 0.5, h - 22 - tall, x(t + 0.5) - x(t) - 1, tall);
    });
    k.globalAlpha = 1;
    k.fillStyle = css("--soft");
    k.font = `12px ${css("--mono")}`;
    k.textBaseline = "bottom";
    k.textAlign = "center";
    for (const t of [15, 20, 25, 30, 35]) k.fillText(`${t}°`, x(t), h - 3);
    let lost = 0;
    for (const t of temp) if (t < a || t > b) lost++;
    out("low").textContent = `${a} °C`;
    out("high").textContent = `${b} °C`;
    const known = a === 20 && b === 30 ? "34.3%" : a === 15 && b === 37 ? "3.6%" : "not measured";
    out("rate").textContent = known;
    out("lost").textContent = `${round((lost / temp.length) * 100)}%`;
    for (const button of root.querySelectorAll("[data-range]")) button.setAttribute("aria-pressed", String(button.dataset.range === `${a},${b}`));
  }
  for (const input of [low, high]) input.addEventListener("input", draw);
  for (const button of root.querySelectorAll("[data-range]"))
    button.addEventListener("click", () => {
      [low.value, high.value] = button.dataset.range.split(",");
      draw();
    });
  animate(root, (dt) => dt || draw());
  draw();
}

/* ---------- The ring coupler, solved as four transmission lines ---------- */
const cx = (re, im = 0) => ({ re, im });
const add = (a, b) => cx(a.re + b.re, a.im + b.im);
const mul = (a, b) => cx(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
const div = (a, b) => {
  const d = b.re * b.re + b.im * b.im;
  return cx((a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d);
};
const size = (a) => hypot(a.re, a.im);
function solve(A, y) {
  const n = y.length;
  for (let k = 0; k < n; k++) {
    let p = k;
    for (let r = k + 1; r < n; r++) if (size(A[r][k]) > size(A[p][k])) p = r;
    [A[k], A[p]] = [A[p], A[k]];
    [y[k], y[p]] = [y[p], y[k]];
    for (let r = 0; r < n; r++) {
      if (r === k) continue;
      const f = div(A[r][k], A[k][k]);
      for (let c = k; c < n; c++) A[r][c] = add(A[r][c], mul(cx(-1), mul(f, A[k][c])));
      y[r] = add(y[r], mul(cx(-1), mul(f, y[k])));
    }
  }
  return y.map((v, k) => div(v, A[k][k]));
}
/* Ports in order round the ring: 2, 1, 3, 4. The last gap is three quarters of a wave, the others one quarter. */
const RING = [
  [0, 1, 0.25],
  [1, 2, 0.25],
  [2, 3, 0.25],
  [3, 0, 0.75],
];
const PORTS = [2, 1, 3, 4];
/* Node voltages for a unit wave entering one port, from the admittance of each line. */
export function coupler(ghz, input) {
  const A = Array.from({ length: 4 }, () => Array.from({ length: 4 }, () => cx(0)));
  const Y = 1 / (50 * Math.SQRT2);
  for (const [a, b, waves] of RING) {
    const angle = TAU * waves * (ghz / 1.8);
    const s = abs(sin(angle)) < 1e-6 ? 1e-6 : sin(angle);
    const self = cx(0, (-Y * cos(angle)) / s);
    const link = cx(0, Y / s);
    A[a][a] = add(A[a][a], self);
    A[b][b] = add(A[b][b], self);
    A[a][b] = add(A[a][b], link);
    A[b][a] = add(A[b][a], link);
  }
  for (let k = 0; k < 4; k++) A[k][k] = add(A[k][k], cx(1 / 50));
  const drive = [cx(0), cx(0), cx(0), cx(0)];
  drive[input] = cx(2 / 50);
  const v = solve(A, drive);
  /* What leaves each port: its voltage, less the wave that came in. */
  return { v, leaves: v.map((x, k) => (k === input ? add(x, cx(-1)) : x)) };
}
function ring(root) {
  const canvas = $("canvas", root);
  const slider = $("input", root);
  const choice = $(".choice", root);
  const out = (name) => $(`[data-out="${name}"]`, root);
  let input = 1;
  let clock = 0;
  const angles = [PI, PI * (2 / 3), PI / 3, 0];
  function draw(dt) {
    clock += dt;
    const ghz = +slider.value;
    const { v, leaves } = coupler(ghz, input);
    const [c, w, h] = fit(canvas);
    const wide = w > 460;
    const R = min(h * 0.33, w * (wide ? 0.21 : 0.3));
    const x0 = wide ? w * 0.29 : w / 2;
    const y0 = wide ? h * 0.47 : h * 0.3;
    const swing = cx(cos(clock * 4), sin(clock * 4));
    const shade = (value) => {
      const t = clamp(value, -1, 1);
      const to = t > 0 ? [232, 92, 44] : [64, 86, 190];
      const rest = getRest();
      return `rgb(${[0, 1, 2].map((k) => round(mix(rest[k], to[k], abs(t)))).join(",")})`;
    };
    c.lineCap = "butt";
    RING.forEach(([a, b, waves], n) => {
      const angle = TAU * waves * (ghz / 1.8);
      const s = abs(sin(angle)) < 1e-4 ? 1e-4 : sin(angle);
      const t0 = angles[a];
      const t1 = n === 3 ? -PI : angles[b];
      const parts = n === 3 ? 72 : 24;
      for (let i = 0; i < parts; i++) {
        const u = (i + 0.5) / parts;
        const here = add(mul(v[a], cx(sin(angle * (1 - u)) / s)), mul(v[b], cx(sin(angle * u) / s)));
        c.strokeStyle = shade(mul(here, swing).re);
        c.lineWidth = 11;
        c.beginPath();
        c.arc(x0, y0, R, mix(t0, t1, i / parts), mix(t0, t1, (i + 1.15) / parts), true);
        c.stroke();
      }
    });
    c.font = `600 15px ${css("--sans")}`;
    c.textAlign = "center";
    c.textBaseline = "middle";
    angles.forEach((t, k) => {
      const px = (r) => [x0 + cos(t) * r, y0 + sin(t) * r];
      const power = size(leaves[k]);
      c.lineWidth = 8;
      c.strokeStyle = k === input ? css("--clay") : shade(mul(leaves[k], swing).re);
      c.beginPath();
      c.moveTo(...px(R + 5));
      c.lineTo(...px(R * 1.32));
      c.stroke();
      const [lx, ly] = px(R * 1.32 + 17);
      c.fillStyle = k === input ? css("--clay") : css("--card");
      c.strokeStyle = css("--edge");
      c.lineWidth = 2;
      c.globalAlpha = k === input ? 1 : 0.45 + 0.55 * min(1, power * 1.4);
      c.beginPath();
      c.arc(lx, ly, 15, 0, TAU);
      c.fill();
      c.stroke();
      c.globalAlpha = 1;
      c.fillStyle = k === input ? css("--on-clay") : css("--ink");
      c.fillText(PORTS[k], lx, ly + 1);
    });
    /* power against frequency */
    const L = wide ? w * 0.61 : 40;
    const Rr = w - 10;
    const top = wide ? 26 : h * 0.64;
    const base = wide ? h - 40 : h - 24;
    const X = (f) => mix(L, Rr, (f - 1.2) / 1.2);
    const Yv = (db) => mix(top, base, clamp(-db / 40, 0, 1));
    c.font = `12px ${css("--mono")}`;
    c.textAlign = "right";
    for (const db of [0, -10, -20, -30, -40]) {
      c.strokeStyle = css("--line");
      c.lineWidth = 1;
      c.beginPath();
      c.moveTo(L, Yv(db));
      c.lineTo(Rr, Yv(db));
      c.stroke();
      c.fillStyle = css("--soft");
      c.fillText(db, L - 6, Yv(db));
    }
    c.textAlign = "center";
    c.textBaseline = "top";
    c.fillText("1.8 GHz", X(1.8), base + 6);
    const tone = { 1: css("--ink"), 2: css("--clay"), 3: css("--charge"), 4: css("--night") };
    PORTS.forEach((port, k) => {
      c.strokeStyle = tone[port];
      c.lineWidth = 2.5;
      c.setLineDash(k === input ? [5, 4] : []);
      c.beginPath();
      curves[input][k].forEach(([f, db]) => c.lineTo(X(f), Yv(db)));
      c.stroke();
    });
    c.setLineDash([]);
    c.strokeStyle = css("--soft");
    c.lineWidth = 1;
    c.beginPath();
    c.moveTo(X(ghz), top);
    c.lineTo(X(ghz), base);
    c.stroke();
    out("ghz").textContent = `${ghz.toFixed(2)} GHz`;
    PORTS.forEach((port, k) => {
      const db = 20 * log10(max(1e-3, size(leaves[k])));
      const cell = out(`p${port}`);
      cell.textContent = db < -45 ? "nothing" : `${db.toFixed(1)} dB`.replace("-", "−");
      cell.parentElement.style.setProperty("--tone", tone[port]);
    });
  }
  const getRest = () => (document.documentElement.getAttribute("data-view") === "wifi" ? [44, 40, 96] : [226, 216, 200]);
  const curves = [0, 1, 2, 3].map((from) =>
    PORTS.map((_, k) =>
      Array.from({ length: 81 }, (_, i) => {
        const f = 1.2 + i * 0.015;
        return [f, 20 * log10(max(1e-3, size(coupler(f, from).leaves[k])))];
      })
    )
  );
  choice.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    for (const x of choice.children) x.setAttribute("aria-pressed", String(x === b));
    input = PORTS.indexOf(+b.dataset.port);
    draw(0);
  });
  slider.addEventListener("input", () => draw(0));
  animate(root, draw);
}

/* ---------- Two imperfect sensors and one good estimate ---------- */
function fusion(root) {
  const canvas = $("canvas", root);
  const slider = $("input", root);
  const out = $("[data-out=error]", root);
  const RATE = 100;
  const SPAN = 9 * RATE;
  const log = [];
  let t = 0;
  let gyro = 0;
  let guess = 0;
  let owed = 0;
  const bell = () => random() + random() + random() + random() - 2;
  const angle = (s) => 14 * sin(s * 0.9) + 9 * sin(s * 2.1 + 1) * sin(s * 0.31);
  function step() {
    const before = angle(t);
    t += 1 / RATE;
    const truth = angle(t);
    /* The gyroscope measures how fast it turns, with a small constant error. */
    const rate = (truth - before) * RATE + 2.2 + bell() * 3;
    /* The accelerometer sees gravity, plus the vibration of the motors. */
    const accel = truth + bell() * 9 + 5 * sin(t * 61);
    const trust = (+slider.value / 100) ** 2 * 0.25;
    gyro += rate / RATE;
    guess += rate / RATE;
    guess += trust * (accel - guess);
    if (gyro > 60) gyro -= 60;
    log.push([truth, accel, gyro, guess]);
    if (log.length > SPAN) log.shift();
  }
  for (let i = 0; i < SPAN; i++) step();
  function draw(dt) {
    owed = min(0.2, owed + dt);
    while (owed > 1 / RATE) {
      step();
      owed -= 1 / RATE;
    }
    const [c, w, h] = fit(canvas);
    const y = (v) => h * 0.5 - (v / 42) * (h * 0.46);
    const x = (i) => (i / SPAN) * w;
    c.save();
    c.beginPath();
    c.rect(0, 0, w, h);
    c.clip();
    c.strokeStyle = css("--line");
    c.lineWidth = 1;
    c.beginPath();
    c.moveTo(0, y(0));
    c.lineTo(w, y(0));
    c.stroke();
    const trace = (k, color, width, alpha) => {
      c.strokeStyle = color;
      c.lineWidth = width;
      c.globalAlpha = alpha;
      c.beginPath();
      for (let i = 0; i < log.length; i += k === 1 ? 2 : 3) {
        const v = log[i][k];
        if (k === 2 && i > 2 && abs(v - log[max(0, i - 3)][k]) > 30) c.moveTo(x(i), y(v));
        else c.lineTo(x(i), y(v));
      }
      c.stroke();
      c.globalAlpha = 1;
    };
    trace(1, css("--charge"), 1, 0.75);
    trace(2, css("--night"), 2, 1);
    trace(0, css("--soft"), 5, 0.45);
    trace(3, css("--clay"), 2.5, 1);
    c.restore();
    let sum = 0;
    for (const [truth, , , g] of log) sum += (truth - g) ** 2;
    out.textContent = `${sqrt(sum / log.length).toFixed(1)}°`;
  }
  slider.addEventListener("input", () => {
    /* Show the new setting at once, not nine seconds later. */
    if (!reduced.matches) return;
    for (let i = 0; i < SPAN; i++) step();
    draw(0);
  });
  animate(root, draw);
}

/* ---------- The shortest way to a shelf ---------- */
const COLS = 8;
const ROWS = 10;
const shelf = (x, y) => (x === 2 || (x >= 4 && x <= 6)) && ((y >= 1 && y <= 3) || (y >= 5 && y <= 7));
const GOODS = { "2,2": "Bread", "4,1": "Milk", "6,3": "Eggs", "5,5": "Tea", "2,6": "Rice", "6,7": "Fruit", "4,6": "Soap" };
export function route(from, to) {
  const key = ([x, y]) => `${x},${y}`;
  const far = ([x, y]) => abs(x - to[0]) + abs(y - to[1]);
  const open = [[far(from), 0, from]];
  const cost = { [key(from)]: 0 };
  const parent = {};
  const seen = [];
  while (open.length) {
    open.sort((a, b) => a[0] - b[0] || b[1] - a[1]);
    const [, g, here] = open.shift();
    if (g > cost[key(here)]) continue;
    seen.push(here);
    if (far(here) === 0) {
      const path = [here];
      while (parent[key(path[0])]) path.unshift(parent[key(path[0])]);
      return { path, seen };
    }
    for (const [dx, dy] of [
      [1, 0],
      [-1, 0],
      [0, 1],
      [0, -1],
    ]) {
      const next = [here[0] + dx, here[1] + dy];
      if (next[0] < 0 || next[1] < 0 || next[0] >= COLS || next[1] >= ROWS) continue;
      if (shelf(...next) && far(next) > 0) continue;
      if (cost[key(next)] <= g + 1) continue;
      cost[key(next)] = g + 1;
      parent[key(next)] = here;
      open.push([g + 1 + far(next), g + 1, next]);
    }
  }
  return { path: [from], seen };
}
function aisles(root) {
  const canvas = $("canvas", root);
  const list = $(".choice", root);
  const out = $("[data-out=steps]", root);
  let cart = [0, 9];
  let goal = [2, 2];
  let found = route(cart, goal);
  let walked = 0;
  const names = Object.entries(GOODS);
  for (const [at, name] of names) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = name;
    b.dataset.at = at;
    b.setAttribute("aria-pressed", String(at === "2,2"));
    list.append(b);
  }
  function go(to) {
    const step = min(found.path.length - 1, floor(walked));
    cart = found.path[shelf(...found.path[step]) ? step - 1 : step];
    goal = to;
    found = route(cart, goal);
    walked = 0;
    for (const b of list.children) b.setAttribute("aria-pressed", String(b.dataset.at === `${to[0]},${to[1]}`));
    out.textContent = `${found.path.length - 1} steps`;
    draw(0);
  }
  list.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (b) go(b.dataset.at.split(",").map(Number));
  });
  canvas.addEventListener("click", (e) => {
    const r = canvas.getBoundingClientRect();
    const x = floor(((e.clientX - r.left) / r.width) * COLS);
    const y = floor(((e.clientY - r.top) / r.height) * ROWS);
    go([clamp(x, 0, COLS - 1), clamp(y, 0, ROWS - 1)]);
  });
  function draw(dt) {
    const last = found.path.length - 1 - (shelf(...goal) ? 1 : 0);
    walked = reduced.matches ? 0 : min(last, walked + dt * 3.2);
    const [c, w, h] = fit(canvas);
    const s = w / COLS;
    const v = h / ROWS;
    const middle = ([x, y]) => [(x + 0.5) * s, (y + 0.5) * v];
    for (let y = 0; y < ROWS; y++)
      for (let x = 0; x < COLS; x++) {
        c.fillStyle = shelf(x, y) ? css("--night") : css("--wash");
        c.fillRect(x * s + 1.5, y * v + 1.5, s - 3, v - 3);
      }
    c.globalAlpha = 0.24;
    c.fillStyle = css("--clay");
    for (const [x, y] of found.seen) if (!shelf(x, y)) c.fillRect(x * s + 1.5, y * v + 1.5, s - 3, v - 3);
    c.globalAlpha = 1;
    c.strokeStyle = css("--clay");
    c.lineWidth = 5;
    c.lineCap = "round";
    c.lineJoin = "round";
    c.beginPath();
    found.path.forEach((p) => shelf(...p) || c.lineTo(...middle(p)));
    c.stroke();
    c.font = `600 ${s < 48 ? 11 : 13}px ${css("--sans")}`;
    c.textAlign = "center";
    c.textBaseline = "middle";
    c.fillStyle = css("--paper");
    for (const [at, name] of names) c.fillText(name, ...middle(at.split(",").map(Number)));
    const [gx, gy] = middle(goal);
    c.lineWidth = 3;
    c.strokeRect(gx - s / 2 + 3, gy - v / 2 + 3, s - 6, v - 6);
    const k = floor(walked);
    const a = middle(found.path[k]);
    const b = middle(found.path[min(k + 1, found.path.length - 1)]);
    const px = mix(a[0], b[0], walked - k);
    const py = mix(a[1], b[1], walked - k);
    c.fillStyle = css("--clay");
    c.strokeStyle = css("--card");
    c.beginPath();
    c.arc(px, py, min(s, v) * 0.27, 0, TAU);
    c.fill();
    c.stroke();
  }
  out.textContent = `${found.path.length - 1} steps`;
  animate(root, draw);
}

for (const [id, make] of Object.entries({ light, clip, ring, fusion, aisles })) {
  const root = document.getElementById(id);
  if (root) make(root);
}
