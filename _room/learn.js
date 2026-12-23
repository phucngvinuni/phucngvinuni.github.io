/* "Watch it learn": the C++ layers from CNNfrom_scratchcpp, compiled to WebAssembly (see scratch/), train on MNIST in the page.
   Every digit is guessed before it is learned, so the curve shows how well the network reads digits it has not seen. */
import { $, css, fit } from "./figure.js";
import { drawingPad } from "./pad.js";

const { max, min, abs, round, floor } = Math;
const FILTERS = 6;
const BATCH = 16;
const RATE = 0.1 / BATCH;
const WINDOW = 100;
const root = $("#learn");

async function load() {
  const { wasmSrc: wasm, digitsSrc: digits, labelsSrc: labels } = root.dataset;
  let memory;
  const system = {
    fd_close: () => 0,
    fd_seek: () => 0,
    fd_write: () => 0,
    random_get(at, size) {
      crypto.getRandomValues(new Uint8Array(memory.buffer, at, size));
      return 0;
    },
  };
  const [program, facts, sheet] = await Promise.all([
    fetch(wasm)
      .then((r) => r.arrayBuffer())
      .then((code) => WebAssembly.instantiate(code, { wasi_snapshot_preview1: system })),
    fetch(labels).then((r) => r.json()),
    new Promise((done, fail) => {
      const img = new Image();
      img.onload = () => done(img);
      img.onerror = fail;
      img.src = digits;
    }),
  ]);
  const net = program.instance.exports;
  memory = net.memory;
  net._initialize();
  const c = document.createElement("canvas");
  c.width = sheet.width;
  c.height = sheet.height;
  const g = c.getContext("2d", { willReadFrequently: true });
  g.drawImage(sheet, 0, 0);
  const { data } = g.getImageData(0, 0, c.width, c.height);
  /* Digit number i, back on its 28 by 28 square. */
  const digit = (i) => {
    const out = new Float32Array(784);
    const x0 = (i % facts.wide) * 24;
    const y0 = floor(i / facts.wide) * 24;
    for (let y = 0; y < 24; y++) for (let x = 0; x < 24; x++) out[(y + 2) * 28 + x + 2] = data[((y0 + y) * c.width + x0 + x) * 4] / 255;
    return out;
  };
  const show = (picture) => new Float32Array(memory.buffer, net.picture(), 784).set(picture);
  /* The memory can grow during a call, so look at it only afterwards. */
  const list = (at, length) => Array.from(new Float32Array(memory.buffer, at, length));
  return {
    facts,
    digit,
    create: net.create,
    update: net.update,
    learn(picture, label) {
      show(picture);
      return net.learn(label);
    },
    guess(picture) {
      show(picture);
      const at = net.guess();
      return list(at, 10);
    },
    weights() {
      const at = net.weights();
      return list(at, FILTERS * 9);
    },
  };
}

async function start() {
  const part = (name) => $(`[data-part="${name}"]`, root);
  const out = (name) => $(`[data-out="${name}"]`, root);
  const go = part("go");
  const over = part("over");
  let net;
  try {
    net = await load();
  } catch (err) {
    out("text").textContent = "This browser could not start the network.";
    return;
  }
  const { train } = net.facts;
  const all = net.facts.labels.length;
  const label = (i) => +net.facts.labels[i];
  let running = false;
  let seen = 0;
  let rounds = 1;
  let recent = [];
  let curve = [];
  let current = null;
  let exam = null;
  let share = Array(10).fill(0.1);
  const three = [
    [82, 78],
    [130, 58],
    [182, 74],
    [190, 108],
    [170, 132],
    [128, 140],
    [176, 150],
    [198, 180],
    [188, 214],
    [142, 230],
    [84, 212],
  ];
  const sketch = drawingPad(part("pad"), three, () => {
    read();
    drawBars();
  });

  function read() {
    const digit = sketch.digit();
    share = digit ? net.guess(digit) : Array(10).fill(0);
    const best = share.indexOf(max(...share));
    out("guess").textContent = !digit ? "Draw a digit" : share[best] < 0.35 ? "I cannot tell" : `Looks like a ${best}`;
  }
  function reset() {
    net.create();
    running = false;
    seen = 0;
    rounds = 1;
    recent = [];
    curve = [];
    exam = null;
    current = null;
    go.textContent = "Start training";
    out("seen").textContent = "";
    out("text").textContent = "Its weights are random numbers, so it is right about one time in ten.";
    read();
    draw();
  }
  /* One digit: guess it, compare, and adjust. */
  function study() {
    const i = seen % train;
    current = net.digit(i);
    recent.push(net.learn(current, label(i)));
    if (recent.length > WINDOW) recent.shift();
    seen++;
    if (seen % BATCH === 0) net.update(RATE);
    if (seen % 20 === 0) curve.push(recent.reduce((a, b) => a + b, 0) / recent.length);
    if (seen % train === 0) {
      running = false;
      exam = { at: train, right: 0 };
    }
  }
  function sit() {
    const p = net.guess(net.digit(exam.at));
    exam.right += p.indexOf(max(...p)) === label(exam.at);
    if (++exam.at < all) return;
    const score = round((100 * exam.right) / (all - train));
    out("text").textContent =
      `It has seen ${train.toLocaleString("en")} digits${rounds > 1 ? `, ${rounds} times each` : " once"}. ` +
      `On ${all - train} other digits that it never trained on, it is right ${score}% of the time.`;
    exam = null;
    rounds++;
    go.textContent = "Another round";
  }

  function drawCurve() {
    const [c, w, h] = fit(part("curve"));
    const [left, right, top, base] = [40, w - 8, 10, h - 26];
    const wide = max(train, seen);
    const X = (n) => left + ((right - left) * n) / wide;
    const Y = (v) => base + (top - base) * v;
    c.font = `12px ${css("--mono")}`;
    c.fillStyle = css("--soft");
    c.strokeStyle = css("--line");
    c.lineWidth = 1;
    c.textBaseline = "middle";
    c.textAlign = "right";
    for (const v of [0, 0.5, 1]) {
      c.beginPath();
      c.moveTo(left, Y(v));
      c.lineTo(right, Y(v));
      c.stroke();
      c.fillText(`${v * 100}%`, left - 6, Y(v));
    }
    c.textBaseline = "bottom";
    c.textAlign = "left";
    c.fillText("0", left, h - 2);
    c.textAlign = "right";
    c.fillText(`${wide.toLocaleString("en")} digits`, right, h - 2);
    c.setLineDash([5, 5]);
    c.beginPath();
    c.moveTo(left, Y(0.1));
    c.lineTo(right, Y(0.1));
    c.stroke();
    c.setLineDash([]);
    if (!curve.length) return;
    c.strokeStyle = css("--clay");
    c.lineWidth = 3;
    c.lineJoin = "round";
    c.beginPath();
    c.moveTo(X(0), Y(0.1));
    curve.forEach((v, i) => c.lineTo(X((i + 1) * 20), Y(v)));
    c.stroke();
  }
  /* Positive weights in clay, negative ones in blue, and the size of the weight as strength. */
  function drawFilters() {
    const [c, w] = fit(part("filters"));
    const list = net.weights();
    const gap = w * 0.035;
    const size = (w - gap * (FILTERS - 1)) / FILTERS;
    const most = max(0.6, ...list.map(abs));
    for (let f = 0; f < FILTERS; f++)
      for (let k = 0; k < 9; k++) {
        const v = list[f * 9 + k] / most;
        const s = size / 3;
        const [x, y] = [f * (size + gap) + (k % 3) * s, floor(k / 3) * s];
        c.fillStyle = css("--wash");
        c.fillRect(x, y, s - 1.5, s - 1.5);
        c.globalAlpha = min(1, abs(v));
        c.fillStyle = css(v > 0 ? "--clay" : "--night");
        c.fillRect(x, y, s - 1.5, s - 1.5);
        c.globalAlpha = 1;
      }
  }
  function drawCurrent() {
    const canvas = part("now");
    canvas.width = canvas.height = 28;
    const c = canvas.getContext("2d");
    const picture = c.createImageData(28, 28);
    (current || net.digit(0)).forEach((v, i) => picture.data.set([v * 255, v * 255, v * 255, 255], i * 4));
    c.putImageData(picture, 0, 0);
  }
  function drawBars() {
    const best = max(...share);
    root.querySelectorAll("[data-part=bars] li").forEach((li, i) => {
      li.style.setProperty("--share", share[i]);
      li.classList.toggle("best", share[i] === best && best >= 0.35);
    });
  }

  function draw() {
    drawCurve();
    drawFilters();
    drawCurrent();
    drawBars();
  }
  let count = 0;
  function frame() {
    if (!running && !exam) return;
    requestAnimationFrame(frame);
    const until = performance.now() + 11;
    while (performance.now() < until && (running || exam)) (exam ? sit : study)();
    out("seen").textContent = `${seen.toLocaleString("en")} digits seen, ${round(
      (100 * recent.reduce((a, b) => a + b, 0)) / recent.length
    )}% of the last ${recent.length} right`;
    if (count++ % 6 === 0 || !running) read();
    draw();
  }

  go.addEventListener("click", () => {
    if (exam) return;
    running = !running;
    go.textContent = running ? "Pause" : "Go on";
    if (!running) return;
    out("text").textContent = "It guesses each digit first, looks at the answer, and changes its weights a little.";
    requestAnimationFrame(frame);
  });
  over.addEventListener("click", reset);
  part("clear").addEventListener("click", () => {
    sketch.clear();
    read();
    drawBars();
  });
  net.create();
  root.classList.add("ready");
  reset();
  new ResizeObserver(draw).observe(root);
  new MutationObserver(draw).observe(document.documentElement, { attributes: true, attributeFilter: ["data-view"] });
}
/* The network and the digits are only loaded when someone gets close. */
if (root)
  new IntersectionObserver(
    ([entry], me) => {
      if (!entry.isIntersecting) return;
      me.disconnect();
      start();
    },
    { rootMargin: "600px" }
  ).observe(root);
