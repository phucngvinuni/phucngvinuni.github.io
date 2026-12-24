/* Point at the picture of a paper, or tap it, and it shows its idea. site.js loads this when it is first needed. */
import { Painter } from "./ink.js";
import { DRAWINGS, paint } from "./drawings.js";

const canvas = document.createElement("canvas");
canvas.setAttribute("aria-hidden", "true");
const made = new Map();
let painter = null;
let frame = null;
let start = 0;
let request = 0;

function draw(now) {
  request = requestAnimationFrame(draw);
  start ||= now;
  const wifi = document.documentElement.dataset.view === "wifi";
  const key = frame.dataset.drawing + (wifi ? "-wifi" : "");
  if (!made.has(key)) made.set(key, DRAWINGS[frame.dataset.drawing](wifi));
  const drawing = made.get(key);
  canvas.style.background = drawing.back[wifi ? 1 : 0];
  paint(painter, drawing, wifi, (now - start) / 1000);
}
function stop() {
  cancelAnimationFrame(request);
  canvas.remove();
  frame = null;
}
function play(next) {
  if (next === frame) return;
  if (frame) stop();
  try {
    painter ??= new Painter(canvas);
  } catch (err) {
    painter = { slow: true };
  }
  if (painter.slow) return;
  frame = next;
  start = 0;
  frame.append(canvas);
  const sharp = Math.min(2, devicePixelRatio || 1);
  painter.resize(Math.round(canvas.clientWidth * sharp), Math.round(canvas.clientHeight * sharp));
  request = requestAnimationFrame(draw);
}

const gone = new IntersectionObserver((list) => list.forEach((e) => !e.isIntersecting && e.target === frame && stop()));
for (const one of document.querySelectorAll(".paper-thumb")) {
  gone.observe(one);
  one.addEventListener("pointerenter", (e) => e.pointerType === "mouse" && play(one));
  one.addEventListener("pointerleave", (e) => e.pointerType === "mouse" && frame === one && stop());
  one.addEventListener("click", () => (frame === one ? stop() : play(one)));
}
/* The pointer was already there when this file was asked for. */
const first = document.querySelector(".paper-thumb:hover");
if (first) play(first);
