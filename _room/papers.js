/* The pictures of the papers. Point at one and it moves. Click it and it opens, with a few words about what it shows.
   site.js loads this file when somebody comes near the list. */
import { Painter } from "./ink.js";
import { DRAWINGS, paint } from "./drawings.js";
import { $, reduced } from "./figure.js";

const { max, min, round } = Math;
const pictures = [...document.querySelectorAll(".paper-thumb")];
const canvas = document.createElement("canvas");
const made = new Map();
let painter = null;
let place = null; // what the canvas is in
let name = "";
let start = 0;
let seconds = 0;
let request = 0;
const from = [0, 0]; // how far it was turned

function draw() {
  const wifi = document.documentElement.dataset.view === "wifi";
  const key = name + wifi;
  if (!made.has(key)) made.set(key, DRAWINGS[name](wifi));
  const drawing = made.get(key);
  canvas.style.background = drawing.back[wifi ? 1 : 0];
  paint(painter, drawing, wifi, seconds, from);
}
function run(now) {
  request = requestAnimationFrame(run);
  start ||= now;
  seconds = (now - start) / 1000;
  draw();
}
function stop() {
  cancelAnimationFrame(request);
  canvas.remove();
  place = null;
}
function show(where, drawing) {
  if (place === where && name === drawing) return;
  stop();
  try {
    painter ??= new Painter(canvas);
  } catch (err) {
    painter = { slow: true };
  }
  /* Without a graphics chip the still picture stays. */
  if (painter.slow) return;
  [place, name, start, seconds] = [where, drawing, 0, 0];
  from.fill(0);
  where.append(canvas);
  size();
  if (reduced.matches) draw();
  else request = requestAnimationFrame(run);
}
function size() {
  const sharp = min(2, devicePixelRatio || 1);
  painter.resize(round(canvas.clientWidth * sharp), round(canvas.clientHeight * sharp));
}

/* ---------- Opened ---------- */
const dialog = document.createElement("dialog");
dialog.className = "closer";
dialog.setAttribute("aria-labelledby", "closer-title");
dialog.innerHTML = `<div class="scene"></div>
  <div class="about">
    <h2 id="closer-title"></h2>
    <p></p>
    <p class="actions">
      <button type="button" class="button" autofocus>Close</button>
      <button type="button" class="toggle">Next picture</button>
      <a>Read the paper</a>
    </p>
  </div>`;
document.body.append(dialog);
const scene = $(".scene", dialog);
let now = null;
function open(picture) {
  now = picture;
  const paper = picture.closest(".paper");
  const link = $("h3 a", paper);
  $("h2", dialog).textContent = $("h3", paper).textContent.trim().split(":")[0];
  $(".about p", dialog).textContent = picture.dataset.note;
  $("a", dialog).hidden = !link;
  if (link) $("a", dialog).href = link.href;
  stop();
  scene.replaceChildren(...[...picture.querySelectorAll("img")].map((img) => img.cloneNode()));
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop = 0;
  show(scene, picture.dataset.drawing);
  if (place) $(".about p", dialog).append(" Drag it to look around.");
}
const step = (by) => {
  const shown = pictures.filter((p) => !p.closest("[hidden]"));
  open(shown[(shown.indexOf(now) + by + shown.length) % shown.length]);
};
$(".button", dialog).addEventListener("click", () => dialog.close());
$(".toggle", dialog).addEventListener("click", () => step(1));
dialog.addEventListener("click", (e) => e.target === dialog && dialog.close());
dialog.addEventListener("close", () => {
  stop();
  now.focus();
});

/* Drag to look around. */
let drag = null;
canvas.addEventListener("pointerdown", (e) => {
  if (place !== scene || e.button) return;
  canvas.setPointerCapture(e.pointerId);
  drag = [e.clientX, e.clientY, ...from];
});
canvas.addEventListener("pointermove", (e) => {
  if (!drag || !canvas.hasPointerCapture(e.pointerId)) return;
  from[0] = max(-0.75, min(0.75, drag[2] - (e.clientX - drag[0]) * 0.006));
  if (e.pointerType === "mouse") from[1] = max(-0.5, min(0.7, drag[3] + (e.clientY - drag[1]) * 0.005));
  if (reduced.matches) draw();
});
canvas.addEventListener("lostpointercapture", () => (drag = null));
addEventListener("resize", () => place && (size(), draw()));

/* ---------- In the list ---------- */
const gone = new IntersectionObserver((list) => list.forEach((e) => !e.isIntersecting && e.target === place && stop()));
for (const one of pictures) {
  const go = () => !reduced.matches && !dialog.open && show(one, one.dataset.drawing);
  const leave = () => place === one && stop();
  gone.observe(one);
  one.addEventListener("pointerenter", (e) => e.pointerType === "mouse" && go());
  one.addEventListener("pointerleave", leave);
  one.addEventListener("focus", () => one.matches(":focus-visible") && go());
  one.addEventListener("blur", leave);
  one.addEventListener("click", () => open(one));
}
/* The pointer or the keyboard was already there when this file was asked for. */
const first = $(".paper-thumb:focus-visible") || (matchMedia("(hover: hover)").matches && $(".paper-thumb:hover"));
if (first && !reduced.matches) show(first, first.dataset.drawing);
