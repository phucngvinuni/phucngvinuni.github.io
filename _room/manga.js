/* Lets the panels of the page /story/ move: the one under the pointer, or on a touch screen the one in the middle. */
import { Painter } from "./ink.js";
import { makePanel, paintPanel } from "./story.js";
import { reduced } from "./figure.js";

const cells = [...document.querySelectorAll(".cell")];
const shown = document.createElement("canvas");
shown.setAttribute("aria-hidden", "true");
const context = shown.getContext("2d");
const made = new Map();
let painter = null;
let cell = null;
let start = 0;
let request = 0;

function run(now) {
  request = requestAnimationFrame(run);
  start ||= now;
  const { panel } = cell.querySelector(".art").dataset;
  const wifi = document.documentElement.dataset.view === "wifi";
  const key = panel + wifi;
  if (!made.has(key)) made.set(key, makePanel(panel, wifi));
  const s = made.get(key);
  if (shown.width !== s.size[0] || shown.height !== s.size[1]) [shown.width, shown.height] = s.size;
  paintPanel(painter, s, context, (now - start) / 1000);
}
function stop() {
  cancelAnimationFrame(request);
  shown.remove();
  cell = null;
}
function play(next) {
  if (next === cell) return;
  if (cell) stop();
  if (!next || reduced.matches) return;
  try {
    painter ??= new Painter(document.createElement("canvas"));
  } catch (err) {
    painter = { slow: true };
  }
  /* Without a graphics chip the panels stay still. */
  if (painter.slow) return;
  cell = next;
  start = 0;
  cell.querySelector(".art").append(shown);
  request = requestAnimationFrame(run);
}

/* English or Vietnamese. The choice is remembered. */
const tale = document.querySelector(".tale");
const speak = (language) => (tale.lang = language);
try {
  if (localStorage.getItem("story") === "vi") speak("vi");
} catch (err) {
  /* English, then. */
}
document.querySelector("#story-language").addEventListener("click", () => {
  speak(tale.lang === "vi" ? "en" : "vi");
  try {
    localStorage.setItem("story", tale.lang);
  } catch (err) {
    /* The choice lasts for this page only. */
  }
});

for (const one of cells) {
  one.addEventListener("pointerenter", (e) => e.pointerType === "mouse" && play(one));
  one.addEventListener("pointerleave", (e) => e.pointerType === "mouse" && play(null));
}
if (!matchMedia("(hover: hover)").matches) {
  const middle = () => {
    const at = innerHeight / 2;
    play(
      cells.find((one) => {
        const { top, bottom } = one.getBoundingClientRect();
        return top < at && bottom > at;
      })
    );
  };
  addEventListener("scroll", middle, { passive: true });
  middle();
}
