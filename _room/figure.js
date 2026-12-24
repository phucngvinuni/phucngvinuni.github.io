/* Small helpers shared by the interactive figures. */
const { min, round } = Math;
export const TAU = Math.PI * 2;
export const $ = (s, root = document) => root.querySelector(s);
export const reduced = matchMedia("(prefers-reduced-motion: reduce)");
export const ratio = () => min(2, devicePixelRatio || 1);
export const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
export const mix = (a, b, t) => a + (b - a) * t;

/* Calls draw(dt) on every frame while the figure is on screen, or once when motion is reduced.
   When draw returns false, nothing moves by itself any more. Calling the function that animate returns starts it again. */
export function animate(root, draw) {
  let raf = 0;
  let last = 0;
  let seen = false;
  const tick = (now) => {
    raf = requestAnimationFrame(tick);
    const dt = min(0.06, (now - last) / 1000);
    if (dt < 0.015) return;
    last = now;
    if (draw(dt) === false) cancelAnimationFrame(raf);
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
  return sync;
}
/* Matches a canvas to its size on the page and clears it. */
export function fit(canvas) {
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
