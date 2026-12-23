/* A square to draw a digit on, and the digit in the form that networks trained on MNIST expect. */
const { max, min, floor, round } = Math;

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

/* strokes: a digit to begin with, as a list of [x, y] points on a 280 by 280 square.
   changed(drawing) runs after every stroke, with true while the pointer is still down. */
export function drawingPad(canvas, strokes, changed) {
  const c = canvas.getContext("2d", { willReadFrequently: true });
  canvas.width = canvas.height = 280;
  let empty = true;
  let fresh = false;
  let from = null;
  const wipe = () => {
    c.fillStyle = "#000";
    c.fillRect(0, 0, 280, 280);
    empty = true;
  };
  const line = (x0, y0, x1, y1) => {
    c.strokeStyle = "#fff";
    c.lineWidth = 21;
    c.lineCap = "round";
    c.lineJoin = "round";
    c.beginPath();
    c.moveTo(x0, y0);
    c.lineTo(x1, y1);
    c.stroke();
    empty = false;
  };
  const at = (e) => {
    const r = canvas.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * 280, ((e.clientY - r.top) / r.height) * 280];
  };
  canvas.addEventListener("pointerdown", (e) => {
    if (!fresh) wipe();
    fresh = true;
    from = at(e);
    canvas.setPointerCapture(e.pointerId);
    line(...from, from[0] + 0.1, from[1]);
    e.preventDefault();
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!from) return;
    const to = at(e);
    line(...from, ...to);
    from = to;
    changed(true);
  });
  const lift = () => {
    if (from) changed(false);
    from = null;
  };
  canvas.addEventListener("pointerup", lift);
  canvas.addEventListener("pointercancel", lift);
  wipe();
  strokes.slice(1).forEach((p, i) => line(...strokes[i], ...p));
  return {
    digit: () => (empty ? null : toDigit(canvas)),
    clear() {
      wipe();
      fresh = true;
    },
  };
}
