/* The simulated Wi-Fi link: a direct path, one reflection per wall and piece of furniture,
   and one path per body joint, summed for each subcarrier. No recorded data is involved. */
const { sin, cos, hypot, max, min, round, floor, PI } = Math;
const TAU = PI * 2;
const C = 2.998e8;
export const SUB = 56;
const LOW = 5.21e9;
const STEP = 80e6 / (SUB - 1);
const SCATTER = [0.34, 0.16, 0.16, 0.16, 0.16, 0.16, 0.16, 0.34, 0.34, 0.16, 0.2, 0.16, 0.16, 0.16, 0.16, 0.16, 0.16];

export const distance = (a, b) => hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/* Adds one path to every subcarrier. Neighbours differ by a fixed rotation, so two trig calls cover all of them. */
function add(re, im, length, gain) {
  const first = (-TAU * LOW * length) / C;
  const turn = (-TAU * STEP * length) / C;
  const tc = cos(turn);
  const ts = sin(turn);
  let c = cos(first) * gain;
  let s = sin(first) * gain;
  for (let k = 0; k < SUB; k++) {
    re[k] += c;
    im[k] += s;
    const next = c * tc - s * ts;
    s = s * tc + c * ts;
    c = next;
  }
}

export function makeLink(room) {
  const { tx, rx, w, d, h } = room;
  const re0 = new Float64Array(SUB);
  const im0 = new Float64Array(SUB);
  add(re0, im0, distance(tx, rx), 1 / distance(tx, rx));
  for (const mirror of [
    [-w - tx[0], tx[1], tx[2]],
    [w - tx[0], tx[1], tx[2]],
    [tx[0], tx[1], -d - tx[2]],
    [tx[0], tx[1], d - tx[2]],
    [tx[0], -tx[1], tx[2]],
    [tx[0], 2 * h - tx[1], tx[2]],
  ])
    add(re0, im0, distance(mirror, rx), 0.55 / distance(mirror, rx));
  for (const [x, y, z, size] of room.reflectors) {
    const a = distance(tx, [x, y, z]);
    const b = distance(rx, [x, y, z]);
    add(re0, im0, a + b, (0.5 * size) / (a * b));
  }
  const re = new Float64Array(SUB);
  const im = new Float64Array(SUB);
  function sum(pose) {
    re.set(re0);
    im.set(im0);
    if (pose)
      pose.forEach((p, i) => {
        const a = distance(tx, p);
        const b = distance(rx, p);
        add(re, im, a + b, SCATTER[i] / (a * b));
      });
  }
  /* Signal strength per subcarrier. pose is a list of 17 points, or null for an empty room. */
  const strength = (pose) => {
    sum(pose);
    const out = new Float32Array(SUB);
    for (let k = 0; k < SUB; k++) out[k] = hypot(re[k], im[k]);
    return out;
  };
  /* Phase per subcarrier, unwrapped so that neighbours never differ by more than half a turn. */
  strength.phase = (pose) => {
    sum(pose);
    const out = new Float32Array(SUB);
    for (let k = 0; k < SUB; k++) {
      let p = Math.atan2(im[k], re[k]);
      if (k) p -= TAU * round((p - out[k - 1]) / TAU);
      out[k] = p;
    }
    return out;
  };
  return strength;
}

/* Indigo, magenta, orange, cream. The same colors as the Wi-Fi view of the site. */
const STOPS = [
  [0, 22, 20, 66],
  [0.28, 70, 34, 118],
  [0.52, 178, 48, 108],
  [0.72, 226, 92, 58],
  [0.88, 248, 170, 72],
  [1, 255, 238, 196],
];
export const LUT = new Uint8Array(256 * 3);
for (let i = 0; i < 256; i++) {
  const t = i / 255;
  let k = 0;
  while (k < STOPS.length - 2 && t > STOPS[k + 1][0]) k++;
  const u = (t - STOPS[k][0]) / (STOPS[k + 1][0] - STOPS[k][0]);
  for (let c = 0; c < 3; c++) LUT[i * 3 + c] = STOPS[k][c + 1] + (STOPS[k + 1][c + 1] - STOPS[k][c + 1]) * u;
}

/* Color limits that leave out the most extreme 2% at each end. */
export function limits(columns) {
  const all = [];
  for (const c of columns) all.push(...c);
  all.sort((a, b) => a - b);
  return [all[floor(all.length * 0.02)], all[floor(all.length * 0.985)]];
}

/* A heat map with time on x and one row per subcarrier (or per pitch), kept as a ring buffer. */
export class Strip {
  constructor(canvas, columns, rows = SUB) {
    this.canvas = canvas;
    this.columns = columns;
    this.rows = rows;
    this.ctx = canvas.getContext("2d");
    this.image = this.ctx.createImageData(columns, rows);
    this.buffer = document.createElement("canvas");
    this.buffer.width = columns;
    this.buffer.height = rows;
    this.bufferCtx = this.buffer.getContext("2d");
    this.head = 0;
    this.range = [0, 1];
  }
  fit(ratio) {
    const { canvas } = this;
    canvas.width = max(1, round(canvas.clientWidth * ratio));
    canvas.height = max(1, round(canvas.clientHeight * ratio));
  }
  put(x, strength) {
    const [low, high] = this.range;
    const span = high - low || 1;
    const { data } = this.image;
    for (let k = 0; k < this.rows; k++) {
      const v = max(0, min(255, round((255 * (strength[k] - low)) / span))) * 3;
      const o = (k * this.columns + x) * 4;
      data[o] = LUT[v];
      data[o + 1] = LUT[v + 1];
      data[o + 2] = LUT[v + 2];
      data[o + 3] = 255;
    }
  }
  push(strength) {
    this.put(this.head, strength);
    this.head = (this.head + 1) % this.columns;
  }
  fill(list) {
    list.forEach((s, x) => this.put(x, s));
    this.head = 0;
  }
  clear() {
    this.image.data.fill(0);
    this.head = 0;
  }
  /* Newest column on the right. */
  draw() {
    const { ctx, buffer, columns, rows, head } = this;
    const { width: w, height: h } = this.canvas;
    this.bufferCtx.putImageData(this.image, 0, 0);
    const cut = round(((columns - head) / columns) * w);
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(buffer, head, 0, columns - head, rows, 0, 0, cut, h);
    if (head) ctx.drawImage(buffer, 0, 0, head, rows, cut, 0, w - cut, h);
  }
}
