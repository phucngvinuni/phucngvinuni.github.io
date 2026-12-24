/* The page "Open a Wi-Fi recording": reads a CSI log from an ESP32 and draws it. The file never leaves the browser. */
import { $, css, fit } from "./figure.js";
import { LUT } from "./channel.js";
import { EXAMPLE } from "./csi-example.js";

const { abs, max, min, round, floor, PI } = Math;
const LEFT = 58;
const FOOT = 30;

/* Blue for one direction, orange for the other, dark in between. */
const BOTH = new Uint8Array(256 * 3);
for (let i = 0; i < 256; i++) {
  const t = i / 127.5 - 1;
  const end = t < 0 ? [122, 152, 246] : [255, 154, 82];
  for (let c = 0; c < 3; c++) BOTH[i * 3 + c] = [22, 20, 66][c] + (end[c] - [22, 20, 66][c]) * abs(t) ** 0.8;
}

const nice = (span, want) => {
  const raw = span / want;
  const ten = 10 ** floor(Math.log10(raw));
  return [1, 2, 5, 10].map((k) => k * ten).find((k) => k >= raw);
};

function start() {
  const root = $("#viewer");
  if (!root) return;
  const part = (name) => $(`[data-part="${name}"]`, root);
  const out = (name) => $(`[data-out="${name}"]`, root);
  const say = $("#viewer-say");
  const picker = $("#viewer-file");
  const work = new Worker(root.dataset.workSrc);
  const waiting = new Map();
  let maps = {};
  let name = "example";
  let pick = {};
  let view = null;
  let at = null;
  let asked = 0;
  work.onmessage = ({ data }) => {
    waiting.get(data.id)?.(data);
    waiting.delete(data.id);
  };
  const ask = (what) =>
    new Promise((done) => {
      waiting.set(++asked, done);
      work.postMessage({ id: asked, pick, flat: part("level").checked, ...what });
    });

  /* Opens a file or the example. Returns false if there was no CSI in it. */
  async function open(what, title) {
    pick = {};
    const answer = await ask({ ...what, pick });
    if (answer.empty) return false;
    name = title;
    const { senders, fields, field } = answer;
    part("mac").replaceChildren(...senders.map(([mac, n]) => new Option(`${mac || "unknown"} (${n.toLocaleString("en")})`, mac)));
    part("mac").closest("label").hidden = senders.length < 2;
    part("field").replaceChildren(...fields.map((text, i) => new Option(text, i)));
    part("field").value = field;
    part("field").closest("label").hidden = fields.length < 2;
    show(answer);
    return true;
  }
  const again = async () => show(await ask({}));
  function show(answer) {
    ({ maps, view } = answer);
    maps.strength.lut = LUT;
    maps.phase.lut = BOTH;
    if (maps.movement) maps.movement.lut = LUT;
    part("movement").closest("figure").hidden = !maps.movement;
    out("packets").textContent = view.count.toLocaleString("en");
    out("seconds").textContent = view.seconds ? `${view.seconds.toFixed(1)} s` : "no timestamps";
    out("rate").textContent = view.rate ? `${round(view.rate)} per second` : "unknown";
    out("gap").textContent = view.gap ? `${round(view.gap * 1000)} ms` : "unknown";
    out("subcarriers").textContent = `${view.subcarriers} of ${view.size}`;
    out("channel").textContent = Number.isFinite(view.channel) ? `${view.channel}${view.wide ? ", 40 MHz" : ""}` : "unknown";
    out("rssi").textContent = Number.isFinite(view.rssi) ? `${view.rssi} dBm`.replace("-", "−") : "unknown";
    out("note").textContent = view.lost ? `${view.lost.toLocaleString("en")} lines were cut off or had another length, and are left out.` : "";
    draw();
  }

  /* One heat map with its axes. ink and soft are colors for the text. */
  function paint(c, map, x0, y0, w, h, kind, colors) {
    const picture = document.createElement("canvas");
    picture.width = map.wide;
    picture.height = map.tall;
    const p = picture.getContext("2d");
    const image = p.createImageData(map.wide, map.tall);
    const [low, high] = map.limits;
    for (let x = 0; x < map.wide; x++)
      for (let k = 0; k < map.tall; k++) {
        const v = map.data[x * map.tall + k];
        const o = ((map.tall - 1 - k) * map.wide + x) * 4;
        const i = Number.isNaN(v) ? -1 : max(0, min(255, round((255 * (v - low)) / (high - low || 1)))) * 3;
        for (let n = 0; n < 3; n++) image.data[o + n] = i < 0 ? [22, 20, 66][n] : map.lut[i + n];
        image.data[o + 3] = i < 0 ? 40 : 255;
      }
    p.putImageData(image, 0, 0);
    c.imageSmoothingEnabled = kind === "movement";
    const span = view.seconds || view.count;
    const from = kind === "movement" ? (map.from / span) * w : 0;
    const to = kind === "movement" ? (map.to / span) * w : w;
    c.fillStyle = "#161442";
    c.fillRect(x0, y0, w, h);
    c.drawImage(picture, x0 + from, y0, to - from, h);
    c.fillStyle = colors.soft;
    c.font = `12px ${css("--mono")}`;
    c.textAlign = "right";
    c.textBaseline = "middle";
    /* The first and the last label stay inside the picture. */
    const beside = (text, y) => c.fillText(text, x0 - 8, max(y0 + 7, min(y0 + h - 6, y)));
    if (kind === "movement") {
      const step = nice(map.top, 4);
      for (let f = 0; f <= map.top; f += step) beside(`${f} Hz`, y0 + h - (f / map.top) * h);
    } else {
      const { names } = view;
      const every = max(1, round(names.length / 4));
      names.forEach((n, i) => {
        if (n % 14 === 0 || (names.length < 30 && i % every === 0)) beside(String(n).replace("-", "−"), y0 + h - ((i + 0.5) / names.length) * h);
      });
    }
    c.textBaseline = "top";
    c.textAlign = "center";
    const step = nice(span, w / 110);
    for (let t = 0; t <= span; t += step) {
      const x = x0 + (t / span) * w;
      c.textAlign = t === 0 ? "left" : x > x0 + w - 30 ? "right" : "center";
      c.fillText(view.seconds ? `${+t.toFixed(2)} s` : `${t}`, x, y0 + h + 8);
    }
  }
  function draw() {
    if (!view) return;
    const colors = { soft: css("--soft") };
    for (const kind of ["strength", "phase", "movement"]) {
      if (!maps[kind]) continue;
      const [c, w, h] = fit(part(kind));
      paint(c, maps[kind], LEFT, 0, w - LEFT, h - FOOT, kind, colors);
      if (at === null) continue;
      c.fillStyle = "#fff";
      c.fillRect(LEFT + at.x * (w - LEFT) - 0.75, 0, 1.5, h - FOOT);
    }
    out("value").textContent = at ? describe() : "";
  }
  function describe() {
    const span = view.seconds || view.count;
    const t = at.x * span;
    const when = view.seconds ? `${t.toFixed(2)} s` : `packet ${round(t)}`;
    const map = maps[at.kind];
    if (at.kind === "movement") {
      const x = round(((t - map.from) / (map.to - map.from)) * (map.wide - 1));
      if (x < 0 || x >= map.wide) return when;
      const k = min(map.tall - 1, floor(at.y * map.tall));
      return `${when}, ${((k / map.tall) * map.top).toFixed(1)} Hz: ${map.data[x * map.tall + k].toFixed(0)} dB`.replace(/-(?=\d)/g, "−");
    }
    const x = min(map.wide - 1, floor(at.x * map.wide));
    const s = min(map.tall - 1, floor(at.y * map.tall));
    const v = map.data[x * map.tall + s];
    const value = Number.isNaN(v) ? "no packet" : at.kind === "phase" ? `${round((v * 180) / PI) || 0}°` : v.toFixed(1);
    return `${when}, subcarrier ${view.names[s]}: ${value}`.replace(/-(?=\d)/g, "−");
  }
  for (const kind of ["strength", "phase", "movement"]) {
    const canvas = part(kind);
    canvas.addEventListener("pointermove", (e) => {
      const box = canvas.getBoundingClientRect();
      const x = (e.clientX - box.left - LEFT) / (box.width - LEFT);
      const y = 1 - (e.clientY - box.top) / (box.height - FOOT);
      at = x >= 0 && x <= 1 && y >= 0 && y <= 1 ? { x, y: min(0.9999, y), kind } : null;
      draw();
    });
    canvas.addEventListener("pointerleave", () => {
      at = null;
      draw();
    });
  }

  async function load(file) {
    if (!file) return;
    if (file.size > 4e8) {
      say.textContent = "That file is over 400 MB, which is more than a browser tab can hold. Cut it into parts first.";
      return;
    }
    say.textContent = `Reading ${file.name}.`;
    say.textContent = (await open({ file }, file.name))
      ? `This is ${file.name}. Move over the pictures to read a value.`
      : `I found no CSI in ${file.name}. I look for lines with a list of numbers in square brackets, the way esp-csi and ESP32-CSI-Tool write them.`;
  }
  picker.addEventListener("change", () => load(picker.files[0]).finally(() => (picker.value = "")));
  $("#viewer-open").addEventListener("click", () => picker.click());
  $("#viewer-example").addEventListener("click", async () => {
    await open({ example: true }, "example");
    say.textContent = `${EXAMPLE}. Move over the pictures to read a value.`;
  });
  addEventListener("dragover", (e) => {
    e.preventDefault();
    document.documentElement.classList.add("dropping");
  });
  addEventListener("dragleave", (e) => e.relatedTarget || document.documentElement.classList.remove("dropping"));
  addEventListener("drop", (e) => {
    e.preventDefault();
    document.documentElement.classList.remove("dropping");
    load(e.dataTransfer.files[0]);
  });
  part("mac").addEventListener("change", (e) => {
    pick.mac = e.target.value;
    again();
  });
  part("field").addEventListener("change", (e) => {
    pick.field = +e.target.value;
    again();
  });
  part("level").addEventListener("change", again);
  part("save").addEventListener("click", () => {
    const kinds = ["strength", "phase", "movement"].filter((k) => maps[k]);
    const canvas = document.createElement("canvas");
    const [w, h, k] = [1400, 230, 2];
    canvas.width = w * k;
    canvas.height = (kinds.length * (h + FOOT + 46) + 40) * k;
    const c = canvas.getContext("2d");
    c.scale(k, k);
    c.fillStyle = "#fff";
    c.fillRect(0, 0, w, canvas.height / k);
    kinds.forEach((kind, i) => {
      const y = 20 + i * (h + FOOT + 46);
      c.fillStyle = "#231d20";
      c.font = `600 17px ${css("--sans")}`;
      c.textAlign = "left";
      c.textBaseline = "top";
      c.fillText(part(kind).closest("figure").querySelector("h2").textContent, LEFT + 12, y);
      paint(c, maps[kind], LEFT + 12, y + 30, w - LEFT - 40, h, kind, { soft: "#4d4443" });
    });
    canvas.toBlob((blob) => {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${name.replace(/\.[^.]*$/, "").replace(/[^\p{L}\d._-]+/gu, "-")}.png`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 4000);
    });
  });
  /* Something to look at from the start. */
  open({ example: true }, "example");
  new ResizeObserver(draw).observe(root);
  new MutationObserver(draw).observe(document.documentElement, { attributes: true, attributeFilter: ["data-view"] });
}
start();
