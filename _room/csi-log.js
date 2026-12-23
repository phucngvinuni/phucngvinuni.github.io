/* Reads logs of Wi-Fi channel state information from an ESP32 and prepares them for drawing.
   Understands the output of Espressif's esp-csi examples and of ESP32-CSI-Tool, with or without a header line.
   No DOM in here, so it can be tested in Node. */
const { abs, atan2, cos, floor, hypot, max, min, round, sin, log10, log2, PI } = Math;
const TAU = PI * 2;

const CLASSIC = { mac: 2, rssi: 3, bandwidth: 7, channel: 16, secondary_channel: 17, local_timestamp: 18 };
const NEWER = { mac: 2, rssi: 3, channel: 8, local_timestamp: 9 };

/* Text to packets. Every packet is { time, mac, rssi, channel, wide, beside, values } with imaginary and real parts in turn. */
export function parseLog(text) {
  const packets = [];
  let columns = null;
  let skipped = 0;
  let clock = 0;
  let last = null;
  for (let start = 0; start < text.length; ) {
    let end = text.indexOf("\n", start);
    if (end < 0) end = text.length;
    const open = text.indexOf("[", start);
    const line = start;
    start = end + 1;
    if (open < 0 || open >= end) {
      const head = text.slice(line, end).trim();
      if (/^"?type"?\s*,/i.test(head))
        columns = Object.fromEntries(head.split(",").map((name, i) => [name.trim().replace(/"/g, "").toLowerCase(), i]));
      continue;
    }
    const close = text.indexOf("]", open);
    if (close < 0 || close > end) {
      skipped++;
      continue;
    }
    let prefix = text.slice(line, open);
    const tag = prefix.indexOf("CSI_DATA");
    if (tag > 0) prefix = prefix.slice(tag);
    const cells = prefix.split(",");
    const at = columns?.local_timestamp !== undefined ? columns : cells.length < 19 ? NEWER : CLASSIC;
    const values = numbers(text, open + 1, close);
    if (values.length < 32 || values.length % 2) {
      skipped++;
      continue;
    }
    /* The timestamp counts microseconds in 32 bits, so it starts again after 71 minutes. */
    const stamp = Number(cells[at.local_timestamp]);
    if (Number.isFinite(stamp) && last !== null) {
      let step = stamp - last;
      if (step < -(2 ** 31)) step += 2 ** 32;
      clock += max(0, step) / 1e6;
    }
    if (Number.isFinite(stamp)) last = stamp;
    packets.push({
      time: clock,
      mac: (cells[at.mac] || "").trim(),
      rssi: Number(cells[at.rssi]),
      channel: Number(cells[at.channel]),
      wide: Number(cells[at.bandwidth]) === 1,
      beside: Number(cells[at.secondary_channel]) || 0,
      values,
    });
  }
  return { packets, skipped, timed: clock > 0 };
}
/* Whole numbers with commas or spaces between them. */
function numbers(text, from, to) {
  const out = [];
  let value = 0;
  let minus = false;
  let inside = false;
  for (let i = from; i <= to; i++) {
    const c = i < to ? text.charCodeAt(i) : 32;
    if (c > 47 && c < 58) {
      value = value * 10 + c - 48;
      inside = true;
    } else if (c === 45) minus = true;
    else if (inside) {
      out.push(minus ? -value : value);
      value = 0;
      minus = inside = false;
    }
  }
  return out;
}

const common = (list) => {
  const count = new Map();
  for (const v of list) count.set(v, (count.get(v) || 0) + 1);
  return [...count].sort((a, b) => b[1] - a[1]);
};
const median = (list) => {
  const s = Float64Array.from(list).sort();
  return s.length ? s[s.length >> 1] : NaN;
};

/* The training fields inside one packet. A packet of 192 subcarriers has 64 from the old field and 128 from the new one. */
export function fields(size, wide) {
  const cut = { 64: [64], 128: wide ? [128] : [64, 64], 192: wide ? [64, 128] : [64, 64, 64], 256: [128, 128], 306: [64, 121, 121] }[size] || [size];
  let from = 0;
  return cut.map((n, i) => {
    const f = { from, size: n, name: cut.length === 1 ? "All" : ["Legacy field", "HT field", "Second HT field"][i] };
    from += n;
    return f;
  });
}

/* One sender and one training field, in order of frequency, without the subcarriers that carry nothing. */
export function select({ packets }, { mac, field }) {
  const mine = packets.filter((p) => !mac || p.mac === mac);
  const length = common(mine.map((p) => p.values.length))[0][0];
  const kept = mine.filter((p) => p.values.length === length);
  const wide = kept.filter((p) => p.wide).length > kept.length / 2;
  const parts = fields(length / 2, wide);
  const part = parts[min(field ?? parts.length - 1, parts.length - 1)];
  /* The list usually starts at the centre frequency, runs to the top, and goes on from the bottom.
     A 20 MHz field inside a 40 MHz channel is the exception: it runs straight through its half of the band. */
  const straight = kept[0].beside > 0 && part.size < 114;
  const below = part.size >> 1;
  const order = Array.from({ length: part.size }, (_, i) => {
    if (straight) return [i, kept[0].beside === 1 ? i - part.size : i];
    return [i < below ? i + part.size - below : i - below, i - below];
  });
  const used = [];
  for (const [index, name] of order) {
    const k = (part.from + index) * 2;
    let sum = 0;
    let changes = 0;
    for (let n = 0; n < kept.length; n++) {
      const v = kept[n].values;
      sum += abs(v[k]) + abs(v[k + 1]);
      if (n && (v[k] !== kept[n - 1].values[k] || v[k + 1] !== kept[n - 1].values[k + 1])) changes++;
    }
    if (sum / kept.length > 0.5 && (changes || kept.length === 1)) used.push({ k, name });
  }
  const S = used.length;
  const strength = new Float32Array(kept.length * S);
  const phase = new Float32Array(kept.length * S);
  const names = used.map((u) => u.name);
  const mean = names.reduce((a, b) => a + b, 0) / S;
  const spread = names.reduce((a, b) => a + (b - mean) ** 2, 0);
  kept.forEach(({ values }, n) => {
    const row = n * S;
    let turns = 0;
    let before = 0;
    let level = 0;
    let slope = 0;
    for (let s = 0; s < S; s++) {
      const im = values[used[s].k];
      const re = values[used[s].k + 1];
      strength[row + s] = hypot(re, im);
      const raw = atan2(im, re);
      if (s) turns -= TAU * round((raw - before) / TAU);
      before = raw;
      const p = raw + turns;
      phase[row + s] = p;
      level += p;
      slope += p * (names[s] - mean);
    }
    level /= S;
    slope /= spread || 1;
    for (let s = 0; s < S; s++) phase[row + s] -= level + slope * (names[s] - mean);
  });
  const time = Float64Array.from(kept, (p) => p.time - kept[0].time);
  const gaps = Array.from(time.subarray(1), (t, i) => t - time[i]);
  return {
    count: kept.length,
    left: mine.length - kept.length,
    subcarriers: S,
    names,
    parts,
    part,
    wide,
    strength,
    phase,
    time,
    seconds: time[time.length - 1],
    rate: time[time.length - 1] ? 1 / median(gaps) : 0,
    gap: gaps.length ? max(...sample(gaps)) : 0,
    rssi: median(kept.map((p) => p.rssi)),
    channel: common(kept.map((p) => p.channel))[0][0],
  };
}
/* Math.max takes a limited number of arguments, so long lists are cut into blocks first. */
function sample(list) {
  const out = [];
  for (let i = 0; i < list.length; i += 5000) out.push(max(...list.slice(i, i + 5000)));
  return out;
}

/* Divides every packet by its own average, which removes the jumps of the receiver's automatic gain. */
export function level({ strength, subcarriers: S, count }) {
  const out = new Float32Array(strength.length);
  let all = 0;
  for (const v of strength) all += v;
  all /= strength.length;
  for (let n = 0; n < count; n++) {
    let sum = 0;
    for (let s = 0; s < S; s++) sum += strength[n * S + s];
    const k = (all * S) / (sum || 1);
    for (let s = 0; s < S; s++) out[n * S + s] = strength[n * S + s] * k;
  }
  return out;
}

/* Packets to evenly spaced columns. Columns without a packet stay empty (NaN). */
export function columns(values, { time, subcarriers: S, count, seconds, rate }, width) {
  const wide = max(1, min(width, count, seconds ? max(2, round(seconds * rate)) : count));
  const sum = new Float32Array(wide * S);
  const hits = new Uint16Array(wide);
  for (let n = 0; n < count; n++) {
    const x = min(wide - 1, floor((seconds ? time[n] / seconds : n / count) * wide));
    hits[x]++;
    for (let s = 0; s < S; s++) sum[x * S + s] += values[n * S + s];
  }
  for (let x = 0; x < wide; x++) for (let s = 0; s < S; s++) sum[x * S + s] = hits[x] ? sum[x * S + s] / hits[x] : NaN;
  return { data: sum, wide, tall: S };
}

/* How fast the strength changes: a spectrum for every moment, averaged over the subcarriers. */
export function movement(values, { time, subcarriers: S, count, seconds, rate }) {
  if (!seconds) return null;
  const hertz = min(200, rate);
  const total = floor(seconds * hertz);
  const size = 2 ** round(log2(hertz * 0.8));
  if (total < size * 2 || size < 8) return null;
  /* Evenly spaced samples by straight lines between packets. */
  const even = new Float32Array(total * S);
  for (let i = 0, n = 0; i < total; i++) {
    const t = i / hertz;
    while (n < count - 2 && time[n + 1] < t) n++;
    const u = min(1, max(0, (t - time[n]) / (time[n + 1] - time[n] || 1)));
    for (let s = 0; s < S; s++) even[i * S + s] = values[n * S + s] + (values[(n + 1) * S + s] - values[n * S + s]) * u;
  }
  let typical = 0;
  for (const v of even) typical += v / even.length;
  const hop = max(1, floor((total - size) / 700), size >> 3);
  const wide = floor((total - size) / hop) + 1;
  const tall = size / 2;
  const window = Float32Array.from({ length: size }, (_, i) => 0.5 - 0.5 * cos((TAU * i) / size));
  const data = new Float32Array(wide * tall);
  const re = new Float32Array(size);
  const im = new Float32Array(size);
  for (let x = 0; x < wide; x++) {
    for (let s = 0; s < S; s += 2) {
      let a = 0;
      let b = 0;
      for (let i = 0; i < size; i++) {
        a += even[(x * hop + i) * S + s];
        b += even[(x * hop + i) * S + min(S - 1, s + 1)];
      }
      a /= size;
      b /= size;
      /* Two subcarriers fit into one transform, as its real and its imaginary part. */
      for (let i = 0; i < size; i++) {
        re[i] = ((even[(x * hop + i) * S + s] - a) / typical) * window[i];
        im[i] = ((even[(x * hop + i) * S + min(S - 1, s + 1)] - b) / typical) * window[i];
      }
      fft(re, im);
      for (let k = 1; k < tall; k++) data[x * tall + k] += re[k] ** 2 + im[k] ** 2 + re[size - k] ** 2 + im[size - k] ** 2;
    }
    for (let k = 0; k < tall; k++) data[x * tall + k] = 10 * log10(data[x * tall + max(1, k)] / S / size + 1e-9);
  }
  return { data, wide, tall, top: hertz / 2, from: size / 2 / hertz, to: seconds - size / 2 / hertz };
}
function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let size = 2; size <= n; size *= 2) {
    const turn = -TAU / size;
    for (let k = 0; k < size / 2; k++) {
      const c = cos(turn * k);
      const s = sin(turn * k);
      for (let a = k; a < n; a += size) {
        const b = a + size / 2;
        const x = re[b] * c - im[b] * s;
        const y = re[b] * s + im[b] * c;
        re[b] = re[a] - x;
        im[b] = im[a] - y;
        re[a] += x;
        im[a] += y;
      }
    }
  }
}

/* Limits that leave out the most extreme values. */
export function range(data, low = 0.01, high = 0.99) {
  const step = max(1, floor(data.length / 40000));
  const s = [];
  for (let i = 0; i < data.length; i += step) if (Number.isFinite(data[i])) s.push(data[i]);
  s.sort((a, b) => a - b);
  return [s[floor(s.length * low)], s[min(s.length - 1, floor(s.length * high))]];
}
