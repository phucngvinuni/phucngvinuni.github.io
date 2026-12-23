/* A simulated recording in the format of Espressif's csi_recv example: somebody walks, stands still, and waves.
   It has the usual flaws: random clock error in every packet, jumps of the receiver's gain, late packets and two gaps. */
import { rooms } from "./places.js";
import { distance } from "./channel.js";
import { stroll, step } from "./walker.js";

const { PI, sin, cos, random, round, floor } = Math;
const C = 2.998e8;

export const EXAMPLE = "Simulated recording: 6 s of walking, 4 s of standing still, 6 s of waving";
export function exampleLog() {
  const room = rooms.lab;
  const { tx, rx, w, d, h } = room;
  const still = [
    [distance(tx, rx), 0.8 / distance(tx, rx)],
    ...[
      [-w - tx[0], tx[1], tx[2]],
      [w - tx[0], tx[1], tx[2]],
      [tx[0], tx[1], -d - tx[2]],
      [tx[0], tx[1], d - tx[2]],
      [tx[0], -tx[1], tx[2]],
      [tx[0], 2 * h - tx[1], tx[2]],
    ].map((m) => [distance(m, rx), 0.45 / distance(m, rx)]),
    ...room.reflectors.map(([x, y, z, size]) => {
      const [a, b] = [distance(tx, [x, y, z]), distance(rx, [x, y, z])];
      return [a + b, (0.4 * size) / (a * b)];
    }),
  ];
  const s = { phase: 0, along: 4.4 };
  const lines = [
    "type,id,mac,rssi,rate,sig_mode,mcs,bandwidth,smoothing,not_sounding,aggregation,stbc,fec_coding,sgi,noise_floor,ampdu_cnt,channel,secondary_channel,local_timestamp,ant,sig_len,rx_format,len,first_word,data",
  ];
  let gain = 46;
  let stamp = 512000;
  for (let t = 0, n = 0; t < 16; n++) {
    const wait = (n === 380 || n === 1100 ? 0.31 : 0.01) + (random() - 0.5) * 0.0024;
    t += wait;
    stamp += round(wait * 1e6);
    if (t < 6) step(room, s, wait);
    const pose = stroll(room, s);
    if (t > 10) {
      const swing = sin((t - 10) * 8);
      pose[12] = [pose[11][0] + 0.14, pose[11][1] + 0.05, pose[11][2]];
      pose[13] = [pose[12][0] + 0.12 * swing, pose[12][1] + 0.13, pose[12][2] + 0.05 * swing];
    }
    if (random() < 0.012) gain = 38 + random() * 20;
    const paths = [
      ...still,
      ...pose.map((p, i) => [distance(tx, p) + distance(rx, p), (i > 10 && i < 14 ? 0.9 : 0.15) / (distance(tx, p) * distance(rx, p))]),
    ];
    const turn = random() * 2 * PI;
    const tilt = (random() - 0.5) * 0.24;
    const values = [];
    for (let i = 0; i < 64; i++) {
      const k = i < 32 ? i : i - 64;
      let re = 0;
      let im = 0;
      if (k && Math.abs(k) < 29) {
        const f = 2.437e9 + k * 312500;
        for (const [length, strength] of paths) {
          const a = (-2 * PI * f * length) / C + turn + k * tilt;
          re += cos(a) * strength;
          im += sin(a) * strength;
        }
        re = re * gain + (random() - 0.5) * 1.4;
        im = im * gain + (random() - 0.5) * 1.4;
      }
      values.push(round(im), round(re));
    }
    lines.push(
      `CSI_DATA,${n},1a:00:00:00:00:00,${-48 - floor(random() * 3)},11,1,0,0,1,1,0,0,0,0,-95,0,6,0,${stamp},0,47,1,128,0,"[${values.join(",")}]"`
    );
  }
  return lines.join("\n");
}
