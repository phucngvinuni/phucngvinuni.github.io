/* The heavy part of the CSI viewer. It runs beside the page, so that a long recording does not freeze it.
   In: a file, text or a request for the example, and what to show of it. Out: facts and three maps, ready to draw. */
import { columns, level, movement, parseLog, range, select } from "./csi-log.js";
import { exampleLog } from "./csi-example.js";

const { abs, max } = Math;
let log = null;

function read(pick, flat) {
  const senders = new Map();
  for (const p of log.packets) senders.set(p.mac, (senders.get(p.mac) || 0) + 1);
  const list = [...senders].sort((a, b) => b[1] - a[1]).slice(0, 40);
  const mac = pick.mac ?? list[0][0];
  const view = select(log, { ...pick, mac });
  const strength = flat ? level(view) : view.strength;
  const maps = { strength: columns(strength, view, 1100), phase: columns(view.phase, view, 1100), movement: movement(strength, view) };
  maps.strength.limits = range(maps.strength.data);
  const edge = max(...range(maps.phase.data, 0.02, 0.98).map(abs));
  maps.phase.limits = [-edge, edge];
  if (maps.movement) {
    const [quiet, loud] = range(maps.movement.data, 0.25, 0.995);
    maps.movement.limits = [quiet, max(loud, quiet + 12)];
  }
  const { count, seconds, rate, gap, subcarriers, names, channel, wide, rssi } = view;
  return {
    senders: list,
    fields: view.parts.map(({ name, size }) => `${name}, ${size}`),
    field: view.parts.indexOf(view.part),
    view: { count, seconds, rate, gap, subcarriers, names, channel, wide, rssi, size: view.part.size, lost: log.skipped + view.left },
    maps,
  };
}

onmessage = async ({ data }) => {
  const { id, file, example, pick = {}, flat } = data;
  if (file || example) {
    let next = null;
    try {
      next = parseLog(example ? exampleLog() : await file.text());
    } catch (err) {
      /* Shown below as a log without CSI. */
    }
    if (!next?.packets.length) return postMessage({ id, empty: true });
    log = next;
  }
  const answer = read(pick, flat);
  postMessage(
    { id, ...answer },
    Object.values(answer.maps)
      .filter(Boolean)
      .map((m) => m.data.buffer)
  );
};
