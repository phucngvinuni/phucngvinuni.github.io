/* A walking stick figure, for figures that only need its joints. */
const { sin, cos, max, hypot } = Math;

/* 17 joints of a person of about 1.4 m, walking along z = facing direction, at x, z */
export function walker(x, z, turn, t) {
  const s = sin(t);
  const local = [
    [0, 0.55, 0],
    [-0.07, 0.53, 0],
    [-0.07, 0.3, 0.12 * s],
    [-0.07, 0.06 + 0.05 * max(0, -cos(t)), 0.24 * s],
    [0.07, 0.53, 0],
    [0.07, 0.3, -0.12 * s],
    [0.07, 0.06 + 0.05 * max(0, cos(t)), -0.24 * s],
    [0, 0.73, 0],
    [0, 0.92, 0],
    [0, 1.05, 0.03],
    [0, 1.3, 0.02],
    [-0.14, 0.84, 0],
    [-0.17, 0.68, -0.1 * s],
    [-0.17, 0.55, -0.17 * s + 0.06],
    [0.14, 0.84, 0],
    [0.17, 0.68, 0.1 * s],
    [0.17, 0.55, 0.17 * s + 0.06],
  ];
  const c = cos(turn);
  const q = sin(turn);
  return local.map(([a, y, b]) => [x + a * c + b * q, y + 0.012 * cos(2 * t), z - a * q + b * c]);
}

/* The pose at one point of the path through a room. s = { phase, along } */
export function stroll(room, s) {
  const [a, b] = room.path;
  const x = room.centre[0] + a * cos(s.along);
  const z = room.centre[1] + b * sin(s.along);
  return walker(x, z, Math.atan2(-a * sin(s.along), b * cos(s.along)), s.phase);
}
/* Walks on for dt seconds. */
export function step(room, s, dt) {
  const [a, b] = room.path;
  s.phase += dt * 4.3;
  s.along += (dt * 0.6) / hypot(a * sin(s.along), b * cos(s.along));
}
