/* A small 3D engine for cel-shaded drawings, written for this site.
   It knows just enough: shapes made of points, a tree of nodes, and a painter with one shader.
   Whatever stands still is packed into one buffer, so a whole room takes a handful of draw calls. */

const { sin, cos, PI, min, max, abs, hypot, sqrt, tan } = Math;

export class Vec {
  constructor(x = 0, y = 0, z = 0) {
    this.set(x, y, z);
  }
  set(x, y, z) {
    this.x = x;
    this.y = y;
    this.z = z;
    return this;
  }
  copy(v) {
    return this.set(v.x, v.y, v.z);
  }
  clone() {
    return new Vec(this.x, this.y, this.z);
  }
  add(v, times = 1) {
    return this.set(this.x + v.x * times, this.y + v.y * times, this.z + v.z * times);
  }
  sub(v) {
    return this.add(v, -1);
  }
  times(k) {
    return this.set(this.x * k, this.y * k, this.z * k);
  }
  dot(v) {
    return this.x * v.x + this.y * v.y + this.z * v.z;
  }
  cross(a, b) {
    return this.set(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
  }
  length() {
    return hypot(this.x, this.y, this.z);
  }
  unit() {
    return this.times(1 / (this.length() || 1));
  }
}

/* Matrices are 16 numbers, column by column. */
const STILL = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
function multiply(a, b) {
  const out = new Array(16);
  for (let c = 0; c < 16; c += 4)
    for (let r = 0; r < 4; r++) out[c + r] = a[r] * b[c] + a[r + 4] * b[c + 1] + a[r + 8] * b[c + 2] + a[r + 12] * b[c + 3];
  return out;
}
const apply = (m, x, y, z, w = 1) => [
  m[0] * x + m[4] * y + m[8] * z + m[12] * w,
  m[1] * x + m[5] * y + m[9] * z + m[13] * w,
  m[2] * x + m[6] * y + m[10] * z + m[14] * w,
];
/* The matrix that lays the unit cylinder from a to b. */
export function along(a, b, thickness = 1) {
  const y = b.map((v, i) => v - a[i]);
  const side = new Vec().cross(new Vec(...y), abs(y[1]) > 0.9 * hypot(...y) ? new Vec(1, 0, 0) : new Vec(0, 1, 0)).unit();
  const z = new Vec()
    .cross(side, new Vec(...y))
    .unit()
    .times(thickness);
  side.times(thickness);
  return [side.x, side.y, side.z, 0, ...y, 0, z.x, z.y, z.z, 0, ...a.map((v, i) => (v + b[i]) / 2), 1];
}
export const at = ([x, y, z], size = 1) => [size, 0, 0, 0, 0, size, 0, 0, 0, 0, size, 0, x, y, z, 1];

/* Points, normals, picture coordinates and triangles. */
export class Shape {
  constructor(points = [], uv = [], index = []) {
    this.points = points;
    this.normals = [];
    this.uv = uv;
    this.index = index;
    if (points.length) this.smooth();
  }
  scale(x, y, z) {
    const { points: p, normals: n } = this;
    for (let i = 0; i < p.length; i += 3) {
      p[i] *= x;
      p[i + 1] *= y;
      p[i + 2] *= z;
      const [a, b, c] = [n[i] / x, n[i + 1] / y, n[i + 2] / z];
      const l = hypot(a, b, c) || 1;
      n[i] = a / l;
      n[i + 1] = b / l;
      n[i + 2] = c / l;
    }
    return this;
  }
  move(x, y, z) {
    for (let i = 0; i < this.points.length; i += 3) {
      this.points[i] += x;
      this.points[i + 1] += y;
      this.points[i + 2] += z;
    }
    return this;
  }
  turnX(angle) {
    const s = sin(angle);
    const c = cos(angle);
    for (const list of [this.points, this.normals])
      for (let i = 0; i < list.length; i += 3) {
        const [y, z] = [list[i + 1], list[i + 2]];
        list[i + 1] = y * c - z * s;
        list[i + 2] = y * s + z * c;
      }
    return this;
  }
  /* Move every point with a function, then work out the normals again. */
  bend(f) {
    const p = this.points;
    for (let i = 0; i < p.length; i += 3) [p[i], p[i + 1], p[i + 2]] = f(p[i], p[i + 1], p[i + 2]);
    return this.smooth();
  }
  smooth() {
    const { points: p, index } = this;
    const n = new Array(p.length).fill(0);
    for (let t = 0; t < index.length; t += 3) {
      const [a, b, c] = [index[t] * 3, index[t + 1] * 3, index[t + 2] * 3];
      const [ux, uy, uz] = [p[c] - p[b], p[c + 1] - p[b + 1], p[c + 2] - p[b + 2]];
      const [vx, vy, vz] = [p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]];
      const [x, y, z] = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
      for (const k of [a, b, c]) {
        n[k] += x;
        n[k + 1] += y;
        n[k + 2] += z;
      }
    }
    for (let i = 0; i < n.length; i += 3) {
      const l = hypot(n[i], n[i + 1], n[i + 2]) || 1;
      n[i] /= l;
      n[i + 1] /= l;
      n[i + 2] /= l;
    }
    this.normals = n;
    return this;
  }
  join(other) {
    const first = this.points.length / 3;
    for (const key of ["points", "normals", "uv"]) for (const v of other[key]) this[key].push(v);
    for (const v of other.index) this.index.push(v + first);
    return this;
  }
}

/* Every shape is a sheet of points, bent. point(u, v) gives a position, then its normal. */
export function sheet(columns, rows, point) {
  const s = new Shape();
  for (let j = 0; j <= rows; j++)
    for (let i = 0; i <= columns; i++) {
      const [x, y, z, a, b, c] = point(i / columns, j / rows, i, j);
      s.points.push(x, y, z);
      s.normals.push(a, b, c);
      s.uv.push(i / columns, 1 - j / rows);
      if (i < columns && j < rows) {
        const k = j * (columns + 1) + i;
        const q = k + columns + 1;
        s.index.push(k, q, q + 1, k, q + 1, k + 1);
      }
    }
  return s;
}
export const sphere = (r, columns, rows, phi = 0, phiSpan = PI * 2, theta = 0, thetaSpan = PI) =>
  sheet(columns, rows, (u, v) => {
    const a = phi + u * phiSpan;
    const b = theta + v * thetaSpan;
    const n = [-cos(a) * sin(b), cos(b), sin(a) * sin(b)];
    return [...n.map((k) => k * r), ...n];
  });
export function cylinder(top, bottom, height, columns, { open = false, theta = 0, span = PI * 2 } = {}) {
  const tilt = hypot(1, (bottom - top) / height);
  const side = sheet(columns, 1, (u, v) => {
    const [s, c] = [sin(theta + u * span), cos(theta + u * span)];
    const r = top + (bottom - top) * v;
    return [r * s, height / 2 - v * height, r * c, s / tilt, (bottom - top) / height / tilt, c / tilt];
  });
  if (open) return side;
  for (const [r, end] of [
    [top, 1],
    [bottom, -1],
  ])
    side.join(
      sheet(columns, 1, (u, v) => {
        const a = u * PI * 2 * end;
        return [r * v * sin(a), (end * height) / 2, r * v * cos(a), 0, end, 0];
      })
    );
  return side;
}
export const torus = (r, tube, rows, columns) =>
  sheet(columns, rows, (u, v) => {
    const [a, b] = [u * PI * 2, -v * PI * 2];
    const n = [cos(b) * cos(a), cos(b) * sin(a), sin(b)];
    return [r * cos(a) + tube * n[0], r * sin(a) + tube * n[1], tube * n[2], ...n];
  });
/* Turns a list of [radius, height] around the vertical axis. */
export const lathe = (profile, rows) =>
  sheet(profile.length - 1, rows, (u, v, i) => {
    const [r, y] = profile[i];
    return [r * sin(v * PI * 2), y, r * cos(v * PI * 2), 0, 0, 0];
  }).smooth();
export const plane = (w, h) => sheet(1, 1, (u, v) => [(u - 0.5) * w, (0.5 - v) * h, 0, 0, 0, 1]);
export const disc = (r, columns) => sheet(columns, 1, (u, v) => [r * v * cos(u * PI * 2), r * v * sin(u * PI * 2), 0, 0, 0, 1]);
/* A tube along a curve, where curve(t) returns a Vec. */
export function tube(curve, rows, r, columns) {
  const points = Array.from({ length: rows + 1 }, (_, i) => curve(i / rows));
  const normal = new Vec(0, 1, 0);
  const frames = points.map((p, i) => {
    const forward = points[min(rows, i + 1)]
      .clone()
      .sub(points[max(0, i - 1)])
      .unit();
    if (!i && abs(forward.y) > 0.9) normal.set(1, 0, 0);
    normal.add(forward, -normal.dot(forward)).unit();
    return [normal.clone(), new Vec().cross(forward, normal)];
  });
  return sheet(columns, rows, (u, v, i, j) => {
    const a = u * PI * 2;
    const n = frames[j][0].clone().times(-cos(a)).add(frames[j][1], sin(a));
    const p = points[j];
    return [p.x + n.x * r, p.y + n.y * r, p.z + n.z * r, n.x, n.y, n.z];
  });
}
/* A box with round edges. n is the number of steps around each edge. */
export function box(w, h, d, radius, n = 2) {
  const inner = [w / 2 - radius, h / 2 - radius, d / 2 - radius];
  const faces = [
    (x, y, z) => [x, y, z],
    (x, y, z) => [-x, y, -z],
    (x, y, z) => [z, y, -x],
    (x, y, z) => [-z, y, x],
    (x, y, z) => [x, z, -y],
    (x, y, z) => [x, -z, y],
  ];
  const whole = new Shape();
  const step = (i) => (i <= n ? i / n - 1 : (i - n - 1) / n);
  for (const face of faces)
    whole.join(
      sheet(2 * n + 1, 2 * n + 1, (u, v, i, j) => {
        const normal = new Vec(...face(step(i), -step(j), 1)).unit();
        const corner = face(i <= n ? -1 : 1, j <= n ? 1 : -1, 1);
        return [
          corner[0] * inner[0] + normal.x * radius,
          corner[1] * inner[1] + normal.y * radius,
          corner[2] * inner[2] + normal.z * radius,
          normal.x,
          normal.y,
          normal.z,
        ];
      })
    );
  return whole;
}

/* A smooth curve through a list of points. */
export function through(points, closed = false) {
  const n = points.length;
  const pick = (i) => {
    if (closed) return points[((i % n) + n) % n];
    if (i < 0) return points[0].clone().times(2).sub(points[1]);
    if (i >= n)
      return points[n - 1]
        .clone()
        .times(2)
        .sub(points[n - 2]);
    return points[i];
  };
  return (t) => {
    const s = t * (closed ? n : n - 1);
    const i = closed ? Math.floor(s) : min(n - 2, Math.floor(s));
    const u = s - i;
    const p = [pick(i - 1), pick(i), pick(i + 1), pick(i + 2)];
    const gap = [0, 1, 2].map(
      (k) =>
        sqrt(
          p[k]
            .clone()
            .sub(p[k + 1])
            .length()
        ) || 1
    );
    const one = (axis) => {
      const [a, b, c, d] = p.map((v) => v[axis]);
      const m1 = ((b - a) / gap[0] - (c - a) / (gap[0] + gap[1]) + (c - b) / gap[1]) * gap[1];
      const m2 = ((c - b) / gap[1] - (d - b) / (gap[1] + gap[2]) + (d - c) / gap[2]) * gap[1];
      return b + m1 * u + (3 * (c - b) - 2 * m1 - m2) * u * u + (2 * (b - c) + m1 + m2) * u * u * u;
    };
    return new Vec(one("x"), one("y"), one("z"));
  };
}

/* A place in the drawing that other nodes can hang from. */
export class Node {
  position = new Vec();
  rotation = new Vec();
  size = 1;
  visible = true;
  children = [];
  parts = [];
  world = STILL;
  add(...nodes) {
    this.children.push(...nodes);
    return this;
  }
  local() {
    const { position: p, rotation: r, size: s } = this;
    const [a, b, c, d, e, f] = [cos(r.x), sin(r.x), cos(r.y), sin(r.y), cos(r.z), sin(r.z)];
    return [
      c * e * s,
      (a * f + b * e * d) * s,
      (b * f - a * e * d) * s,
      0,
      -c * f * s,
      (a * e - b * f * d) * s,
      (b * e + a * f * d) * s,
      0,
      d * s,
      -b * c * s,
      a * c * s,
      0,
      p.x,
      p.y,
      p.z,
      1,
    ];
  }
  /* Work out where this node and everything under it is in the world. */
  settle(parent = STILL) {
    this.world = multiply(parent, this.local());
    for (const c of this.children) c.settle(this.world);
  }
  /* A point of this node, in the world. */
  out(x = 0, y = 0, z = 0) {
    return apply(this.world, x, y, z);
  }
}

/* How a surface is painted. flat 1 ignores the light, gloss adds the highlight on hair, body marks the person. */
export const toon = (color, { flat = 0, gloss = 0, body = false, map = null, alpha = 1, order = 0 } = {}) => ({
  color,
  flat,
  gloss,
  body,
  map,
  alpha,
  order,
});

/* A painted shape with its ink line. */
export function ink(shape, paint, line = 0.009) {
  const node = new Node();
  node.parts.push({ shape, paint, line });
  return node;
}

/* A picture painted with a 2D canvas. */
export function picture(w, h, paint) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  paint(c.getContext("2d"), w, h);
  return c;
}

/* One vertex: position (12 bytes), normal and joint (4), color (4), line, gloss, flat and body (4), picture coordinates (4) */
const BYTES = 28;
const LINE_SCALE = 0.02;
const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));

/* Packs a tree into one buffer. Nodes marked joint can still move, nodes marked loose can be hidden. */
export function pack(root) {
  const joints = [root];
  const groups = new Map();
  let points = 0;
  let corners = 0;
  const walk = (node, matrix, joint, owner) => {
    let here = matrix;
    if (node !== root) {
      if (node.joint) {
        joint = joints.push(node) - 1;
        here = STILL;
      } else here = multiply(matrix, node.local());
      if (node.loose) owner = node;
    }
    for (const part of node.parts) {
      const { map, alpha, order } = part.paint;
      const single = map || alpha < 1 ? part : null;
      const key = single || owner;
      if (!groups.has(key)) groups.set(key, { owner, map, alpha, order, clear: alpha < 1 || order > 0, list: [] });
      groups.get(key).list.push({ ...part, matrix: here, joint });
      points += part.shape.points.length / 3;
      corners += part.shape.index.length;
    }
    for (const c of node.children) walk(c, here, joint, owner);
  };
  walk(root, STILL, 0, root);

  const data = new ArrayBuffer(points * BYTES);
  const floats = new Float32Array(data);
  const signed = new Int8Array(data);
  const bytes = new Uint8Array(data);
  const shorts = new Uint16Array(data);
  const index = new (points > 65535 ? Uint32Array : Uint16Array)(corners);
  let v = 0;
  let k = 0;
  const batches = [];
  for (const group of groups.values()) {
    const start = k;
    let lined = 0;
    group.list.sort((a, b) => !!b.line - !!a.line);
    for (const { shape, paint, line, matrix, joint } of group.list) {
      const color = rgb(paint.color);
      const first = v;
      for (let i = 0; i < shape.points.length / 3; i++, v++) {
        const o = v * BYTES;
        const p = apply(matrix, shape.points[i * 3], shape.points[i * 3 + 1], shape.points[i * 3 + 2]);
        const n = apply(matrix, shape.normals[i * 3], shape.normals[i * 3 + 1], shape.normals[i * 3 + 2], 0);
        const l = hypot(...n) || 1;
        for (let a = 0; a < 3; a++) {
          floats[o / 4 + a] = p[a];
          signed[o + 12 + a] = Math.round((n[a] / l) * 127);
          bytes[o + 16 + a] = color[a];
        }
        bytes[o + 15] = joint;
        bytes[o + 20] = Math.round((line / LINE_SCALE) * 255);
        bytes[o + 21] = paint.gloss * 255;
        bytes[o + 22] = paint.flat * 255;
        bytes[o + 23] = paint.body ? 255 : 0;
        shorts[(o + 24) / 2] = shape.uv[i * 2] * 65535;
        shorts[(o + 26) / 2] = shape.uv[i * 2 + 1] * 65535;
      }
      for (const i of shape.index) index[k++] = first + i;
      if (line) lined = k - start;
    }
    batches.push({ ...group, list: null, start, lined, count: k - start });
  }
  batches.sort((a, b) => a.order - b.order);
  return { data, index, batches, joints };
}

const vertex = `#version 300 es
  uniform mat4 uView, uJoint[18];
  uniform vec3 uEye;
  uniform float uHull;
  layout(location=0) in vec3 aPoint;
  layout(location=1) in vec3 aNormal;
  layout(location=2) in uint aJoint;
  layout(location=3) in vec3 aColor;
  layout(location=4) in vec4 aLook;
  layout(location=5) in vec2 aUv;
  out vec3 vN, vW, vV;
  out vec2 vUv;
  flat out vec3 vColor, vLook;
  void main() {
    mat4 joint = uJoint[aJoint];
    vN = normalize(mat3(joint) * aNormal);
    vW = (joint * vec4(aPoint, 1.0)).xyz + vN * aLook.x * ${LINE_SCALE} * uHull;
    vV = normalize(uEye - vW);
    vUv = aUv;
    vColor = mix(aColor / 12.92, pow((aColor + .055) / 1.055, vec3(2.4)), step(.04045, aColor));
    vLook = aLook.yzw;
    gl_Position = uView * vec4(vW, 1.0);
  }`;

/* Two looks: the painted world, and the world as a Wi-Fi wave sees it. uReach is the radius of the wave. */
const fragment = `#version 300 es
  precision highp float;
  uniform vec3 uLight, uShade, uTint, uSource, uLine;
  uniform float uReach, uTime, uReveal, uHull, uAlpha, uPlain;
  uniform bool uHasMap;
  uniform sampler2D uMap;
  in vec3 vN, vW, vV;
  in vec2 vUv;
  flat in vec3 vColor, vLook;
  out vec4 color;
  void main() {
    vec3 n = normalize(vN);
    float gloss = vLook.x, unlit = vLook.y, body = vLook.z;
    vec4 tex = uHasMap ? texture(uMap, vUv) : vec4(1.0);
    float alpha = tex.a * uAlpha;
    if (alpha < .02) discard;
    vec3 col = vColor * tex.rgb;
    if (uPlain < .5) {
      float l = dot(n, uLight);
      float lit = smoothstep(.02, .07, l);
      vec3 paint = mix(col * uShade, col, mix(lit, 1.0, unlit)) * uTint;
      if (gloss > 0.0) {
        vec3 h = normalize(uLight + vV);
        float g = smoothstep(.9, .925, dot(n, h));
        paint = mix(paint, paint + vec3(.30, .29, .40), g * gloss);
      }
      if (uHull > .5) paint = uLine;

      float d = distance(vW, uSource);
      float seen = smoothstep(uReach + .02, uReach - .02, d);
      /* In the guessing game the wave uncovers the painted world, and nobody shows before it arrives. */
      if (uReveal > .5) {
        if (body > .5 && seen < .5) discard;
        seen = 1.0 - seen;
      }
      float rim = pow(1.0 - max(dot(n, vV), 0.0), 1.6);
      float ring = smoothstep(.86, 1.0, sin(d * 15.0 - uTime * 7.0));
      vec3 night = vec3(.010, .013, .050) + vec3(.012, .016, .045) * max(l, 0.0);
      night += vec3(.05, .10, .26) * rim * .5;
      night += mix(vec3(.04, .13, .36), vec3(.80, .20, .06), body) * ring * .8 / (1.0 + d * .35);
      if (body > .5) night += vec3(.42, .07, .025) * rim + vec3(.055, .010, .018);
      if (uHull > .5) night = mix(vec3(.13, .24, .62), vec3(1.0, .34, .10), body);
      col = mix(paint, night, seen);
      float front = 1.0 - smoothstep(.0, .11, abs(d - uReach));
      col = mix(col, vec3(1.0, .55, .17), front * step(.05, uReach) * step(uReach, 7.5));
    }
    color = vec4(mix(col * 12.92, 1.055 * pow(col, vec3(1.0 / 2.4)) - .055, step(.0031308, col)), alpha);
  }`;

const linear = (hex) => rgb(hex).map((c) => (c / 255 <= 0.04045 ? c / 255 / 12.92 : ((c / 255 + 0.055) / 1.055) ** 2.4));

export class Painter {
  constructor(canvas, keep = false) {
    const options = { antialias: true, alpha: true, powerPreference: "low-power", preserveDrawingBuffer: keep };
    let gl = canvas.getContext("webgl2", { ...options, failIfMajorPerformanceCaveat: true });
    /* Without a graphics chip every frame takes long, so nothing should move by itself. */
    this.slow = !gl;
    gl ??= canvas.getContext("webgl2", options);
    if (!gl) throw new Error("This browser has no WebGL 2");
    let chip = gl.getParameter(gl.RENDERER);
    if (/^webkit/i.test(chip)) chip = gl.getParameter(gl.getExtension("WEBGL_debug_renderer_info")?.UNMASKED_RENDERER_WEBGL ?? gl.RENDERER);
    this.slow ||= /llvmpipe|swiftshader|software|basic render/i.test(chip);
    this.gl = gl;
    this.canvas = canvas;
    this.uploaded = new Map();
    this.textures = new Map();
    const program = (this.program = gl.createProgram());
    for (const [type, source] of [
      [gl.VERTEX_SHADER, vertex],
      [gl.FRAGMENT_SHADER, fragment],
    ]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    this.at = (name) => (this.at[name] ??= gl.getUniformLocation(program, name));
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    gl.depthFunc(gl.LEQUAL);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.uniform3fv(this.at("uLine"), linear("#2a2024"));
  }
  resize(w, h) {
    this.canvas.width = w;
    this.canvas.height = h;
    this.gl.viewport(0, 0, w, h);
  }
  number(name, value) {
    this.gl.uniform1f(this.at(name), value);
  }
  vector(name, value) {
    this.gl.uniform3fv(this.at(name), value);
  }
  color(name, hex) {
    this.vector(name, linear(hex));
  }
  /* Everything that is the same for the whole picture. */
  begin(eye) {
    const { gl } = this;
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniformMatrix4fv(this.at("uView"), false, eye.matrix());
    this.vector("uEye", [eye.position.x, eye.position.y, eye.position.z]);
  }
  buffers(drawing) {
    const { gl } = this;
    let vao = this.uploaded.get(drawing);
    if (vao) return vao;
    vao = gl.createVertexArray();
    drawing.buffers = [gl.createBuffer(), gl.createBuffer()];
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, drawing.buffers[0]);
    gl.bufferData(gl.ARRAY_BUFFER, drawing.data, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, drawing.buffers[1]);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, drawing.index, gl.STATIC_DRAW);
    [
      [3, gl.FLOAT, false, 0],
      [3, gl.BYTE, true, 12],
      null,
      [3, gl.UNSIGNED_BYTE, true, 16],
      [4, gl.UNSIGNED_BYTE, true, 20],
      [2, gl.UNSIGNED_SHORT, true, 24],
    ].forEach((a, i) => {
      gl.enableVertexAttribArray(i);
      if (a) gl.vertexAttribPointer(i, a[0], a[1], a[2], BYTES, a[3]);
      else gl.vertexAttribIPointer(i, 1, gl.UNSIGNED_BYTE, BYTES, 15);
    });
    this.uploaded.set(drawing, vao);
    return vao;
  }
  /* For drawings that are made anew in every frame. */
  forget(drawing) {
    const { gl } = this;
    gl.bindVertexArray(null);
    gl.deleteVertexArray(this.uploaded.get(drawing));
    for (const b of drawing.buffers) gl.deleteBuffer(b);
    this.uploaded.delete(drawing);
  }
  /* For a picture that was painted over. */
  renew(map) {
    this.gl.deleteTexture(this.textures.get(map));
    this.textures.delete(map);
  }
  texture(map) {
    const { gl } = this;
    let t = this.textures.get(map);
    if (t) return t;
    t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.SRGB8_ALPHA8, gl.RGBA, gl.UNSIGNED_BYTE, map);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const sharp = gl.getExtension("EXT_texture_filter_anisotropic");
    if (sharp) gl.texParameteri(gl.TEXTURE_2D, sharp.TEXTURE_MAX_ANISOTROPY_EXT, 4);
    this.textures.set(map, t);
    return t;
  }
  /* clear: false draws the solid parts, true draws the see-through ones, which have to come last. */
  draw(drawing, { clear = false, plain = false, matrices } = {}) {
    const { gl } = this;
    const size = drawing.index.BYTES_PER_ELEMENT;
    const type = size === 4 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT;
    const shown = drawing.batches.filter((b) => b.clear === clear && b.owner.visible);
    if (!shown.length) return;
    gl.bindVertexArray(this.buffers(drawing));
    gl.uniformMatrix4fv(this.at("uJoint"), false, (matrices || drawing.joints.map((j) => j.world)).flat());
    this.number("uPlain", plain ? 1 : 0);
    this.number("uHull", 0);
    if (clear) gl.enable(gl.BLEND);
    gl.depthMask(!clear);
    for (const b of shown) {
      const map = b.map && (b.map.now ?? b.map);
      gl.uniform1i(this.at("uHasMap"), map ? 1 : 0);
      this.number("uAlpha", b.alpha);
      if (map) gl.bindTexture(gl.TEXTURE_2D, this.texture(map));
      gl.drawElements(gl.TRIANGLES, b.count, type, b.start * size);
    }
    gl.disable(gl.BLEND);
    gl.depthMask(true);
    if (clear || plain) return;
    gl.uniform1i(this.at("uHasMap"), 0);
    this.number("uHull", 1);
    gl.cullFace(gl.FRONT);
    for (const b of shown) if (b.lined) gl.drawElements(gl.TRIANGLES, b.lined, type, b.start * size);
    gl.cullFace(gl.BACK);
  }
  /* Draws without looking at the depth, so that it shows through everything. */
  over(drawing, matrices) {
    this.gl.disable(this.gl.DEPTH_TEST);
    this.draw(drawing, { plain: true, matrices });
    this.gl.enable(this.gl.DEPTH_TEST);
  }
}

/* The camera. angle is the field of view from top to bottom. */
export class Eye {
  constructor(angle, shape = 1) {
    this.half = tan((angle * PI) / 360);
    this.shape = shape;
    /* The part of the picture to draw, as left, top, right and bottom from 0 to 1. */
    this.crop = [0, 0, 1, 1];
    this.position = new Vec();
    this.right = new Vec();
    this.up = new Vec();
    this.back = new Vec();
  }
  look(position, target) {
    this.position.copy(position);
    this.back.copy(position).sub(target).unit();
    this.right.cross(new Vec(0, 1, 0), this.back).unit();
    this.up.cross(this.back, this.right);
  }
  /* Where a point lands in the picture, from -1 to 1. */
  project(x, y, z) {
    const v = new Vec(x, y, z).sub(this.position);
    const depth = -v.dot(this.back) * this.half;
    return [v.dot(this.right) / depth / this.shape, v.dot(this.up) / depth];
  }
  matrix(near = 1, far = 60) {
    const { right: r, up: u, back: b, position: p } = this;
    const sx = 1 / this.half / this.shape;
    const sy = 1 / this.half;
    const a = -(far + near) / (far - near);
    const c = (-2 * far * near) / (far - near);
    const m = [
      r.x * sx,
      u.x * sy,
      b.x * a,
      -b.x,
      r.y * sx,
      u.y * sy,
      b.y * a,
      -b.y,
      r.z * sx,
      u.z * sy,
      b.z * a,
      -b.z,
      -r.dot(p) * sx,
      -u.dot(p) * sy,
      -b.dot(p) * a + c,
      b.dot(p),
    ];
    const [left, top, right, bottom] = this.crop;
    for (let i = 0; i < 16; i += 4) {
      m[i] = (m[i] - (left + right - 1) * m[i + 3]) / (right - left);
      m[i + 1] = (m[i + 1] - (1 - top - bottom) * m[i + 3]) / (bottom - top);
    }
    return m;
  }
}
