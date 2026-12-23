/* A room as a depth camera would scan it: thousands of colored points on every surface. */
const { hypot, random, sqrt, cos, log, PI } = Math;
const BYTES = 16;

/* Scatters points over the triangles of a packed drawing, in proportion to their area. */
export function scan(drawing, density) {
  const { data, index, batches } = drawing;
  const floats = new Float32Array(data);
  const bytes = new Uint8Array(data);
  const STEP = 28;
  const at = (i) => [0, 1, 2].map((k) => floats[(i * STEP) / 4 + k]);
  const noise = () => sqrt(-2 * log(1 - random())) * cos(2 * PI * random()) * 0.004;
  const parts = [];
  const points = [];
  const colors = [];
  for (const b of batches) {
    if (b.clear) continue;
    const start = points.length / 3;
    const pixels = b.map && b.map.getContext("2d").getImageData(0, 0, b.map.width, b.map.height).data;
    const uv = new Uint16Array(data);
    let debt = 0;
    for (let t = b.start; t < b.start + b.count; t += 3) {
      const [i, j, k] = [index[t], index[t + 1], index[t + 2]];
      const [p, q, r] = [at(i), at(j), at(k)];
      const [a, c] = [q.map((v, n) => v - p[n]), r.map((v, n) => v - p[n])];
      debt += (hypot(a[1] * c[2] - a[2] * c[1], a[2] * c[0] - a[0] * c[2], a[0] * c[1] - a[1] * c[0]) / 2) * density;
      for (; debt > 0; debt--) {
        let [u, v] = [random(), random()];
        if (u + v > 1) [u, v] = [1 - u, 1 - v];
        points.push(...p.map((x, n) => x + a[n] * u + c[n] * v + noise()));
        let color = [0, 1, 2].map((n) => bytes[i * STEP + 16 + n]);
        if (pixels) {
          const [s, w] = [0, 1].map((n) => {
            const f = (m) => uv[(m * STEP + 24) / 2 + n] / 65535;
            return f(i) + (f(j) - f(i)) * u + (f(k) - f(i)) * v;
          });
          const x = Math.min(b.map.width - 1, (s * b.map.width) | 0);
          const y = Math.min(b.map.height - 1, ((1 - w) * b.map.height) | 0);
          color = [0, 1, 2].map((n) => pixels[(y * b.map.width + x) * 4 + n]);
        }
        colors.push(...color.map((n) => n * (0.86 + random() * 0.14)));
      }
    }
    parts.push({ owner: b.owner, start, count: points.length / 3 - start });
  }
  const out = new ArrayBuffer((points.length / 3) * BYTES);
  const f = new Float32Array(out);
  const u8 = new Uint8Array(out);
  for (let i = 0; i < points.length / 3; i++) {
    for (let n = 0; n < 3; n++) {
      f[i * 4 + n] = points[i * 3 + n];
      u8[i * BYTES + 12 + n] = colors[i * 3 + n];
    }
    u8[i * BYTES + 15] = random() * 255;
  }
  return { data: out, parts };
}

const vertex = `#version 300 es
  uniform mat4 uView;
  uniform float uSize, uShown, uWifi;
  layout(location=0) in vec3 aPoint;
  layout(location=1) in vec4 aColor;
  out vec3 vColor;
  void main() {
    gl_Position = uView * vec4(aPoint, 1.0);
    gl_PointSize = aColor.a <= uShown ? uSize / gl_Position.w : 0.0;
    if (aColor.a > uShown) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    float light = dot(aColor.rgb, vec3(.3, .6, .1));
    vColor = mix(aColor.rgb * .94, mix(vec3(.13, .17, .46), vec3(.38, .47, .86), light), uWifi);
  }`;
const fragment = `#version 300 es
  precision mediump float;
  in vec3 vColor;
  out vec4 color;
  void main() {
    if (length(gl_PointCoord - .5) > .5) discard;
    color = vec4(vColor, 1.0);
  }`;

/* Draws scans to the canvas of a Painter. */
export class ScanPainter {
  constructor(painter) {
    const { gl } = painter;
    this.painter = painter;
    this.uploaded = new Map();
    this.program = gl.createProgram();
    for (const [type, source] of [
      [gl.VERTEX_SHADER, vertex],
      [gl.FRAGMENT_SHADER, fragment],
    ]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(this.program, shader);
    }
    gl.linkProgram(this.program);
    this.at = Object.fromEntries(["uView", "uSize", "uShown", "uWifi"].map((name) => [name, gl.getUniformLocation(this.program, name)]));
  }
  /* shown: how much of the scan has arrived, from 0 to 1 */
  draw(cloud, eye, { size, shown = 1, wifi = false }) {
    const { gl } = this.painter;
    let vao = this.uploaded.get(cloud);
    if (!vao) {
      vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
      gl.bufferData(gl.ARRAY_BUFFER, cloud.data, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, BYTES, 0);
      gl.vertexAttribPointer(1, 4, gl.UNSIGNED_BYTE, true, BYTES, 12);
      this.uploaded.set(cloud, vao);
    }
    gl.useProgram(this.program);
    gl.bindVertexArray(vao);
    gl.uniformMatrix4fv(this.at.uView, false, eye.matrix());
    gl.uniform1f(this.at.uSize, size);
    gl.uniform1f(this.at.uShown, shown);
    gl.uniform1f(this.at.uWifi, wifi ? 1 : 0);
    for (const p of cloud.parts) if (p.owner.visible) gl.drawArrays(gl.POINTS, p.start, p.count);
    gl.useProgram(this.painter.program);
  }
}
