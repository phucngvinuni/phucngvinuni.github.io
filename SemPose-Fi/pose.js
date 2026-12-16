// Procedural 17-joint illustration. Coordinates are in metres, with Y pointing up.
// No sensor data or trained weights are loaded into the viewer.
(() => {
  const canvas = document.querySelector("#pose");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const play = document.querySelector("#playback");
  const tau = Math.PI * 2;
  const { sin, cos, sqrt, max, min } = Math;
  const initial = 68;
  let angle = initial,
    phase = 0.25,
    motion = "walk",
    playing = !reduced.matches;
  let visible = false,
    animation,
    last,
    drag;
  const mix = (a, b, t) => a.map((x, i) => x + (b[i] - x) * t);
  const add = ([x, y, z], dx, dy, dz) => [x + dx, y + dy, z + dz];

  // Heel travel and knee flexion follow a two-link leg, including a stance phase.
  function skeleton(time) {
    const walk = motion === "walk";
    const lift = motion === "reach" ? (1 + cos(time)) / 2 : 0;
    const bend = motion === "squat" ? (1 + cos(time)) / 2 : 0;
    const stride = walk ? cos(time) : 0;
    const lean = bend * 0.55 + (walk ? 0.13 : -0.08 * lift);
    const root = [walk ? 0.025 * sin(time) : 0, 0.948 - 0.36 * bend - 0.048 * stride * stride, -0.25 * bend];
    const upper = (len) => add(root, 0, cos(lean) * len, sin(lean) * len);
    const chest = upper(0.49);
    const p = [root];
    p[7] = upper(0.235);
    p[8] = chest;
    p[9] = add(chest, 0, 0.105, 0.02);
    p[10] = add(p[9], 0, 0.125, 0.042);
    for (const side of [-1, 1]) {
      const i = side === -1 ? 1 : 4;
      const hip = add(root, side * 0.101, 0, side * 0.04 * stride);
      const swing = walk ? max(0, -side * sin(time)) : 0;
      const ankle = [side * (walk ? 0.108 : 0.155), 0.095 + 0.16 * swing, 0.303 * side * stride - 0.075 * swing];
      const dz = ankle[2] - hip[2],
        dy = hip[1] - ankle[1];
      const offset = sqrt(max(0, 0.431 ** 2 / (dy * dy + dz * dz) - 0.25));
      p[i] = hip;
      p[i + 1] = add(mix(hip, ankle, 0.5), side * 0.02, offset * dz, offset * dy);
      p[i + 2] = ankle;
      const j = side === -1 ? 11 : 14;
      const shoulder = add(chest, side * 0.191, 0.016 * side * stride, -side * 0.067 * stride);
      const pitch = walk ? -0.61 * side * stride - 0.13 : lift * 2.78 + bend * 1.45;
      const elbow = pitch + (walk ? 0.66 - 0.22 * side * stride : 0.31);
      p[j] = shoulder;
      p[j + 1] = add(shoulder, side * 0.058, -0.298 * cos(pitch), 0.298 * sin(pitch));
      p[j + 2] = add(p[j + 1], -side * 0.014, -0.265 * cos(elbow), 0.265 * sin(elbow));
    }
    return p;
  }

  // Stable samples around the long axis of each body segment prevent flicker.
  const rings = [];
  function surface(a, b, radius, depth, profile, rows, cols) {
    const points = [];
    for (let i = 0; i < rows; i++) {
      const t = (i + 0.5) / rows,
        u = t * (profile.length - 1),
        n = Math.floor(u);
      const scale = profile[n] + (profile[n + 1] - profile[n]) * (u - n);
      for (let j = 0; j < cols; j++) {
        const theta = (tau * (j + 0.31 * sin(i * 0.54))) / cols;
        points.push([t, cos(theta) * radius * scale, sin(theta) * depth * scale]);
      }
    }
    rings.push({ a, b, points });
  }
  const oval = [0.15, 0.68, 0.91, 1, 0.99, 0.85, 0.58, 0.1];
  surface(17, 18, 0.212, 0.126, [0.52, 0.95, 0.82, 0.77, 0.87, 1, 0.97, 0.45], 54, 45);
  surface(8, 10, 0.064, 0.062, [1, 0.9, 0.82, 0.97], 14, 15);
  surface(19, 20, 0.093, 0.11, oval, 26, 31);
  for (const [i, j, k] of [
    [1, 11, 21],
    [4, 14, 24],
  ]) {
    surface(i, i + 1, 0.088, 0.098, [1, 1.04, 0.92, 0.8, 0.64, 0.6], 36, 22);
    surface(i + 1, i + 2, 0.068, 0.075, [0.78, 0.91, 1, 0.86, 0.63, 0.49, 0.53], 36, 20);
    surface(i + 2, k, 0.064, 0.061, [0.68, 1, 0.84, 0.71, 0.42], 17, 16);
    surface(j, j + 1, 0.066, 0.067, [0.9, 1, 0.9, 0.79, 0.64], 28, 17);
    surface(j + 1, j + 2, 0.052, 0.055, [0.75, 1, 0.9, 0.67, 0.56], 24, 15);
    surface(k + 1, k + 2, 0.045, 0.036, oval, 15, 14);
  }

  const edges = [
    [0, 1],
    [1, 2],
    [2, 3],
    [0, 4],
    [4, 5],
    [5, 6],
    [0, 7],
    [7, 8],
    [8, 9],
    [9, 10],
    [8, 11],
    [11, 12],
    [12, 13],
    [8, 14],
    [14, 15],
    [15, 16],
  ];
  function drawBody(p, project, size) {
    p[17] = add(p[0], 0, -0.085, 0);
    p[18] = add(p[8], 0, 0.055, 0);
    p[19] = add(p[10], 0, -0.14, 0);
    p[20] = add(p[10], 0, 0.125, 0);
    for (const [i, j, k] of [
      [1, 11, 21],
      [4, 14, 24],
    ]) {
      p[k] = add(p[i + 2], 0, -0.055, 0.18);
      p[k + 1] = mix(p[j + 1], p[j + 2], 0.93);
      p[k + 2] = mix(p[j + 1], p[j + 2], 1.55);
    }
    // Project each ring basis only once, then draw the particle cloud in screen space.
    ctx.fillStyle = "#5feaff";
    for (const { a, b, points } of rings) {
      const from = project(p[a]),
        to = project(p[b]);
      const y = p[b][1] - p[a][1],
        z = p[b][2] - p[a][2],
        len = Math.hypot(y, z) || 1;
      const [xx, xy, xz] = project([1, 0, 0], false);
      const [zx, zy, zz] = project([0, -z / len, y / len], false);
      ctx.fillStyle = a === 1 || a === 2 || a === 11 || a === 12 ? "#8cafff" : "#65e5ff";
      for (const [t, u, v] of points) {
        const x = from[0] + (to[0] - from[0]) * t + u * xx + v * zx;
        const screenY = from[1] + (to[1] - from[1]) * t + u * xy + v * zy;
        ctx.globalAlpha = 0.34 + 0.24 * min(1, max(-1, (u * xz + v * zz) * 10));
        ctx.fillRect(x, screenY, size, size);
      }
    }
    ctx.globalAlpha = 1;
    const joints = p.slice(0, 17).map((point) => project(point));
    ctx.lineCap = "round";
    for (const [width, color] of [
      [9, "#128cff52"],
      [4, "#50c8ff"],
      [1.7, "#e6ffff"],
    ]) {
      ctx.lineWidth = width;
      ctx.strokeStyle = color;
      ctx.beginPath();
      for (const [i, j] of edges) {
        ctx.moveTo(joints[i][0], joints[i][1]);
        ctx.lineTo(joints[j][0], joints[j][1]);
      }
      ctx.stroke();
    }
    for (const [x, y, z] of joints.sort((a, b) => a[2] - b[2])) {
      const radius = 4.4 + z * 1.6;
      for (const [r, c] of [
        [radius + 6, "#2bc9ff33"],
        [radius + 1.5, "#168cff"],
        [radius, "#f4ffff"],
      ]) {
        ctx.beginPath();
        ctx.arc(x, y, r, 0, tau);
        ctx.fillStyle = c;
        ctx.fill();
      }
    }
  }

  function field(t) {
    // Fading CSI traces behind the projected pose.
    const ink = ctx.createLinearGradient(0, 0, 560, 0);
    for (const [offset, color] of [
      [0, "#259fff00"],
      [0.19, "#3692ff"],
      [0.39, "#20e7ff"],
      [0.51, "#437aff"],
      [0.75, "#9a82ff"],
      [1, "#786eff00"],
    ])
      ink.addColorStop(offset, color);
    ctx.strokeStyle = ink;
    ctx.fillStyle = ink;
    for (let i = 0; i < 37; i++) {
      ctx.beginPath();
      for (let x = 0; x <= 560; x += 4) {
        const u = i / 36;
        const envelope = 28 + 45 * sin(x * 0.012 + u * 1.7) ** 2;
        const y = 223 + (u - 0.5) * 77 + envelope * sin(x * 0.024 + u * 3.6 - t * 0.44) + 17 * sin(x * 0.045 + u * 1.3 + t * 0.47);
        ctx.lineTo(x, y);
        if (i % 3 === 0 && x % 12 === 0) ctx.fillRect(x, y, 1.5, 1.5);
      }
      ctx.lineWidth = i % 9 === 0 ? 1.25 : 0.75;
      ctx.globalAlpha = i % 9 === 0 ? 0.64 : 0.28;
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    ctx.lineWidth = 1;
    for (let i = 0; i < 5; i++) {
      ctx.strokeStyle = ["#3f8df930", "#6fafff7a", "#42d8ff87", "#57b1ff50", "#6887fb28"][i];
      ctx.beginPath();
      ctx.ellipse(280, 393, 77 + 28 * i, 13 + i * 5, 0, 0, tau);
      ctx.stroke();
    }
    for (let i = 0; i < 72; i++) {
      const a = (i * tau) / 72;
      const l = i % 6 === 0 ? 12 : 5;
      ctx.strokeStyle = "#74bbf996";
      ctx.beginPath();
      ctx.moveTo(280 + 150 * cos(a), 393 + 26 * sin(a));
      ctx.lineTo(280 + (150 + l) * cos(a), 393 + (26 + l * 0.18) * sin(a));
      ctx.stroke();
    }
  }

  function draw() {
    const theta = (angle * tau) / 360,
      c = cos(theta),
      s = sin(theta);
    const scale = motion === "reach" ? 162 : 188;
    function project([x, y, z], translate = true) {
      const depth = z * c - x * s;
      return [(translate ? 280 : 0) + (x * c + z * s) * scale, (translate ? 393 : 0) + (-y + depth * 0.14) * scale, depth];
    }
    ctx.clearRect(0, 0, 560, 436);
    field(phase);
    drawBody(skeleton(phase), project, 1.45);
  }
  function resize() {
    const ratio = min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(canvas.clientWidth * ratio);
    canvas.height = Math.round(canvas.clientHeight * ratio);
    ctx.setTransform(canvas.width / 560, 0, 0, canvas.height / 436, 0, 0);
    draw();
  }
  function tick(now) {
    if (now - last >= 32) {
      phase += min(now - last, 70) * (motion === "walk" ? 0.0039 : 0.0022);
      last = now;
      draw();
    }
    animation = requestAnimationFrame(tick);
  }
  function sync() {
    cancelAnimationFrame(animation);
    play.querySelector("use").setAttribute("href", playing ? "#pause" : "#play");
    play.setAttribute("aria-label", playing ? "Pause animation" : "Play animation");
    if (playing && visible && !document.hidden) {
      last = performance.now();
      animation = requestAnimationFrame(tick);
    }
  }
  new ResizeObserver(resize).observe(canvas);
  new IntersectionObserver((entries) => {
    visible = entries[entries.length - 1].isIntersecting;
    sync();
  }).observe(canvas);
  document.addEventListener("visibilitychange", sync);
  reduced.addEventListener("change", () => {
    playing = !reduced.matches;
    sync();
  });
  play.addEventListener("click", () => {
    playing = !playing;
    sync();
  });
  document.querySelectorAll("#motion button").forEach((button) => {
    button.addEventListener("click", () => {
      for (const btn of button.parentElement.children) btn.setAttribute("aria-pressed", btn === button);
      motion = button.dataset.motion;
      phase = 0.25;
      draw();
    });
  });
  function rotate(degrees) {
    angle = degrees === 180 ? 180 : ((((degrees + 180) % 360) + 360) % 360) - 180;
    canvas.setAttribute("aria-valuenow", Math.round(angle));
    canvas.setAttribute("aria-valuetext", Math.round(angle) + " degrees");
    draw();
  }
  document.querySelector("#reset").addEventListener("click", () => rotate(initial));
  canvas.addEventListener("pointerdown", (e) => {
    if (!e.isPrimary || e.button !== 0) return;
    canvas.setPointerCapture(e.pointerId);
    drag = { x: e.clientX, angle };
  });
  canvas.addEventListener("pointermove", (e) => {
    if (drag && canvas.hasPointerCapture(e.pointerId)) rotate(drag.angle + ((e.clientX - drag.x) * 320) / canvas.clientWidth);
  });
  canvas.addEventListener("lostpointercapture", () => {
    drag = null;
  });
  canvas.addEventListener("keydown", (e) => {
    const offsets = { ArrowLeft: -10, ArrowRight: 10, ArrowUp: 10, ArrowDown: -10 };
    if (e.key in offsets) rotate(angle + offsets[e.key]);
    else if (e.key === "Home") rotate(-180);
    else if (e.key === "End") rotate(180);
    else return;
    e.preventDefault();
  });
  rotate(initial);
  sync();
})();
