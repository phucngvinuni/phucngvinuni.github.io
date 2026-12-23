/* Home page scenes: the room beside the introduction, and the guessing game further down.
   Everything is simulated in the browser. No recorded data or trained model is loaded.
   Build: see README.md in this folder. */
import { Stage, FAR, place, advance, getHero } from "./stage.js";
import { Strip, makeLink, limits } from "./channel.js";
import { startGame } from "./game.js";

const { max, min } = Math;
const $ = (s) => document.querySelector(s);
const page = document.documentElement;
const pageSensing = () => page.getAttribute("data-view") === "wifi";

function startRoom() {
  const figure = $("#room");
  const canvas = $("#room-canvas");
  if (!figure || !canvas) return;
  let stage;
  try {
    stage = new Stage(canvas);
  } catch (err) {
    figure.classList.add("still");
    return;
  }
  const hero = getHero();
  const strip = new Strip($("#csi-canvas"), 420);
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const playButton = $("#room-play");
  const viewButton = $("#room-view");
  const STEP = 1 / 60;

  let link = makeLink(stage.room);
  let playing = !reduced.matches && !stage.painter.slow;
  let visible = false;
  let raf = 0;
  let last = 0;
  let debt = 0;
  let sensing = false;
  let toured = !playing || pageSensing();
  let blink = 2.4;
  let drag = null;
  let lastPose = null;

  const poseAt = (s) => {
    place(stage.room, stage.motion, s, stage.facing);
    return hero.pose();
  };
  const between = (a, b, t) => a.map((v, i) => [v[0] + (b[i][0] - v[0]) * t, v[1] + (b[i][1] - v[1]) * t, v[2] + (b[i][2] - v[2]) * t]);
  /* Fill the strip with the seconds just before now, so a paused page still shows a signal. */
  function prefill() {
    link = makeLink(stage.room);
    const s = { ...stage.at };
    const list = [];
    let previous = poseAt(s);
    for (let i = 0; i < strip.columns; i += 2) {
      advance(stage.room, stage.motion, s, -STEP);
      const next = poseAt(s);
      list.push(link(previous), link(between(previous, next, 0.5)));
      previous = next;
    }
    strip.range = limits(list);
    strip.fill(list.reverse());
    lastPose = poseAt(stage.at);
  }
  function draw() {
    stage.draw();
    strip.draw();
  }
  function setSensing(on, instant) {
    sensing = on;
    if (instant) stage.reach = on ? FAR + 1 : 0;
  }
  function tick(now) {
    raf = requestAnimationFrame(tick);
    const dt = min(0.06, (now - last) / 1000);
    if (dt < 0.015) return;
    last = now;
    stage.pace(dt);
    stage.clock += dt;
    debt += dt;
    while (debt >= STEP) {
      advance(stage.room, stage.motion, stage.at, STEP);
      const next = poseAt(stage.at);
      strip.push(link(between(lastPose, next, 0.5)));
      strip.push(link(next));
      lastPose = next;
      debt -= STEP;
    }
    if (sensing && stage.reach <= FAR) stage.reach += dt * 2.7;
    else if (!sensing && stage.reach > 0) stage.reach = max(0, min(stage.reach, FAR) - dt * 5.4);
    blink -= dt;
    hero.setMood(blink < 0.11 ? "blink" : stage.motion === "wave" ? "happy" : "calm");
    if (blink < 0) blink = 2.2 + ((stage.clock * 7.3) % 2.4);
    if (!toured && stage.clock > 1.6) {
      toured = true;
      setSensing(true);
      setTimeout(() => setSensing(pageSensing()), 6200);
    }
    draw();
  }
  function sync() {
    cancelAnimationFrame(raf);
    playButton.textContent = playing ? "Pause" : "Play";
    if (playing && visible && !document.hidden) {
      last = performance.now();
      raf = requestAnimationFrame(tick);
    }
  }

  const group = (selector, act) => {
    const el = $(selector);
    el.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      for (const x of el.querySelectorAll("button")) x.setAttribute("aria-pressed", String(x === b));
      act(b.dataset.value);
      prefill();
      draw();
    });
  };
  group("#room-choice", (v) => stage.setRoom(v));
  group("#motion-choice", (v) => {
    stage.motion = v;
    stage.at.phase = v === "walk" ? 0.9 : v === "wave" ? 0.4 : 3.2;
    hero.setMood(v === "wave" ? "happy" : "calm");
  });
  /* The whole site has one Wi-Fi view. Pressed here, its wave starts at the router in the room. */
  viewButton.addEventListener("click", () => {
    toured = true;
    document.dispatchEvent(new CustomEvent("wifi-view", { detail: { on: !pageSensing(), from: stage.source() } }));
  });
  new MutationObserver(() => {
    toured = true;
    setSensing(pageSensing(), !playing);
    if (!playing) draw();
  }).observe(page, { attributes: true, attributeFilter: ["data-view"] });
  playButton.addEventListener("click", () => {
    playing = !playing;
    sync();
  });

  const clampPitch = (v) => max(0.12, min(1.15, v));
  canvas.addEventListener("pointerdown", (e) => {
    if (!e.isPrimary || e.button !== 0) return;
    canvas.setPointerCapture(e.pointerId);
    drag = { x: e.clientX, y: e.clientY, yaw: stage.yaw, pitch: stage.pitch };
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag || !canvas.hasPointerCapture(e.pointerId)) return;
    stage.yaw = drag.yaw - (e.clientX - drag.x) * 0.0075;
    if (e.pointerType === "mouse") stage.pitch = clampPitch(drag.pitch + (e.clientY - drag.y) * 0.005);
    if (!playing) draw();
  });
  canvas.addEventListener("lostpointercapture", () => (drag = null));
  canvas.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") stage.yaw += 0.12;
    else if (e.key === "ArrowRight") stage.yaw -= 0.12;
    else if (e.key === "ArrowUp") stage.pitch = clampPitch(stage.pitch + 0.08);
    else if (e.key === "ArrowDown") stage.pitch = clampPitch(stage.pitch - 0.08);
    else return;
    e.preventDefault();
    draw();
  });
  canvas.addEventListener("webglcontextlost", (e) => {
    e.preventDefault();
    cancelAnimationFrame(raf);
    figure.classList.add("still");
  });

  setSensing(pageSensing(), true);
  prefill();
  new ResizeObserver(() => {
    if (!stage.resize()) return;
    strip.fit(min(2, devicePixelRatio || 1));
    draw();
  }).observe(canvas);
  new IntersectionObserver((entries) => {
    visible = entries[entries.length - 1].isIntersecting;
    sync();
  }).observe(canvas);
  document.addEventListener("visibilitychange", sync);
  reduced.addEventListener("change", () => {
    playing = !reduced.matches && !stage.painter.slow;
    sync();
  });
  figure.classList.add("ready");
}
startGame();
/* The still picture and the text come first. */
requestAnimationFrame(() => setTimeout(startRoom));
