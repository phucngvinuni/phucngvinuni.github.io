/* The character in the page heads. It breathes, blinks, looks up at the reader, and follows the pointer.
   The still picture stays for reduced motion and for computers without a graphics chip. */
import { Painter } from "./ink.js";
import { getHero } from "./stage.js";
import { WIDTH, HEIGHT, strike, paintPose } from "./poses.js";

const { abs, sin, exp, max, min, PI, random, round } = Math;
const MARGIN = 110;
const host = document.querySelector(".host");
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const page = document.documentElement;
const wifi = () => page.getAttribute("data-view") === "wifi";
const clamp = (v, limit) => max(-limit, min(limit, v));

function wake() {
  const canvas = host.querySelector("canvas");
  let painter;
  try {
    painter = new Painter(canvas);
  } catch (err) {
    return;
  }
  if (painter.slow) return;
  const hero = getHero();
  const pose = strike(host.dataset.pose);
  const { head, spine, R } = hero.rig;
  const rest = head.rotation.clone();
  const chest = spine.rotation.x;
  const arm = [R.arm.shoulder, R.arm.elbow].map((joint) => ({ joint, from: joint.rotation.clone() }));
  /* The canvas is the frame of the still picture plus room to move, but never wider than the page. */
  const [left, top, right, bottom] = pose.frame;
  const { back } = pose.eye;
  const turn = Math.atan2(back.x, back.z);
  const tilt = Math.asin(back.y) + chest;
  function frame() {
    const box = host.getBoundingClientRect();
    const beside = min(MARGIN, ((page.clientWidth - box.right) * (right - left)) / box.width);
    pose.eye.crop = [(left - MARGIN) / WIDTH, (top - MARGIN) / HEIGHT, (right + beside) / WIDTH, (bottom + MARGIN) / HEIGHT];
    Object.assign(canvas.style, {
      left: `${(-100 * MARGIN) / (right - left)}%`,
      top: `${(-100 * MARGIN) / (bottom - top)}%`,
      width: `${100 * (1 + (MARGIN + beside) / (right - left))}%`,
      height: `${100 * (1 + (2 * MARGIN) / (bottom - top))}%`,
    });
  }
  frame();
  addEventListener("resize", frame);

  let clock = 0;
  let last = 0;
  let raf = 0;
  let visible = false;
  let blink = 1.9;
  let hop = 1;
  let look = [0, 0];
  let aim = [0, 0];
  let care = 0;
  /* Until when the character looks at something, and when it looks up by itself again. */
  let until = 2.6;
  let glance = 0.9;
  /* On the page "Wave at me" a hand pushes the character back, and a wave is answered. */
  let push = 0;
  let lean = 0;
  let greet = 0;
  let raised = 0;

  function draw() {
    if (!canvas.width) return;
    const ease = care * care * (3 - 2 * care);
    const breath = sin(clock * 1.9) * min(1, clock);
    head.rotation.set(
      rest.x + (clamp(look[1] * 0.42 - tilt, 0.6) - rest.x) * ease,
      rest.y + (clamp(turn + look[0] * 0.8, 0.85) - rest.y) * ease,
      rest.z * (1 - ease) + 0.012 * breath - look[0] * 0.08 * ease
    );
    head.rotation.x += 0.16 * lean;
    spine.rotation.x = chest + 0.011 * breath - 0.3 * lean;
    if (raised > 0.001) {
      const w = sin(clock * 9);
      [
        [-0.12, 0, -2.08 - 0.05 * w],
        [-0.12, 0, -0.42 - 0.36 * w],
      ].forEach((to, i) => {
        const { joint, from } = arm[i];
        joint.rotation.set(...["x", "y", "z"].map((axis, k) => from[axis] + (to[k] - from[axis]) * raised));
      });
      head.rotation.z += 0.09 * raised;
    }
    const lift = hop < 1 ? 0.07 * sin(hop * PI) : 0;
    hero.root.position.y = lift;
    hero.setMood(
      hop < 1 || raised > 0.3 ? "happy" : lean > 0.45 ? "wow" : blink < 0.12 ? "blink" : ease > 0.4 && pose.mood === "happy" ? "calm" : pose.mood
    );
    paintPose(painter, pose, wifi(), clock, lift);
  }
  function tick(now) {
    raf = requestAnimationFrame(tick);
    const dt = min(0.06, (now - last) / 1000);
    if (dt < 0.028) return;
    last = now;
    clock += dt;
    blink = blink < 0 ? 2 + random() * 3 : blink - dt;
    hop = min(1, hop + dt * 2.6);
    if (clock > glance) {
      aim = [0, 0];
      until = clock + 1.7;
      glance = clock + 7 + random() * 5;
    }
    care = clamp(care + (clock < until && clock > 0.9 ? dt : -dt) * 3.2, 1);
    care = max(0, care);
    lean += (push - lean) * (1 - exp(-dt * 9));
    greet = max(0, greet - dt);
    raised += ((greet ? 1 : 0) - raised) * (1 - exp(-dt * 9));
    const pull = 1 - exp(-dt * 7);
    look = look.map((v, i) => v + (aim[i] - v) * pull);
    draw();
  }
  function sync() {
    cancelAnimationFrame(raf);
    if (!visible || document.hidden || reduced.matches) return;
    last = performance.now();
    raf = requestAnimationFrame(tick);
  }

  addEventListener(
    "pointermove",
    (e) => {
      if (e.pointerType !== "mouse" || !visible) return;
      const box = host.getBoundingClientRect();
      aim = [clamp((e.clientX - box.left - box.width / 2) / 420, 1), clamp((e.clientY - box.top - box.height * 0.27) / 360, 1)];
      until = clock + 2.4;
      glance = max(glance, clock + 6);
    },
    { passive: true }
  );
  host.addEventListener("click", () => {
    if (hop === 1) hop = 0;
  });
  host.addEventListener("act", ({ detail }) => {
    push = detail.push || 0;
    if (detail.wave) greet = 2.4;
    if (abs(push) < 0.2 && !greet) return;
    aim = [0, 0];
    until = max(until, clock + 1.2);
  });
  new MutationObserver(draw).observe(page, { attributes: true, attributeFilter: ["data-view"] });
  canvas.addEventListener("webglcontextlost", () => {
    cancelAnimationFrame(raf);
    host.classList.remove("live");
    visible = false;
  });
  new ResizeObserver(() => {
    const sharp = min(2, devicePixelRatio || 1);
    painter.resize(round(canvas.clientWidth * sharp), round(canvas.clientHeight * sharp));
    draw();
    host.classList.add("live");
  }).observe(canvas);
  new IntersectionObserver((entries) => {
    visible = entries[entries.length - 1].isIntersecting;
    sync();
  }).observe(host);
  document.addEventListener("visibilitychange", sync);
  reduced.addEventListener("change", () => {
    host.classList.toggle("live", !reduced.matches);
    sync();
  });
}
/* The still picture and the text come first. */
if (host && !reduced.matches) requestAnimationFrame(() => setTimeout(wake));
