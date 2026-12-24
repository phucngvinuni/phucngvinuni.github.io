/* The figure on the page of the testbed: one session, and the four things that are kept from it.
   The rooms are the simulated ones of this site, not recordings. */
import { Node, along, at, cylinder, pack, sphere } from "./ink.js";
import { rooms } from "./places.js";
import { router } from "./rooms.js";
import { Stage, advance, copies, drawSkeleton, place, getHero } from "./stage.js";
import { ScanPainter, scan } from "./cloud.js";
import { Strip, limits, makeLink } from "./channel.js";
import { $, animate, ratio, reduced } from "./figure.js";

const { min } = Math;
const COLUMNS = 420;
const root = $("#session");
const wifi = () => document.documentElement.getAttribute("data-view") === "wifi";

function start() {
  const canvas = $("canvas", root);
  const strip = new Strip($("[data-part=strip]", root), COLUMNS);
  const pins = [...root.querySelectorAll(".pin")];
  const kept = { scan: true, pose: true, routers: true, signal: true };
  let stage;
  try {
    stage = new Stage(canvas);
  } catch (err) {
    root.setAttribute("data-flat", "");
    return;
  }
  const { painter } = stage;
  const scans = new ScanPainter(painter);
  const clouds = new Map();
  const pairs = new Map();
  const dark = { bones: copies(16, cylinder(0.013, 0.013, 1, 8), "#231d20"), dots: copies(17, sphere(0.03, 14, 10), "#d9603c") };
  const line = copies(1, cylinder(0.006, 0.006, 1, 6), "#40568f");
  let link;
  let shown = reduced.matches ? 1 : 0;

  const pair = (room) => {
    if (!pairs.has(room)) {
      const both = new Node();
      for (const [spot, color, turn] of [
        [room.tx, "#ff8a4c", room.tx[0] < 0 ? 1 : -1],
        [room.rx, "#58b07a", -0.7],
      ]) {
        const one = router(color);
        one.position.set(...spot);
        one.rotation.y = turn;
        both.add(one);
      }
      pairs.set(room, pack(both));
    }
    return pairs.get(room);
  };
  function fill() {
    link = makeLink(stage.room);
    const s = { ...stage.at };
    const list = [];
    for (let i = 0; i < COLUMNS; i++) {
      place(stage.room, "walk", s, 0);
      list.push(link(getHero().pose()));
      advance(stage.room, "walk", s, -1 / 60);
    }
    strip.range = limits(list);
    strip.fill(list.reverse());
  }
  function draw() {
    const { room, eye } = stage;
    const night = wifi();
    stage.reach = night ? 9 : 0;
    const { furniture, pose } = stage.begin();
    if (!clouds.has(room)) clouds.set(room, scan(furniture, 1150));
    if (kept.scan) scans.draw(clouds.get(room), eye, { size: canvas.height * 0.052, shown, wifi: night });
    if (kept.routers) {
      painter.draw(pair(room));
      painter.draw(line, { plain: true, matrices: [at([0, -9, 0], 0), along(room.tx, room.rx)] });
    }
    if (kept.pose) drawSkeleton(painter, pose, undefined, night ? undefined : dark);
    if (kept.signal && kept.pose) stage.drawPulses(pose);
    [room.tx, room.rx].forEach(([x, y, z], i) => {
      const [px, py] = eye.project(x, y + 0.2, z);
      pins[i].hidden = !kept.routers;
      pins[i].style.left = `${((px + 1) / 2) * 100}%`;
      pins[i].style.top = `${((1 - py) / 2) * 100}%`;
    });
    strip.draw();
  }
  function resize() {
    stage.resize();
    strip.fit(ratio());
  }

  $("[data-part=rooms]", root).addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    for (const x of b.parentElement.children) x.setAttribute("aria-pressed", String(x === b));
    stage.setRoom(b.dataset.value);
    shown = reduced.matches ? 1 : 0;
    fill();
    draw();
  });
  $("[data-part=kept]", root).addEventListener("change", (e) => {
    kept[e.target.name] = e.target.checked;
    strip.canvas.style.opacity = kept.signal ? 1 : 0.12;
    draw();
  });
  stage.orbit(draw);
  resize();
  fill();
  root.classList.add("ready");
  let first = true;
  let playing = !painter.slow;
  const go = animate(root, (dt) => {
    if (first || !dt) resize();
    first = false;
    if (dt && playing) {
      stage.clock += dt;
      advance(stage.room, "walk", stage.at, dt);
      place(stage.room, "walk", stage.at, 0);
      strip.push(link(getHero().pose()));
      shown = min(1, shown + dt * 0.55);
    } else if (painter.slow) shown = 1;
    draw();
    return playing;
  });
  const play = $(".play", root);
  play.hidden = painter.slow || reduced.matches;
  play.addEventListener("click", () => {
    playing = !playing;
    play.textContent = playing ? "Pause" : "Play";
    go();
  });
}
if (root) requestAnimationFrame(() => setTimeout(start));
