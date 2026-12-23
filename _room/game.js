/* "Now you be the model": match a signal from an unseen room to four labelled examples from the lab.
   The first two questions stay in the lab. The rest move to rooms the examples never covered. */
import { rooms } from "./places.js";
import { Stage, FAR, place, advance, getHero } from "./stage.js";
import { Strip, SUB, makeLink, limits } from "./channel.js";

const { min, random, floor, PI } = Math;
const SECONDS = 4;
const COLUMNS = 320;
const ANSWERS = ["walk", "wave", "crouch", "empty"];
const DOING = { walk: "I was walking", wave: "I was waving", crouch: "I was crouching", empty: "Nobody was there" };
const QUESTIONS = ["lab", "lab", "bedroom", "bedroom", "corridor", "corridor"];
const NAMES = { lab: "the lab", bedroom: "the bedroom", corridor: "the corridor" };
const EXAMPLES = {
  walk: { phase: 0, along: 0.4, turn: 0 },
  wave: { phase: 0.4, along: -0.9, turn: 0.3 },
  crouch: { phase: 0, along: 0.5, turn: 0.3 },
  empty: { phase: 0, along: 0, turn: 0 },
};

/* Four seconds of signal at the receiver, with a little receiver noise. */
function record(room, motion, start) {
  const hero = getHero();
  const link = makeLink(room);
  const s = { phase: start.phase, along: start.along };
  const out = [];
  for (let i = 0; i < COLUMNS; i++) {
    if (motion === "empty") out.push(link(null));
    else {
      place(room, motion, s, start.turn);
      out.push(link(hero.pose()));
      advance(room, motion, s, SECONDS / COLUMNS);
    }
  }
  return out;
}
const ranges = {};
function rangeOf(name, room) {
  ranges[name] ??= limits(record(room, "walk", { phase: 0, along: 0.3, turn: 0 }));
  return ranges[name];
}
function noisy(columns, [low, high]) {
  const spread = (high - low) * 0.07;
  const drift = new Float32Array(SUB);
  return columns.map((c) =>
    c.map((v, k) => {
      drift[k] += (random() - 0.5 - drift[k]) * 0.6;
      return v + drift[k] * spread;
    })
  );
}
const shuffled = (list) => {
  const a = [...list];
  for (let i = a.length - 1; i > 0; i--) {
    const j = floor(random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
};
/* Every movement appears at least once, and none twice in a row. */
function newQuiz() {
  for (;;) {
    const list = shuffled([...ANSWERS, ...shuffled(ANSWERS).slice(0, 2)]);
    if (list.every((m, i) => m !== list[i - 1])) return list;
  }
}

export function startGame() {
  const root = document.querySelector("#game");
  if (!root) return;
  const find = (s) => root.querySelector(s);
  const canvas = find("#game-room");
  const status = find("#game-status");
  const result = find("#game-result");
  const next = find("#game-next");
  const playhead = find(".playhead");
  const cards = [...root.querySelectorAll(".examples button")];
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const hero = getHero();
  const signal = new Strip(find("#game-strip"), COLUMNS);
  const samples = cards.map((b) => new Strip(b.querySelector("canvas"), COLUMNS));
  let stage = null;
  let quiz = newQuiz();
  let turnNo = 0;
  let start = null;
  let answered = false;
  let score = { lab: 0, new: 0 };
  let marks = [];
  let since = 0;
  let raf = 0;
  let last = 0;
  let visible = false;
  const still = () => reduced.matches || !stage || stage.painter.slow;

  const roomName = () => QUESTIONS[turnNo];
  function paint(strip, columns, range) {
    strip.range = range;
    strip.fill(columns);
    strip.draw();
  }
  function ask() {
    const name = roomName();
    const motion = quiz[turnNo];
    start = { phase: random() * PI * 2, along: random() * PI * 2, turn: -0.4 + random() * 1.4 };
    if (motion === "walk" && name === "corridor") start.along = 0.3 + random() * 0.6;
    const range = rangeOf(name, rooms[name]);
    paint(signal, noisy(record(rooms[name], motion, start), range), range);
    answered = false;
    since = 0;
    playhead.hidden = true;
    result.textContent = "";
    next.hidden = true;
    for (const b of cards) {
      b.disabled = false;
      b.removeAttribute("data-mark");
    }
    status.textContent = `Signal ${turnNo + 1} of ${QUESTIONS.length}, from ${NAMES[name]}${
      name === "lab" ? "" : ", a room with no examples"
    }. What am I doing?`;
    if (stage) {
      stage.setRoom(name);
      stage.motion = motion;
      stage.turn = start.turn;
      stage.at = { phase: start.phase, along: start.along };
      stage.reach = 0;
      stage.draw();
    }
  }
  function answer(value) {
    if (answered) return;
    answered = true;
    since = 0;
    const truth = quiz[turnNo];
    const name = roomName();
    const right = value === truth;
    if (right) score[name === "lab" ? "lab" : "new"]++;
    marks.push(right ? "🟩" : "🟥");
    for (const b of cards) {
      b.disabled = true;
      if (b.dataset.value === truth) b.setAttribute("data-mark", "right");
      else if (b.dataset.value === value) b.setAttribute("data-mark", "wrong");
    }
    let why = "";
    if (!right && name !== "lab")
      why =
        truth === "empty"
          ? ` Walls and furniture reflect Wi-Fi too, so ${NAMES[name]} looks different from the lab even when it is empty.`
          : ` Compare it with the lab example. The movement is the same, and ${NAMES[name]} changes the signal.`;
    result.textContent = `${right ? "Yes." : "No."} ${DOING[truth]}.${why}`;
    next.textContent = turnNo === QUESTIONS.length - 1 ? "See the result" : "Next signal";
    next.hidden = false;
    playhead.hidden = still();
    if (stage && (still() || !raf)) {
      stage.reach = FAR + 1;
      stage.draw();
    }
  }
  function finish() {
    find("#game-score").textContent = `${score.lab} of 2 in the lab, ${score.new} of 4 in new rooms`;
    find("#game-verdict").textContent =
      score.new / 4 < score.lab / 2
        ? "You learned the movements in one room, and they looked different in the next."
        : score.new > 2
          ? "The new rooms did not fool you. They do fool models."
          : "Hard, even in the lab. A model studies thousands of examples before it can do this.";
    root.setAttribute("data-done", "");
    find("#game-end").hidden = false;
    find("#game-again").focus({ preventScroll: true });
  }

  for (const b of cards) b.addEventListener("click", () => answer(b.dataset.value));
  next.addEventListener("click", () => {
    if (turnNo === QUESTIONS.length - 1) return finish();
    turnNo++;
    ask();
    if (matchMedia("(hover: none)").matches) canvas.scrollIntoView({ block: "nearest", behavior: reduced.matches ? "auto" : "smooth" });
  });
  find("#game-again").addEventListener("click", () => {
    quiz = newQuiz();
    turnNo = 0;
    score = { lab: 0, new: 0 };
    marks = [];
    root.removeAttribute("data-done");
    find("#game-end").hidden = true;
    ask();
  });

  /* On a phone this opens the share menu, elsewhere it copies the text. */
  const share = find("#game-share");
  share.addEventListener("click", async () => {
    const link = new URL("#game", document.querySelector('link[rel="canonical"]')?.href || location.href).href;
    const text = `From Wi-Fi alone, I guessed ${score.lab + score.new} of ${QUESTIONS.length} movements right.\nLab ${marks
      .slice(0, 2)
      .join("")} New rooms ${marks.slice(2).join("")}\n${link}`;
    try {
      if (navigator.share && matchMedia("(hover: none)").matches) return await navigator.share({ text });
      await navigator.clipboard.writeText(text);
      share.textContent = "Copied, paste it anywhere";
    } catch (err) {
      if (err.name === "AbortError") return;
      share.textContent = "This browser does not allow copying";
    }
    setTimeout(() => (share.textContent = "Share my result"), 2600);
  });

  function tick(now) {
    raf = requestAnimationFrame(tick);
    const dt = min(0.06, (now - last) / 1000);
    if (dt < 0.015) return;
    last = now;
    stage.pace(dt);
    stage.clock += dt;
    if (answered) {
      stage.reach = min(FAR + 1, stage.reach + dt * 3.4);
      since = (since + dt) % SECONDS;
      const s = { phase: start.phase, along: start.along };
      follow(s, since);
      stage.at = s;
      playhead.style.left = `${(since / SECONDS) * 100}%`;
      hero.setMood(stage.motion === "wave" ? "happy" : "calm");
    }
    stage.draw();
  }
  /* Walks forward in the same small steps as the recording, so the line on the strip matches the pose. */
  function follow(s, time) {
    const steps = floor((time / SECONDS) * COLUMNS);
    for (let i = 0; i < steps; i++) advance(stage.room, stage.motion === "empty" ? "wave" : stage.motion, s, SECONDS / COLUMNS);
  }
  function sync() {
    cancelAnimationFrame(raf);
    raf = 0;
    if (!still() && visible && !document.hidden) {
      last = performance.now();
      raf = requestAnimationFrame(tick);
    }
  }
  function layout() {
    const ratio = min(2, devicePixelRatio || 1);
    for (const strip of [signal, ...samples]) {
      strip.fit(ratio);
      strip.draw();
    }
    if (stage?.resize()) stage.draw();
  }

  /* The signals are simulated when someone gets close, and the 3D room is made when it comes into view. */
  const near = (margin, act) =>
    new IntersectionObserver((list, me) => act(list[list.length - 1].isIntersecting, me), { rootMargin: margin }).observe(root);
  root.hidden = false;
  near("900px", (close, me) => {
    if (!close) return;
    me.disconnect();
    const labRange = rangeOf("lab", rooms.lab);
    cards.forEach((b, i) => paint(samples[i], noisy(record(rooms.lab, b.dataset.value, EXAMPLES[b.dataset.value]), labRange), labRange));
    ask();
    new ResizeObserver(layout).observe(root);
    near("150px", (close) => {
      visible = close;
      if (visible && stage === null) {
        try {
          stage = new Stage(canvas, { reveal: true });
          stage.resize();
          stage.setRoom(roomName());
          stage.motion = quiz[turnNo];
          stage.turn = start.turn;
          stage.at = { phase: start.phase, along: start.along };
          stage.draw();
        } catch (err) {
          stage = false;
          root.setAttribute("data-flat", "");
        }
      }
      sync();
    });
  });
  document.addEventListener("visibilitychange", sync);
  reduced.addEventListener("change", sync);
}
