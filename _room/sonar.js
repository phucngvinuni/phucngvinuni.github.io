/* "Wave at me": feels a hand with the Doppler shift of a tone that is too high for most adults to hear.
   echo() reads one spectrum around the tone, example() simulates one, and the rest is the page.
   Nothing is recorded, stored or sent. */
import { Strip } from "./channel.js";
import { $, TAU, ratio } from "./figure.js";

const { abs, cos, max, min, round, sin, sign, log10, random } = Math;
const SOUND = 343;
const SIZE = 8192;
const SIDE = 30; /* pitches shown above and below the tone */
const NEAR = 3; /* the tone itself fills this many pitches on each side */
const COLUMNS = 300;
const WIFI = 5.25e9 / 2.998e8;

/* Finds movement in one spectrum. levels: decibels from the highest pitch to the lowest, with the tone in the middle.
   quiet: the same when nothing moves. Returns how strongly each side stands out and the average shift in steps. */
export function echo(levels, quiet) {
  let up = 0;
  let down = 0;
  let shift = 0;
  let pitches = 0;
  for (let k = NEAR; k <= SIDE; k++)
    for (const side of [1, -1]) {
      const i = SIDE - side * k;
      const extra = levels[i] - quiet[i] - 6;
      if (extra <= 0) continue;
      if (side > 0) up += extra;
      else down += extra;
      shift += extra * k * side;
      pitches++;
    }
  const total = up + down || 1;
  return { moving: pitches > 1 && total > 16, side: (up - down) / total, shift: shift / total };
}

/* Follows the movement over time and recognises a wave: at least four quick turns between towards and away. */
export function follower() {
  let turns = [];
  let smooth = 0;
  let speed = 0;
  let calm = 0;
  let last = -9;
  let way = 0;
  let held = 0;
  return (now, dt, found, step, tone) => {
    const { moving } = found;
    const clear = moving && abs(found.side) > 0.25;
    smooth += ((clear ? found.side : 0) - smooth) * min(1, dt * 14);
    speed += ((clear ? (found.shift * step * SOUND) / 2 / tone : 0) - speed) * min(1, dt * 12);
    calm = moving ? 0 : calm + dt;
    const next = clear ? sign(found.side) : 0;
    held = next === way ? held + dt : 0;
    way = next;
    let waved = false;
    if (way && held > 0.04 && turns.at(-1)?.way !== way) {
      if (turns.length && now - turns.at(-1).now > 0.8) turns = [];
      turns.push({ way, now });
      if (turns.length > 3 && now - last > 3) {
        waved = true;
        last = now;
        turns = [];
      }
    }
    return { push: smooth, speed, held, calm, waved };
  };
}
/* The loudest each pitch gets while nothing moves. */
export const loudest = (list) => list.reduce((most, levels) => most.map((v, i) => max(v, levels[i])));

/* The same spectrum, simulated: a tone, a hand at distance(t) metres that returns 2% of it, and a little noise. */
export function example(distance, seconds, step, tone) {
  const rate = 1200;
  const n = round(rate / step);
  const wave = SOUND / tone;
  const samples = round((seconds + n / rate) * rate);
  const re = new Float32Array(samples);
  const im = new Float32Array(samples);
  for (let i = 0; i < samples; i++) {
    const a = (-2 * TAU * distance(i / rate - n / rate / 2)) / wave;
    re[i] = 1 + 0.02 * cos(a) + (random() - 0.5) * 0.002;
    im[i] = 0.02 * sin(a) + (random() - 0.5) * 0.002;
  }
  const window = Float32Array.from({ length: n }, (_, i) => 0.42 - 0.5 * cos((TAU * i) / n) + 0.08 * cos((2 * TAU * i) / n));
  const out = [];
  for (let c = 0; c < COLUMNS; c++) {
    const first = round((c / COLUMNS) * seconds * rate);
    const levels = new Float32Array(SIDE * 2 + 1);
    for (let row = 0; row <= SIDE * 2; row++) {
      const turn = (-TAU * (SIDE - row)) / n;
      const [tc, ts] = [cos(turn), sin(turn)];
      let [x, y, a, b] = [1, 0, 0, 0];
      for (let i = 0; i < n; i++) {
        const w = window[i];
        const p = re[first + i] * w;
        const q = im[first + i] * w;
        a += p * x - q * y;
        b += p * y + q * x;
        [x, y] = [x * tc - y * ts, x * ts + y * tc];
      }
      levels[row] = 10 * log10((a * a + b * b) / n / n + 1e-12) - 30;
    }
    out.push(levels);
  }
  return out;
}
/* A hand that comes closer, moves away, and then waves. */
const smoothstep = (a, b, t) => {
  const u = max(0, min(1, (t - a) / (b - a)));
  return u * u * (3 - 2 * u);
};
export const hand = (t) =>
  0.45 -
  0.25 * smoothstep(0.9, 1.7, t) +
  0.25 * smoothstep(2.4, 3.2, t) -
  0.045 * sin((t - 4) * 15) * smoothstep(4, 4.3, t) * (1 - smoothstep(6, 6.3, t));
export const EXAMPLE = { seconds: 7.4, step: 48000 / SIZE, tone: 19000 };

const median = (list) => Float32Array.from(list).sort()[list.length >> 1];
const wait = (ms) => new Promise((done) => setTimeout(done, ms));

function startPage() {
  const view = $("#echo");
  if (!view) return;
  const strip = new Strip(view, COLUMNS, SIDE * 2 + 1);
  const say = $("#wave-say");
  const startButton = $("#wave-start");
  const exampleButton = $("#wave-example");
  const label = $("#echo-label");
  const out = { way: $("#wave-way"), speed: $("#wave-speed"), sound: $("#wave-sound"), wifi: $("#wave-wifi") };
  const host = $(".host");
  let session = 0;
  let stop = () => {};

  const act = (detail) => host?.dispatchEvent(new CustomEvent("act", { detail }));
  function speak(text) {
    if (say.textContent !== text) say.textContent = text;
  }
  /* The numbers hold the fastest moment for a while, so that they can be read. */
  let peak = { now: -9, speed: 0 };
  function show({ speed, calm }, tone, now) {
    if (calm > 0.9) speed = 0;
    if (abs(speed) >= abs(peak.speed) || now < peak.now || now - peak.now > 0.8) peak = { now, speed };
    const v = peak.speed;
    out.way.textContent = abs(v) < 0.04 ? "Still" : v > 0 ? "Closer" : "Away";
    out.speed.textContent = `${abs(v).toFixed(2)} m/s`;
    out.sound.textContent = `${round((2 * v * tone) / SOUND)} Hz`.replace("-", "−");
    out.wifi.textContent = `${round(2 * v * WIFI)} Hz`.replace("-", "−");
  }
  function rest() {
    out.way.textContent = "Still";
    out.speed.textContent = "0.00 m/s";
    out.sound.textContent = out.wifi.textContent = "0 Hz";
    act({ push: 0 });
  }
  function react(state, words) {
    act({ push: state.push, wave: state.waved });
    if (state.waved) words.until = words.now + 2.6;
    if (words.now < words.until) speak("I felt that. Hello!");
    else if (state.held > 0.1 && state.push > 0.35) speak("Closer.");
    else if (state.held > 0.1 && state.push < -0.35) speak("Now it moves away.");
    else if (state.calm > 1.6) speak(words.idle);
  }

  /* ---- the example ---- */
  let columns;
  const makeExample = () => (columns ??= example(hand, EXAMPLE.seconds, EXAMPLE.step, EXAMPLE.tone));
  function showExample() {
    strip.range = [-101, -58];
    strip.fill(makeExample());
    strip.fit(ratio());
    strip.draw();
  }
  function playExample() {
    stop();
    const me = ++session;
    const quiet = loudest(makeExample().slice(0, 24));
    const follow = follower();
    const words = { now: 0, until: -1, idle: "This is a simulated hand." };
    speak("This is a simulated hand. It comes closer, moves away, and then waves.");
    label.textContent = "Simulated example";
    exampleButton.textContent = "Stop the example";
    strip.clear();
    let at = 0;
    let last = performance.now();
    let shown = 0;
    stop = () => {
      session++;
      stop = () => {};
      exampleButton.textContent = "Show an example";
      rest();
      showExample();
    };
    const tick = (now) => {
      if (me !== session) return;
      at += min(0.1, (now - last) / 1000);
      last = now;
      const until = min(COLUMNS, round((at / EXAMPLE.seconds) * COLUMNS));
      for (; shown < until; shown++) {
        strip.push(columns[shown]);
        const dt = EXAMPLE.seconds / COLUMNS;
        words.now = shown * dt;
        const state = follow(words.now, dt, echo(columns[shown], quiet), EXAMPLE.step, EXAMPLE.tone);
        show(state, EXAMPLE.tone, words.now);
        if (words.now > 0.8) react(state, words);
      }
      strip.draw();
      if (at > EXAMPLE.seconds + 1.4) {
        stop();
        return speak("That was the example. Press start to try it with your own hand.");
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  /* ---- the microphone ---- */
  async function listen() {
    stop();
    const me = ++session;
    const problem = (text) => {
      if (me === session) stop();
      speak(text);
    };
    let stream;
    let audio;
    startButton.textContent = "Stop";
    stop = () => {
      session++;
      stop = () => {};
      startButton.textContent = "Start with my microphone";
      stream?.getTracks().forEach((t) => t.stop());
      audio?.close();
      label.textContent = "Simulated example";
      rest();
      showExample();
      speak("Stopped. The tone and the microphone are off.");
    };
    speak("Your browser will ask for the microphone. Nothing is recorded or sent.");
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new DOMException("", "NotSupportedError");
      audio = new AudioContext({ latencyHint: "interactive" });
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      if (me !== session) return stream.getTracks().forEach((t) => t.stop());
      await audio.resume();
    } catch (err) {
      const why = {
        NotAllowedError: "I may not use the microphone here. You can allow it next to the address of this page, then press the button again.",
        NotFoundError: "I cannot find a microphone on this device. The example shows what it would look like.",
        NotSupportedError: "This browser does not let me use a microphone. The example shows what it would look like.",
      };
      return problem(why[err.name] || "The microphone did not start. Another program may be using it.");
    }

    const step = audio.sampleRate / SIZE;
    const analyser = new AnalyserNode(audio, { fftSize: SIZE, smoothingTimeConstant: 0 });
    audio.createMediaStreamSource(stream).connect(analyser);
    const volume = new GainNode(audio, { gain: 0 });
    const tone = new OscillatorNode(audio, { frequency: 19000 });
    tone.connect(volume).connect(audio.destination);
    tone.start();
    const spectrum = new Float32Array(analyser.frequencyBinCount);
    const read = (centre) => {
      analyser.getFloatFrequencyData(spectrum);
      return Float32Array.from({ length: SIDE * 2 + 1 }, (_, i) => max(-160, spectrum[centre + SIDE - i]));
    };

    /* Speakers and microphones differ, so take the highest pitch that comes through well. */
    speak("Looking for a tone that your speaker and microphone can handle. Keep still for a second.");
    label.textContent = "Your microphone";
    strip.clear();
    strip.draw();
    let best = { clear: -1 };
    for (const hertz of [20000, 19500, 19000, 18500, 18000]) {
      const centre = round(hertz / step);
      if (centre + 260 > spectrum.length) continue;
      volume.gain.setTargetAtTime(0, audio.currentTime, 0.008);
      await wait(45);
      tone.frequency.value = centre * step;
      volume.gain.setTargetAtTime(0.35, audio.currentTime, 0.012);
      await wait(330);
      if (me !== session) return;
      const levels = read(centre);
      const around = [...spectrum.slice(centre - 240, centre - 80), ...spectrum.slice(centre + 80, centre + 240)];
      const clear = levels[SIDE] - median(around);
      if (clear > best.clear) best = { clear, centre };
      if (clear > 38) break;
    }
    if (best.clear < 18)
      return problem("I cannot hear the tone. Use the speakers of the laptop itself, turn the volume up to about half, and try again.");
    const { centre } = best;
    volume.gain.setTargetAtTime(0, audio.currentTime, 0.008);
    await wait(45);
    tone.frequency.value = centre * step;
    volume.gain.setTargetAtTime(0.35, audio.currentTime, 0.012);
    await wait(420);

    /* What the room sounds like when nothing moves. */
    const still = [];
    for (let i = 0; i < 24; i++) {
      await wait(30);
      if (me !== session) return;
      still.push(read(centre));
    }
    const quiet = loudest(still);
    const floor = median(quiet);
    strip.range = [floor - 6, floor + 49];
    const follow = follower();
    const words = { now: 0, until: -1, idle: "I am listening. Push your hand towards the screen, or wave." };
    speak(words.idle);
    let last = performance.now();
    const begin = last;
    const tick = (now) => {
      if (me !== session) return;
      requestAnimationFrame(tick);
      const dt = min(0.1, (now - last) / 1000);
      if (dt < 0.02) return;
      last = now;
      words.now = (now - begin) / 1000;
      const levels = read(centre);
      const found = echo(levels, quiet);
      const state = follow(words.now, dt, found, step, centre * step);
      if (state.calm > 0.4) levels.forEach((v, k) => (quiet[k] += (max(v, quiet[k] - 6) - quiet[k]) * dt * 0.5));
      strip.push(levels);
      strip.draw();
      show(state, centre * step, words.now);
      react(state, words);
    };
    requestAnimationFrame(tick);
  }

  startButton.addEventListener("click", () => (startButton.textContent === "Stop" ? stop() : listen()));
  exampleButton.addEventListener("click", () => (exampleButton.textContent === "Stop the example" ? stop() : playExample()));
  document.addEventListener("visibilitychange", () => document.hidden && stop());
  addEventListener("pagehide", () => stop());
  rest();
  requestAnimationFrame(() => setTimeout(showExample));
  new ResizeObserver(() => {
    strip.fit(ratio());
    strip.draw();
  }).observe(view);
}
if (typeof document !== "undefined") startPage();
