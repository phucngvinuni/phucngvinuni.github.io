(() => {
  const $ = (selector) => document.querySelector(selector);
  const menu = $("#menu");
  function setMenu(open) {
    menu.setAttribute("aria-expanded", open);
    $("#navlinks").classList.toggle("open", open);
  }
  menu.onclick = () => setMenu(menu.getAttribute("aria-expanded") !== "true");
  document.addEventListener("click", (e) => {
    if (!menu.contains(e.target)) setMenu(false);
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && menu.getAttribute("aria-expanded") === "true") {
      setMenu(false);
      menu.focus();
    }
  });

  // Keep pressed state and the content it controls in sync.
  function select(group, onSelect) {
    const buttons = document.querySelectorAll(group + " button");
    for (const button of buttons)
      button.addEventListener("click", () => {
        for (const other of buttons) other.setAttribute("aria-pressed", other === button);
        onSelect(button.dataset);
      });
  }
  const captions = {
    training: "Figure 2a. Source training with paired CSI and pose labels.",
    adaptation: "Figure 2b. Label-free adaptation to a new room.",
    inference: "Figure 2c. Split inference between edge devices and the server.",
  };
  select("#steps", ({ step }) => {
    $(".diagram").dataset.step = step;
    $("#method-caption").textContent = captions[step];
  });
  const dialog = $("dialog");
  document.querySelectorAll(".zoom").forEach((button) => {
    button.addEventListener("click", () => {
      const original = button.querySelector("img"),
        image = dialog.querySelector("img");
      image.alt = original.alt;
      image.src = original.src;
      dialog.showModal();
    });
  });
  $("#close").onclick = () => dialog.close();
  dialog.addEventListener("click", (e) => {
    if (e.target === dialog) dialog.close();
  });

  // Table I, arXiv:2612.22460v1. Each protocol gives MPJPE and PCK@50
  // in that order, with each score stored as [mean, standard deviation].
  const rows = [
    ["SemPose-Fi + TTVQ-A", [266.4, 5.3], [59.7, 1.6], [294.4, 5.2], [47.3, 1.8], [269.9, 9.8], [57.6, 2.2]],
    ["SemPose-Fi source", [354, 2.6], [28.9, 0.6], [347, 2.2], [31.3, 0.5], [342, 2.3], [32.4, 0.6]],
    ["DT-Pose + recon. TTA", [353.3, 3.1], [16.4, 0.8], [356.2, 3], [16.9, 0.9], [347.3, 2.8], [23.1, 0.7]],
    ["GraphPose-Fi", [302.7, 1.8], [36.5, 0.3], [373.4, 3.5], [27.5, 0.9], [352, 3.2], [37.4, 0.7]],
    ["DT-Pose", [332.7, 2.4], [32.1, 0.4], [338.3, 2.5], [25.1, 0.6], [316.8, 2.1], [36.2, 0.5]],
    ["TinySense", [348.7, 2.8], [30.9, 0.5], [352.6, 2.9], [30.5, 0.6], [349.5, 3.1], [30.7, 0.5]],
    ["MetaFi++", [367.8, 3.5], [43.2, 0.7], [360.2, 3.1], [34.1, 0.8], [369.5, 3.6], [31, 0.6]],
    ["HPE-Li", [381.1, 4.2], [28.8, 0.9], [378.2, 3.8], [28.1, 1.1], [388.4, 4.5], [27.3, 0.8]],
  ];
  // Single-seed scores from the official release, BER 0.05.
  const checkpoints = [
    [252.1, 63.5],
    [286.5, 51.0],
    [261.0, 60.4],
  ];
  let protocol = 0,
    metric = 0;
  const items = rows.map(([name]) => {
    const item = document.createElement("li");
    item.innerHTML = "<span></span><i aria-hidden='true'><b></b></i><strong></strong>";
    item.firstElementChild.textContent = name;
    $("#bars").append(item);
    return item;
  });
  function plot() {
    const name = "p" + (protocol + 1);
    const [error, pck] = checkpoints[protocol];
    $("#selected-protocol").textContent = name.toUpperCase();
    $("#command").textContent = "DATASET_ROOT=/path/to/MMFi_Dataset ./eval.sh " + name;
    $("#checkpoint-scores").textContent =
      "At a bit error rate of 0.05, the released " +
      name.toUpperCase() +
      " checkpoint scores " +
      error.toFixed(1) +
      " mm MPJPE and " +
      pck.toFixed(1) +
      "% PCK@50.";
    const col = 1 + protocol * 2 + metric;
    const max = metric ? 100 : 400;
    const unit = metric ? "%" : " mm";
    items.forEach((item, i) => {
      const [mean, sd] = rows[i][col];
      item.querySelector("b").style.width = (100 * mean) / max + "%";
      item.querySelector("strong").textContent = mean.toFixed(1) + " ± " + sd.toFixed(1);
    });
    const before = rows[1][col][0],
      after = rows[0][col][0];
    $("#actions").textContent = ["P1 · 14 daily activities", "P2 · 13 rehabilitation exercises", "P3 · All 27 actions"][protocol];
    $("#chart-title").textContent = metric ? "PCK@50 (%) · Higher is better" : "MPJPE (mm) · Lower is better";
    $("#improvement").textContent = metric ? "+" + (after - before).toFixed(1) : "−" + ((100 * (before - after)) / before).toFixed(1) + "%";
    $("#change").textContent = metric ? "percentage points in PCK@50" : "mean joint position error";
    $("#comparison").textContent =
      "TTVQ-A " + (metric ? "raises PCK@50" : "reduces MPJPE") + " from " + before.toFixed(1) + unit + " to " + after.toFixed(1) + unit + ".";
    $("#definition").textContent = metric
      ? "PCK@50 counts joints within half the distance from the right hip to the left shoulder."
      : "MPJPE measures the average distance between estimated and ground-truth joint positions.";
  }
  select("#protocol", ({ index }) => {
    protocol = Number(index);
    plot();
  });
  select("#metric", ({ index }) => {
    metric = Number(index);
    plot();
  });
  plot();

  // Table VI payloads, normalized to the same frame count for comparison.
  const streams = $("#streams");
  const rawBytes = 41059,
    semanticBytes = 193,
    fps = 9;
  const plotArea = $(".plot"),
    cursor = $(".cursor");
  let seconds = 3600,
    logarithmic = true;
  let interval, unit, start, end, position, yMin, yMax;
  $("#reduction").textContent = ((1 - semanticBytes / rawBytes) * 100).toFixed(2) + "%";
  function bytes(value) {
    if (value === 0) return "0";
    const order = Math.floor(Math.log10(value) / 3);
    return (value / 1000 ** order).toLocaleString("en-US", { maximumSignificantDigits: 4 }) + " " + ["B", "kB", "MB", "GB", "TB"][order];
  }
  function trafficAt(time, payload) {
    return Number(streams.value) * fps * interval * time * payload;
  }
  function xFraction(time) {
    return (time - start) / (end - start);
  }
  function yFraction(value) {
    const scaled = logarithmic ? Math.log10(value) : value;
    return (yMax - scaled) / (yMax - yMin);
  }
  function drawSeries(name, payload) {
    // Extra samples keep the log curve smooth between the selectable times.
    const steps = logarithmic ? 150 : 1;
    const points = [];
    for (let i = 0; i <= steps; i++) {
      const time = start + ((end - start) * i) / steps;
      points.push((600 * xFraction(time)).toFixed(2) + " " + (220 * yFraction(trafficAt(time, payload))).toFixed(2));
    }
    const path = "M" + points.join(" L");
    $("#" + name + "-line").setAttribute("d", path);
    $("#" + name + "-area").setAttribute("d", path + " L600 220 H0 Z");
  }
  function showPoint(time, inspect = true) {
    position = Math.max(start, Math.min(end, time));
    const raw = trafficAt(position, rawBytes),
      encoded = trafficAt(position, semanticBytes);
    const x = xFraction(position);
    cursor.classList.toggle("inspect", inspect);
    cursor.style.setProperty("--point", x * 100 + "%");
    cursor.querySelector(".raw-key").style.top = yFraction(raw) * 100 + "%";
    cursor.querySelector(".semantic-key").style.top = yFraction(encoded) * 100 + "%";
    const tip = $(".readout");
    tip.classList.toggle("flip", x > 0.5);
    tip.querySelector("b").textContent = position + " " + unit;
    const fields = tip.querySelectorAll("strong");
    fields[0].textContent = bytes(raw);
    fields[1].textContent = bytes(encoded);
    plotArea.setAttribute("aria-valuenow", position);
    plotArea.setAttribute("aria-valuetext", position + " " + unit + ", Raw CSI " + bytes(raw) + ", Semantic indices " + bytes(encoded));
  }
  function drawTraffic() {
    // A logarithmic axis cannot include zero. Start at the first full time unit.
    [interval, unit] = seconds === 60 ? [1, "s"] : seconds === 3600 ? [60, "min"] : [3600, "h"];
    start = logarithmic ? 1 : 0;
    end = seconds / interval;
    const peak = trafficAt(end, rawBytes);
    const step = 10 ** Math.floor(Math.log10(peak)) / 2;
    yMin = logarithmic ? Math.floor(Math.log10(trafficAt(start, semanticBytes))) : 0;
    yMax = logarithmic ? Math.ceil(Math.log10(peak)) : Math.ceil(peak / step) * step;
    const divisions = logarithmic ? yMax - yMin : 4;
    const yAxis = $(".y-axis"),
      xAxis = $(".x-axis");
    yAxis.replaceChildren();
    xAxis.replaceChildren();
    for (let i = 0; i <= divisions; i++) {
      const tick = document.createElement("span");
      tick.style.bottom = (i / divisions) * 100 + "%";
      tick.textContent = bytes(logarithmic ? 10 ** (yMin + i) : (yMax * i) / divisions);
      yAxis.append(tick);
    }
    for (const t of [start, end / 4, end / 2, (end * 3) / 4, end]) {
      const tick = document.createElement("span");
      tick.style.left = xFraction(t) * 100 + "%";
      tick.textContent = t + " " + unit;
      xAxis.append(tick);
    }
    drawSeries("raw", rawBytes);
    drawSeries("semantic", semanticBytes);
    plotArea.setAttribute("aria-valuemin", start);
    plotArea.setAttribute("aria-valuemax", end);
    showPoint(end, false);
  }
  function inspectTime(event) {
    const bounds = plotArea.getBoundingClientRect();
    showPoint(Math.round(start + ((event.clientX - bounds.left) / bounds.width) * (end - start)));
  }
  plotArea.addEventListener("pointerdown", (event) => {
    plotArea.focus({ preventScroll: true });
    inspectTime(event);
  });
  plotArea.addEventListener("pointercancel", () => showPoint(end, false));
  plotArea.addEventListener("pointermove", inspectTime);
  plotArea.addEventListener("pointerleave", (event) => {
    if (event.pointerType !== "touch") showPoint(end, false);
  });
  plotArea.addEventListener("blur", () => showPoint(end, false));
  plotArea.addEventListener("keydown", (event) => {
    const keys = { ArrowLeft: position - 1, ArrowRight: position + 1, ArrowDown: position - 1, ArrowUp: position + 1, Home: start, End: end };
    if (event.key === "Escape") return showPoint(end, false);
    if (!Object.hasOwn(keys, event.key)) return;
    event.preventDefault();
    showPoint(keys[event.key]);
  });
  select("#scale", (data) => {
    logarithmic = data.scale === "log";
    drawTraffic();
  });
  function calculate() {
    const frames = Number(streams.value) * seconds * fps;
    $("#count").value = streams.value;
    $("#raw").textContent = bytes(frames * rawBytes);
    $("#encoded").textContent = bytes(frames * semanticBytes);
    $("#saved").textContent = bytes(frames * (rawBytes - semanticBytes));
    drawTraffic();
  }
  select("#duration", (data) => {
    seconds = Number(data.seconds);
    calculate();
  });
  streams.addEventListener("input", calculate);
  calculate();

  const copy = $("#copy-bib"),
    code = $("#bibtex");
  let feedback;
  copy.onclick = async () => {
    const label = copy.querySelector("span");
    clearTimeout(feedback);
    try {
      await navigator.clipboard.writeText(code.textContent);
      label.textContent = "Copied!";
    } catch {
      const selection = window.getSelection();
      selection.selectAllChildren(code);
      let copied = false;
      try {
        copied = document.execCommand("copy");
      } catch {}
      if (copied) selection.removeAllRanges();
      label.textContent = copied ? "Copied!" : "Select & copy";
    }
    feedback = setTimeout(() => {
      label.textContent = "Copy BibTeX";
    }, 2200);
  };
  document.documentElement.classList.add("enhanced");
})();
