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
  let seconds = 3600;
  function bytes(value) {
    const order = Math.floor(Math.log10(value) / 3);
    return (value / 1000 ** order).toLocaleString("en-US", { maximumSignificantDigits: 4 }) + " " + ["B", "kB", "MB", "GB", "TB"][order];
  }
  function calculate() {
    const frames = Number(streams.value) * seconds * 9;
    $("#count").value = streams.value;
    $("#raw").textContent = bytes(frames * 41059);
    $("#encoded").textContent = bytes(frames * 193);
    $("#saved").textContent = bytes(frames * (41059 - 193));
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
