/* Wi-Fi view, paper filter, BibTeX copy, video clip and image zoom. */
(() => {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");

  /* The Wi-Fi view. The choice is remembered, and a wave spreads from where it was switched on. */
  const page = document.documentElement;
  const isWifi = () => page.getAttribute("data-view") === "wifi";
  const showView = () => {
    for (const b of document.querySelectorAll(".view-switch, #room-view")) b.setAttribute("aria-pressed", String(isWifi()));
    document.querySelector('meta[name="theme-color"]').content = isWifi() ? "#0e0c2e" : "#faf7f0";
  };
  function setView(on, [x, y]) {
    try {
      localStorage.setItem("view", on ? "wifi" : "paper");
    } catch (err) {
      /* The choice lasts for this page only. */
    }
    const apply = () => {
      if (on) page.setAttribute("data-view", "wifi");
      else page.removeAttribute("data-view");
      showView();
    };
    if (!document.startViewTransition || reduced.matches) return apply();
    const reach = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
    const front = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    front.setAttribute("class", "wavefront");
    front.innerHTML = `<circle cx="${x}" cy="${y}" r="0"/>`.repeat(3);
    page.setAttribute("data-sweep", on ? "out" : "back");
    for (const [name, value] of Object.entries({ x, y, reach })) page.style.setProperty(`--sweep-${name}`, `${value}px`);
    const change = document.startViewTransition(() => {
      apply();
      document.body.append(front);
      [...front.children].forEach((c, i) => {
        const r = [0, reach].map((v) => Math.max(0, v - i * 46) + "px");
        c.animate({ r: on ? r : r.reverse() }, { duration: 950, easing: "cubic-bezier(.35,.05,.45,1)", fill: "both" });
      });
    });
    change.finished.finally(() => {
      front.remove();
      page.removeAttribute("data-sweep");
    });
  }
  showView();
  document.querySelector(".view-switch").addEventListener("click", (e) => {
    const box = e.currentTarget.querySelector("svg").getBoundingClientRect();
    setView(!isWifi(), [box.left + box.width / 2, box.top + box.height / 2]);
  });
  document.addEventListener("wifi-view", (e) => setView(e.detail.on, e.detail.from));
  addEventListener("storage", (e) => {
    if (e.key !== "view") return;
    if (e.newValue === "wifi") page.setAttribute("data-view", "wifi");
    else page.removeAttribute("data-view");
    showView();
  });

  /* The pictures of the papers move and open. The code for that is only fetched when somebody comes near the list. */
  const { papersSrc } = document.currentScript.dataset;
  const signs = ["pointerover", "focusin", "click"];
  let clicked = null;
  let script = null;
  const near = (e) => {
    if (!e.target.closest?.(".papers")) return;
    if (e.type === "click") clicked = e.target.closest(".paper-thumb");
    if (script) return;
    script = document.createElement("script");
    script.src = papersSrc;
    script.onload = () => {
      for (const sign of signs) removeEventListener(sign, near);
      clicked?.click();
    };
    document.head.append(script);
  };
  if (document.querySelector(".paper-thumb")) for (const sign of signs) addEventListener(sign, near, { passive: true });

  const filter = document.querySelector("#paper-filter");
  if (filter) {
    const items = [...document.querySelectorAll("#paper-list .paper")];
    filter.addEventListener("click", (e) => {
      const button = e.target.closest("button");
      if (!button) return;
      for (const b of filter.children) b.setAttribute("aria-pressed", String(b === button));
      const want = button.dataset.filter;
      for (const paper of items) {
        const show = want === "all" || paper.dataset.topic.split(" ").includes(want);
        (paper.closest("li") || paper).hidden = !show;
      }
    });
  }

  document.addEventListener("click", async (e) => {
    const button = e.target.closest(".copy");
    if (!button) return;
    const text = button.parentElement.querySelector(".bibtex").textContent;
    try {
      await navigator.clipboard.writeText(text);
      button.textContent = "Copied";
    } catch (err) {
      const range = document.createRange();
      range.selectNodeContents(button.parentElement.querySelector(".bibtex"));
      getSelection().removeAllRanges();
      getSelection().addRange(range);
      button.textContent = "Selected, press Ctrl+C";
    }
    setTimeout(() => (button.textContent = "Copy BibTeX"), 2400);
  });

  for (const clip of document.querySelectorAll(".clip")) {
    const video = clip.querySelector("video");
    const toggle = clip.querySelector("button");
    let wanted = !reduced.matches;
    const label = () => (toggle.textContent = video.paused ? "Play" : "Pause");
    video.addEventListener("play", label);
    video.addEventListener("pause", label);
    toggle.addEventListener("click", () => {
      wanted = video.paused;
      if (wanted) video.play();
      else video.pause();
    });
    new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting && wanted) video.play().catch(() => {});
        else if (!entry.isIntersecting) video.pause();
      },
      { threshold: 0.35 }
    ).observe(video);
  }

  /* Wide tables and long lines of code scroll sideways on a phone, so the keyboard has to reach them. */
  for (const wide of document.querySelectorAll(".prose :is(table, pre)")) if (wide.scrollWidth > wide.clientWidth) wide.tabIndex = 0;

  const zoomable = document.querySelectorAll("img[data-zoomable]");
  if (zoomable.length && window.HTMLDialogElement) {
    const dialog = document.createElement("dialog");
    dialog.className = "zoom";
    dialog.setAttribute("aria-label", "Enlarged figure");
    dialog.innerHTML = '<button type="button" autofocus>Close</button><img alt="">';
    document.body.append(dialog);
    dialog.addEventListener("click", () => dialog.close());
    for (const img of zoomable) {
      const open = () => {
        const big = dialog.querySelector("img");
        big.src = img.currentSrc || img.src;
        big.alt = img.alt;
        dialog.showModal();
      };
      img.tabIndex = 0;
      img.setAttribute("role", "button");
      img.setAttribute("aria-label", (img.alt || "Figure") + ", enlarge");
      img.addEventListener("click", open);
      img.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          open();
        }
      });
    }
  }
})();
