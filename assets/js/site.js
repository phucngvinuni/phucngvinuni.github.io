/* Paper filter, BibTeX copy, video clip and image zoom. */
(() => {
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

  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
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
