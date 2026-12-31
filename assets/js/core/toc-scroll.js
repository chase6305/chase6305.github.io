// The desktop contents can be many screens tall. Track the chapter at the
// reading edge, even between headings or after jumping over several at once.
document.addEventListener("DOMContentLoaded", () => {
  const nav = document.querySelector(".hextra-nav-container nav");
  const chaptersIn = list => {
    const chapters = [];
    for (const link of list.querySelectorAll('a[href^="#"]')) {
      const id = decodeURIComponent(link.hash.slice(1));
      const anchor = document.getElementById(id);
      const heading = anchor?.closest("h1, h2, h3, h4, h5, h6");
      if (heading) chapters.push({heading, link});
    }
    return chapters;
  };
  const chapterAtEdge = chapters => {
    if (!chapters.length) return;
    const offset = parseFloat(getComputedStyle(chapters[0].heading).scrollMarginTop) || 0;
    const edge = Math.max((nav?.getBoundingClientRect().bottom || 0) + 8, offset) + 1;

    // The links are in document order. Read only a handful of positions
    // per frame, without caching stale offsets after an answer opens.
    let low = 0, high = chapters.length;
    while (low < high) {
      const mid = (low + high) >>> 1;
      if (chapters[mid].heading.getBoundingClientRect().top <= edge) low = mid + 1;
      else high = mid;
    }
    return chapters[low - 1]?.link;
  };

  // Keep the original, math-aware list in place for fragment navigation and
  // for readers without JS. Build a separate view only when it is requested.
  const opener = nav?.querySelector(".blog-chapters-link");
  const dialog = document.getElementById("blog-chapters");
  const source = document.querySelector(".blog-mobile-toc nav > ul");
  if (opener && source && typeof dialog?.showModal === "function") {
    const panel = dialog.querySelector(".blog-chapters-list");
    const close = () => { if (dialog.open) dialog.close(); };
    let links, openedAt;
    const reveal = (link, opening = false) => {
      const item = link.getBoundingClientRect();
      const box = panel.getBoundingClientRect();
      if (!opening && item.top >= box.top && item.bottom <= box.bottom) return;
      panel.scrollTop += item.top - box.top - Math.max(0, (box.height - item.height) / 2);
    };
    // Rotation and larger text change line breaks even when focus stays put.
    // Respect a reader scrolling through other entries until focus moves again.
    const watchLayout = list => {
      if (typeof ResizeObserver !== "function") return;
      let follow = true;
      panel.addEventListener("wheel", event => {
        if (!event.ctrlKey) follow = false;
      }, {passive: true});
      panel.addEventListener("touchmove", event => {
        if (event.touches.length === 1) follow = false;
      }, {passive: true});
      panel.addEventListener("pointerdown", event => {
        if (event.target === panel && event.pointerType === "mouse") follow = false;
      });
      panel.addEventListener("keydown", event => {
        if (["ArrowDown", "ArrowUp", "PageDown", "PageUp", "Home", "End", " "].includes(event.key)) follow = false;
      });
      panel.addEventListener("focusin", () => { follow = true; });
      const observer = new ResizeObserver(() => {
        const active = document.activeElement;
        if (dialog.open && follow && list.contains(active)) reveal(active);
      });
      observer.observe(panel);
      observer.observe(list);
    };
    opener.addEventListener("click", event => {
      if (event.defaultPrevented || event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      if (dialog.open) return;
      if (!links) {
        const copy = source.cloneNode(true);
        copy.querySelectorAll("[id]").forEach(node => node.removeAttribute("id"));
        panel.append(copy);
        links = chaptersIn(panel);
        watchLayout(copy);
      }
      if (!links.length) return;
      const current = chapterAtEdge(links);
      panel.querySelector("[aria-current]")?.removeAttribute("aria-current");
      current?.setAttribute("aria-current", "location");
      opener.focus({preventScroll: true});
      openedAt = location.href;
      dialog.showModal();
      event.preventDefault();
      const focus = current || links[0].link;
      focus.focus({preventScroll: true});
      reveal(focus, true);
    });
    dialog.querySelector("button").addEventListener("click", close);
    dialog.addEventListener("click", event => { if (event.target === dialog) close(); });
    window.addEventListener("beforeprint", close);
    window.addEventListener("hashchange", () => {
      if (location.href !== openedAt) close();
    });
    const wide = window.matchMedia("(min-width: 1280px)");
    wide.addEventListener("change", () => {
      // A wider window replaces the trigger with the site's desktop index.
      // In the standalone reader the same trigger stays available at any width.
      if (!wide.matches || !dialog.open || opener.getClientRects().length) return;
      close();
      nav.querySelector("a")?.focus({preventScroll: true});
    });
    opener.setAttribute("aria-haspopup", "dialog");
    opener.setAttribute("aria-controls", dialog.id);
  }

  const list = document.querySelector(".hextra-toc .hextra-scrollbar");
  if (!list) return;
  const chapters = chaptersIn(list);
  if (!chapters.length) return;
  let active;
  let scheduled = false;
  let resized = false;
  const update = () => {
    scheduled = false;
    if (!list.clientHeight) return;
    const link = chapterAtEdge(chapters);
    if (active === link && !resized) return;
    resized = false;
    if (active !== link) {
      active?.classList.remove("hextra-toc-active");
      active?.removeAttribute("aria-current");
      active = link;
      active?.classList.add("hextra-toc-active");
      active?.setAttribute("aria-current", "location");
    }

    // Never scroll the document or move a link away from a reader who
    // is using the contents with a pointer or keyboard.
    if (!link || list.matches(":focus-within, :hover")) return;
    const box = list.getBoundingClientRect(), item = link.getBoundingClientRect();
    if (item.top < box.top || item.bottom > box.bottom) {
      const padding = Math.max(0, (box.height - item.height) / 2);
      list.scrollTop += item.top - box.top - padding;
    }
  };
  const schedule = () => {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(update);
  };
  const resize = () => {
    resized = true;
    schedule();
  };
  window.addEventListener("scroll", schedule, {passive: true});
  window.addEventListener("hashchange", schedule);
  window.addEventListener("resize", resize);
  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(resize).observe(list);
    const content = document.querySelector("main#content");
    if (content) new ResizeObserver(schedule).observe(content);
  }
  schedule();
});
