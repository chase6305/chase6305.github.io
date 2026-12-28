// The desktop contents can be many screens tall. Track the chapter at the
// reading edge, even between headings or after jumping over several at once.
document.addEventListener("DOMContentLoaded", () => {
  const list = document.querySelector(".hextra-toc .hextra-scrollbar");
  if (!list) return;
  const chapters = [];
  for (const link of list.querySelectorAll('a[href^="#"]')) {
    const id = decodeURIComponent(link.hash.slice(1));
    const anchor = document.getElementById(id);
    const heading = anchor?.closest("h1, h2, h3, h4, h5, h6");
    if (heading) chapters.push({heading, link});
  }
  if (!chapters.length) return;

  const nav = document.querySelector(".hextra-nav-container nav");
  let active;
  let scheduled = false;
  let resized = false;
  const update = () => {
    scheduled = false;
    if (!list.clientHeight) return;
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
    const link = chapters[low - 1]?.link;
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
