// Native details works without JS; close the mobile TOC after choosing a chapter.
document.addEventListener("DOMContentLoaded", () => {
  const tables = document.querySelectorAll(".content table");
  const formulas = [...document.querySelectorAll('.content .katex-display, .content mjx-container[display="true"]')];
  const hints = new Map();
  const updateOverflow = () => {
    // Measure the whole page before inserting hints or changing attributes.
    // Interleaving these phases forces repeated layouts on formula-heavy pages.
    const tableMeasurements = [...tables].map(table => ({
      table, overflowing: table.scrollWidth > table.clientWidth
    }));
    const formulaMeasurements = formulas.map(formula => {
      const width = formula.clientWidth;
      return {formula, overflowing: width > 0 && formula.scrollWidth > width + 1};
    });
    tableMeasurements.forEach(({table, overflowing}) => {
      if (overflowing && table.tabIndex !== 0) table.setAttribute("tabindex", "0");
      else if (!overflowing && table.hasAttribute("tabindex") && document.activeElement !== table) table.removeAttribute("tabindex");
    });
    formulaMeasurements.forEach(({formula, overflowing}, index) => {
      let hint = hints.get(formula);
      if (overflowing && !hint) {
        hint = document.createElement("span");
        hint.className = "blog-math-scroll-hint";
        hint.id = "blog-math-scroll-hint-" + index;
        hint.textContent = "左右滚动查看完整公式；键盘可用 Tab 聚焦后按方向键。";
        formula.before(hint);
        hints.set(formula, hint);
      }
      if (hint && hint.hidden !== !overflowing) hint.hidden = !overflowing;
      if (overflowing) {
        formula.setAttribute("tabindex", "0");
        formula.setAttribute("role", "region");
        formula.setAttribute("aria-label", `第 ${index + 1} 个可横向滚动的公式`);
        formula.setAttribute("aria-describedby", hint.id);
      } else {
        if (document.activeElement !== formula) formula.removeAttribute("tabindex");
        ["role", "aria-label", "aria-describedby"].forEach(name => formula.removeAttribute(name));
      }
    });
  };
  let resizeFrame;
  const scheduleUpdate = () => {
    cancelAnimationFrame(resizeFrame);
    resizeFrame = requestAnimationFrame(updateOverflow);
  };
  // Reflow must not blur a region the reader is using. Drop its temporary
  // keyboard entry only after focus has moved elsewhere.
  [...tables, ...formulas].forEach(element => element.addEventListener("blur", scheduleUpdate));
  updateOverflow();
  window.addEventListener("resize", scheduleUpdate);
  // Font loading and opening a collapsed section may change formula width.
  document.fonts?.ready.then(scheduleUpdate);
  document.addEventListener("toggle", scheduleUpdate, true);
  if (typeof ResizeObserver !== "undefined") {
    const observer = new ResizeObserver(scheduleUpdate);
    [...formulas, ...tables].forEach(element => observer.observe(element));
  }

  // Include supplemental explanations and answers in PDF/paper output, then
  // restore exactly the sections the reader had left closed on screen.
  const details = [...document.querySelectorAll('.content details:not(.blog-mobile-toc)')];
  const printQuery = window.matchMedia('print');
  let printing = false;
  let closedBeforePrint = [];
  let printScroll = null;
  let printScrollFrame = 0;
  const cancelPrintScroll = () => {
    printScroll = null;
    cancelAnimationFrame(printScrollFrame);
    printScrollFrame = 0;
  };
  const preparePrint = () => {
    if (printing) return;
    printing = true;
    cancelAnimationFrame(printScrollFrame);
    // A native print layout can clamp mobile scroll offsets. Retain the screen
    // position before switching into the paper layout.
    const record = printScroll || {
      x: scrollX, y: scrollY, width: innerWidth, url: location.href,
      fontSize: getComputedStyle(document.documentElement).fontSize
    };
    record.focusArmed = false;
    printScroll = record;
    queueMicrotask(() => { if (printScroll === record) record.focusArmed = true; });
    closedBeforePrint = details.filter(section => !section.open);
    closedBeforePrint.forEach(section => { section.open = true; });
  };
  const restorePrint = () => {
    if (!printing || printQuery.matches) return;
    closedBeforePrint.forEach(section => { section.open = false; });
    closedBeforePrint = [];
    printing = false;
    const record = printScroll;
    if (!record) return;
    record.focusArmed = false;
    // Capture synchronous overlay restoration after all print listeners finish,
    // then cancel if a later task deliberately focuses another reading target.
    queueMicrotask(() => {
      if (printScroll !== record) return;
      record.focus = document.activeElement;
      record.focusArmed = true;
    });
    // Let screen CSS, disclosures and the other overlays finish restoring.
    printScrollFrame = requestAnimationFrame(() => {
      if (printScroll !== record) return;
      printScrollFrame = requestAnimationFrame(() => {
        if (printScroll !== record) return;
        printScroll = null;
        printScrollFrame = 0;
        if (innerWidth === record.width && location.href === record.url
          && getComputedStyle(document.documentElement).fontSize === record.fontSize
          && (document.activeElement === record.focus || document.activeElement === document.body)) {
          window.scrollTo({left: record.x, top: record.y, behavior: 'instant'});
        }
      });
    });
  };
  window.addEventListener('beforeprint', preparePrint);
  window.addEventListener('afterprint', restorePrint);
  printQuery.addEventListener('change', event => {
    if (event.matches) preparePrint();
    else restorePrint();
  });
  // A reader action after printing takes precedence over the saved position.
  for (const type of ['keydown', 'pointerdown', 'wheel', 'touchstart']) {
    document.addEventListener(type, cancelPrintScroll, {capture: true, passive: true});
  }
  document.addEventListener('focusin', event => {
    if (printScroll?.focusArmed && event.target !== document.body
      && (!printing || printQuery.matches)) cancelPrintScroll();
  });

  const questions = details.filter(section => section.classList.contains("blog-question"));
  const reviewVisits = new WeakMap();
  if (questions.length) {
    // Enhance only the self-test. Other examples and the mobile contents
    // keep their own disclosure state, even when the reader opens all answers.
    const tools = document.createElement("div");
    tools.className = "blog-review-tools";
    const count = document.createElement("span");
    const button = document.createElement("button");
    button.type = "button";
    const updateAnswers = () => {
      if (printing) return;
      const opened = questions.filter(item => item.open).length;
      const label = opened === questions.length ? "收起全部答案" : "展开全部答案";
      if (button.textContent !== label) button.textContent = label;
      const status = `已展开 ${opened} / ${questions.length} 题`;
      if (count.textContent !== status) count.textContent = status;
    };
    button.addEventListener("click", () => {
      const open = questions.some(item => !item.open);
      questions.forEach(item => { item.open = open; });
      updateAnswers();
    });
    questions.forEach(item => item.addEventListener("toggle", updateAnswers));
    updateAnswers();
    tools.append(count, button);
    const first = questions[0];
    const group = first.previousElementSibling;
    (group?.matches("h3") ? group : first).before(tools);
  }

  // Back to a fragment normally lands at the start of a long list of
  // questions or downloads. Remember the precise link on its existing
  // entry without changing the URL, history state or native fallback.
  if (questions.length || document.querySelector(".blog-file")) {
    window.addEventListener("hashchange", event => {
      const entry = window.navigation?.currentEntry;
      const point = entry && reviewVisits.get(entry);
      if (!point || event.oldURL !== point.chapter || event.newURL !== location.href
          || !point.link.isConnected || point.link.closest("details:not([open])") || printing) return;
      const focused = document.activeElement;
      const target = document.querySelector(":target");
      if (focused !== document.body && focused !== point.heading && focused !== point.link
          && !focused.contains(target)) return;
      point.link.focus({preventScroll: true});
      if (document.activeElement !== point.link) return;
      const rect = point.link.getBoundingClientRect();
      const nav = document.querySelector(".hextra-nav-container nav");
      const top = nav?.getBoundingClientRect().bottom || 0;
      if (point.top >= top && point.top + rect.height <= innerHeight) {
        window.scrollBy({top: rect.top - point.top, behavior: "instant"});
      } else {
        point.link.scrollIntoView({block: "center", behavior: "instant"});
      }
    });
  }
  const toc = document.querySelector(".blog-mobile-toc");
  const followChapter = event => {
    if (event.defaultPrevented || event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    const link = event.target.closest("a[href^='#']");
    if (!link) return;
    const anchor = document.getElementById(decodeURIComponent(link.hash.slice(1)));
    if (!anchor) return;
    const target = anchor.closest("h1, h2, h3, h4, h5, h6") || anchor;
    event.preventDefault();
    if (toc?.contains(link)) toc.open = false;
    const entry = window.navigation?.currentEntry;
    if (entry && link.closest(".blog-question, .blog-file") && location.hash !== link.hash) {
      reviewVisits.set(entry, {
        link, heading: target, chapter: link.href, top: link.getBoundingClientRect().top
      });
    }
    // Location.hash retains native fragment history and hashchange semantics.
    // Closing details, focusing and scrolling are synchronous: a later input
    // cannot be overridden by a queued chapter callback.
    window.location.hash = link.hash;
    target.setAttribute("tabindex", "-1");
    target.focus({preventScroll: true});
    target.scrollIntoView({block: "start"});
  };
  toc?.addEventListener("click", followChapter);
  if (toc) document.querySelector(".hextra-toc")?.addEventListener("click", followChapter);
  document.querySelectorAll(".blog-reading-guide, .blog-question").forEach(section => {
    section.addEventListener("click", followChapter);
  });
});
