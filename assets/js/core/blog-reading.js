// Native details works without JS; close the mobile TOC after choosing a chapter.
document.addEventListener("DOMContentLoaded", () => {
  const tables = document.querySelectorAll(".content table");
  const formulas = [...document.querySelectorAll('.content .katex-display, .content mjx-container[display="true"]')];
  const tableHints = new Map();
  let tableHelp;
  const showDirection = (hint, offset, end) => {
    const direction = offset < 0.5 ? "right" : offset >= end - 0.5 ? "left" : "both";
    if (hint.dataset.direction !== direction) hint.dataset.direction = direction;
  };
  const trackScroll = (element, hint) => {
    element.addEventListener("scroll", () => {
      if (!hint.hidden) showDirection(hint, element.scrollLeft, element.scrollWidth - element.clientWidth);
    }, {passive: true});
  };
  const describe = (element, id, active) => {
    // Leave captions, labels and author-provided descriptions intact.
    const ids = (element.getAttribute("aria-describedby") || "").split(/\s+/).filter(Boolean);
    if (ids.includes(id) === active) return;
    const next = active ? [...ids, id] : ids.filter(token => token !== id);
    if (next.length) element.setAttribute("aria-describedby", next.join(" "));
    else element.removeAttribute("aria-describedby");
  };
  const updateTabStop = (element, active) => {
    if (active && element.tabIndex !== 0) element.setAttribute("tabindex", "0");
    if (!active && element.hasAttribute("tabindex") && document.activeElement !== element) {
      element.removeAttribute("tabindex");
    }
  };
  const updateTable = ({element: table, offset, end}) => {
    const wide = end > 0;
    updateTabStop(table, wide);
    let hint = tableHints.get(table);
    if (!hint && !wide) return;
    if (!hint) {
      if (!tableHelp) {
        tableHelp = document.createElement("span");
        tableHelp.id = "blog-table-scroll-help";
        tableHelp.hidden = true;
        tableHelp.textContent = "表格可以左右滚动。使用键盘时，按左右方向键查看其他列。";
        document.body.append(tableHelp);
      }
      hint = document.createElement("span");
      hint.className = "blog-table-scroll-hint";
      hint.setAttribute("aria-hidden", "true");
      hint.textContent = "左右滚动看全表";
      table.before(hint);
      tableHints.set(table, hint);
      trackScroll(table, hint);
    }
    if (hint.hidden === wide) hint.hidden = !wide;
    if (wide) showDirection(hint, offset, end);
    describe(table, tableHelp.id, wide);
  };
  const formulaHints = new Map();
  const focusVisible = window.CSS?.supports?.("selector(:focus-visible)");
  const updateFormula = ({element: formula, offset, end}, index) => {
    const wide = end > 1;
    updateTabStop(formula, wide);
    let entry = formulaHints.get(formula);
    if (!wide && !entry) return;
    if (!entry) {
      const hint = document.createElement("span");
      hint.className = "blog-math-scroll-hint";
      hint.id = "blog-math-scroll-hint-" + index;
      // One short line for reading, with a key hint when reached by Tab.
      // Keep the accessible description stable while focus and arrows move.
      const action = document.createElement("span");
      action.setAttribute("aria-hidden", "true");
      const labelAction = () => {
        action.textContent = focusVisible && formula.matches(":focus-visible") ? "按左右键看公式" : "左右滚动看公式";
      };
      labelAction();
      formula.addEventListener("focus", labelAction);
      formula.addEventListener("blur", labelAction);
      const instruction = document.createElement("span");
      instruction.className = "blog-math-scroll-keys";
      instruction.textContent = "公式可以左右滚动。按 Tab 键聚焦后，可用左右方向键查看完整公式。";
      hint.append(action, instruction);
      formula.before(hint);
      entry = {hint, added: new Map()};
      formulaHints.set(formula, entry);
      trackScroll(formula, hint);
    }
    const {hint, added} = entry;
    if (hint.hidden === wide) hint.hidden = !wide;
    describe(formula, hint.id, wide);
    if (wide) {
      showDirection(hint, offset, end);
      if (!formula.hasAttribute("role")) added.set("role", "region");
      if (!formula.hasAttribute("aria-label") && !formula.hasAttribute("aria-labelledby")) {
        added.set("aria-label", `第 ${index + 1} 个可横向滚动的公式`);
      }
      for (const [key, value] of added) {
        if (!formula.hasAttribute(key)) formula.setAttribute(key, value);
      }
    } else {
      for (const [key, value] of added) {
        if (formula.getAttribute(key) === value) formula.removeAttribute(key);
      }
      added.clear();
    }
  };
  const measure = element => {
    const width = element.clientWidth;
    return {element, offset: element.scrollLeft, end: width ? element.scrollWidth - width : 0};
  };
  const updateOverflow = () => {
    // Measure the whole page before inserting hints or changing attributes.
    // Interleaving these phases forces repeated layouts on formula-heavy pages.
    const tableMeasurements = [...tables].map(measure);
    const formulaMeasurements = formulas.map(measure);
    tableMeasurements.forEach(updateTable);
    formulaMeasurements.forEach(updateFormula);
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
  // restore the reader's disclosure state without hiding a new keyboard target.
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
    const active = document.activeElement;
    closedBeforePrint.forEach(section => {
      // A link focused while printing needs its ancestors open on screen.
      // The summary itself remains reachable in a closed disclosure.
      if (active && active !== section && section.contains(active)
        && !section.querySelector(':scope > summary')?.contains(active)) {
        cancelPrintScroll();
        return;
      }
      section.open = false;
    });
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

  // After Back, browsers may restore the right pixels but resume Tab at
  // the last destination. Associate a reading link with its source entry.
  // No history state or URL changes are needed to remember the position.
  const visits = new WeakMap();
  const remember = (link, heading) => {
    const entry = window.navigation?.currentEntry;
    if (!entry || !link.hash || location.hash === link.hash || printing) return;
    visits.set(entry, {link, heading, chapter: link.href, top: link.getBoundingClientRect().top});
  };
  const localLink = event => {
    if (event.defaultPrevented || event.button !== 0 || event.ctrlKey || event.metaKey ||
        event.shiftKey || event.altKey) return;
    return event.target.closest("a[href^='#']:not([download],[target])");
  };
  const fragmentTarget = link => {
    const id = link.hash.slice(1);
    if (!id) return null;
    try {
      return document.getElementById(decodeURIComponent(id));
    } catch {
      return null;
    }
  };
  const article = document.querySelector("main#content");
  if (article && window.navigation) {
    // Ordinary prose links keep native scrolling, fragment revelation and
    // focus. Enhanced chapter links have already consumed their click.
    article.addEventListener("click", event => {
      const link = localLink(event);
      if (!link || !link.closest(".content") || link.closest(".blog-mobile-toc, .subheading-anchor, dialog")) return;
      const target = fragmentTarget(link);
      if (target) remember(link, target);
    });
    window.addEventListener("hashchange", event => {
      const entry = window.navigation?.currentEntry;
      const point = entry && visits.get(entry);
      if (!point || event.oldURL !== point.chapter || event.newURL !== location.href
          || !point.link.isConnected || point.link.closest("details:not([open])") || printing) return;
      const focused = document.activeElement;
      const target = document.querySelector(":target");
      if (focused !== document.body && focused !== point.heading && focused !== point.link
          && !focused.contains(target)) return;
      point.link.focus({preventScroll: true});
      if (document.activeElement !== point.link) return;
      const rect = point.link.getBoundingClientRect();
      const nav = document.querySelector(".hextra-nav-container nav, .offline-head");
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
    const link = localLink(event);
    if (!link) return;
    const anchor = fragmentTarget(link);
    if (!anchor) return;
    const target = anchor.closest("h1, h2, h3, h4, h5, h6") || anchor;
    event.preventDefault();
    if (toc?.contains(link)) toc.open = false;
    link.closest("#blog-chapters[open]")?.close();
    if (link.closest(".blog-reading-guide, .blog-question, .blog-file")) remember(link, target);
    // A resize, text zoom or disclosure can change which tables need hints
    // before ResizeObserver runs. Account for their height now. A later
    // scroll correction could override the next keyboard or wheel action.
    updateOverflow();
    // Location.hash retains native fragment history and hashchange semantics.
    // Closing details, focusing and scrolling are synchronous: a later input
    // cannot be overridden by a queued chapter callback.
    window.location.hash = link.hash;
    target.setAttribute("tabindex", "-1");
    target.focus({preventScroll: true});
    target.scrollIntoView({block: "start"});
  };
  toc?.addEventListener("click", followChapter);
  document.getElementById("blog-chapters")?.addEventListener("click", followChapter);
  if (toc) document.querySelector(".hextra-toc")?.addEventListener("click", followChapter);
  document.querySelectorAll(".blog-reading-guide, .blog-question").forEach(section => {
    section.addEventListener("click", followChapter);
  });
});
