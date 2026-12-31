// Progressive enhancement: native Hugo cards and pagination remain the fallback.
(() => {
  const sorts = new Set(["newest", "oldest", "shortest"]);
  const fileTypes = new Map([
    ["zip", [".zip"]],
    ["code", [".py", ".cpp"]],
    ["python", [".py"]],
    ["cpp", [".cpp"]],
    ["text", [".txt"]],
    ["data", [".json", ".csv", ".yaml", ".urdf", ".ui"]]
  ]);
  const normalize = value => String(value).normalize("NFKC").toLocaleLowerCase("en").trim();
  const localPath = value => typeof value === "string" && value.startsWith("/") && !value.startsWith("//");
  // Resolve tag references once, before enhancing the native list. Never infer
  // a URL from its visible name (case, punctuation and site prefixes matter).
  const unpackArticles = ({articles, tags}) => {
    if (!Array.isArray(articles) || !Array.isArray(tags) ||
        tags.some(tag => !tag || typeof tag.name !== "string" || !tag.name || !localPath(tag.url)) ||
        new Set(tags.map(tag => tag.url)).size !== tags.length) {
      throw new TypeError("Invalid article tag catalog");
    }
    return articles.map(article => {
      if (!Array.isArray(article.tags) || article.tags.some(id =>
          !Number.isInteger(id) || id < 0 || id >= tags.length)) {
        throw new TypeError("Invalid article tag reference");
      }
      return {...article, tags: article.tags.map(id => tags[id])};
    });
  };
  const readState = (search, topics) => {
    const params = new URLSearchParams(search);
    const material = params.get("material");
    return {
      q: (params.get("q") || "").trim().slice(0, 120),
      topic: topics.has(params.get("topic")) ? params.get("topic") : "",
      material: material === "files" || material === "lab" || fileTypes.has(material) ? material : "",
      sort: sorts.has(params.get("sort")) ? params.get("sort") : "newest"
    };
  };
  const selectRows = (articles, state) => {
    const words = normalize(state.q).split(/\s+/).filter(Boolean);
    const formats = fileTypes.get(state.material);
    const listFiles = state.material === "files" || Boolean(formats);
    const rows = [];
    for (const article of articles) {
      if (state.topic && article.topic !== state.topic) continue;
      const activities = article.labs || [];
      if (state.material === "lab" && !activities.length) continue;
      const haystack = normalize([article.title, article.summary, article.caseTitle, article.category,
        article.topicTitle, ...article.tags.map(tag => tag.name)].join(" "));
      // Terms outside article metadata can identify one experiment and one
      // file. Never assemble a match from unrelated questions or file names.
      const remaining = words.filter(word => !haystack.includes(word));
      const candidates = (article.files || []).filter(name =>
        !formats || formats.some(ext => normalize(name).endsWith(ext)));
      if (listFiles && !candidates.length) continue;
      const byName = new Set(), byLab = new Set();
      const matchFiles = terms => {
        const names = candidates.filter(name => {
          const key = normalize(name);
          return terms.every(term => key.includes(term));
        });
        names.forEach(name => byName.add(name));
        return names.length > 0;
      };
      if (remaining.length) matchFiles(remaining);
      for (const lab of activities) {
        const description = normalize(lab.label + " " + lab.question);
        if (!remaining.length) {
          if (words.length && words.every(word => description.includes(word))) byLab.add(lab);
          continue;
        }
        const rest = remaining.filter(term => !description.includes(term));
        if (rest.length < remaining.length && (!rest.length || matchFiles(rest))) byLab.add(lab);
      }
      if (remaining.length && !byLab.size && !byName.size) continue;
      const labs = state.material === "lab" && !byLab.size ? activities
        : activities.filter(lab => byLab.has(lab));
      const files = listFiles && !byName.size ? candidates
        : candidates.filter(name => byName.has(name) || words.includes(normalize(name)));
      rows.push({article, files, labs});
    }
    return rows.sort(({article:a}, {article:b}) => {
      if (state.sort === "shortest" && a.minutes !== b.minutes) return a.minutes - b.minutes;
      const dates = a.date.localeCompare(b.date);
      if (dates) return state.sort === "oldest" ? dates : -dates;
      return a.url.localeCompare(b.url, "en");
    });
  };
  if (typeof module !== "undefined" && module.exports) {
    const selectArticles = (articles, state) => selectRows(articles, state).map(row => row.article);
    module.exports = {normalize, readState, selectArticles, selectRows, unpackArticles};
  }
  if (typeof document === "undefined") return;

  document.addEventListener("DOMContentLoaded", () => {
    const root = document.querySelector("[data-blog-index]");
    if (!root) return;
    const form = root.querySelector("[data-blog-filter]");
    const original = root.querySelector("[data-blog-original-list]");
    const pager = root.querySelector("[data-blog-original-pager]");
    const results = root.querySelector("#blog-filter-results");
    const empty = root.querySelector("[data-blog-empty]");
    const status = root.querySelector("[data-blog-filter-status]");
    const query = form.querySelector("[name=q]");
    const topic = form.querySelector("[name=topic]");
    const material = form.querySelector("[name=material]");
    const sort = form.querySelector("[name=sort]");
    const reset = form.querySelector("[data-blog-reset]");
    const defaultStatus = status.textContent;
    const topics = new Map(Array.from(topic.options, option => [option.value, option.text]));
    let articles;
    try {
      articles = unpackArticles(JSON.parse(root.querySelector("#blog-filter-data").textContent));
      if (!articles.every(article =>
        localPath(article.url) && typeof article.title === "string" &&
        typeof article.summary === "string" && typeof article.date === "string" &&
        (article.caseTitle === undefined || typeof article.caseTitle === "string") &&
        (article.lab === "" ? article.labs === undefined :
          localPath(article.lab) && Array.isArray(article.labs) && article.labs.length > 0 &&
          article.labs.every(lab => typeof lab.label === "string" && typeof lab.question === "string" &&
            (localPath(lab.jump) || /^#try-[a-z0-9-]+$/.test(lab.jump)))) &&
        Array.isArray(article.files) && article.files.every(name => typeof name === "string" && name.length) &&
        typeof article.minutes === "number")) return;
      for (const article of articles) article.topicTitle = topics.get(article.topic);
    } catch {
      return; // Keep the server-rendered list usable if data cannot be read.
    }

    const element = (tag, className, text) => {
      const node = document.createElement(tag);
      if (className) node.className = className;
      if (text !== undefined) node.textContent = text;
      return node;
    };
    const link = (href, text, className) => {
      const node = element("a", className, text);
      node.href = href;
      return node;
    };
    const card = ({article, files, labs}) => {
      const node = element("article", "blog-card");
      node.lang = article.lang || "zh-CN";
      const meta = element("div", "blog-card__meta");
      const date = element("time", "", article.date);
      date.dateTime = article.date;
      meta.append(date);
      if (article.category) meta.append(element("span", "", article.category));
      meta.append(element("span", "", "约 " + article.minutes + " 分钟"));
      if (article.draft) meta.append(element("span", "blog-draft-label", "草稿预览"));
      const heading = element("h2");
      heading.append(link(article.url, article.title));
      const footer = element("div", "blog-card__footer");
      const tags = element("div", "blog-card__tags");
      article.tags.forEach(tag => tags.append(link(tag.url, "#" + tag.name)));
      const actions = element("div", "blog-card__actions");
      if (article.lab && !labs.length) {
        const experiment = link(article.lab, "交互实验", "blog-card__lab");
        experiment.setAttribute("aria-label", "交互实验 · " + article.title);
        actions.append(experiment);
      }
      if (article.files.length) {
        const label = "随文文件 (" + article.files.length + ")";
        const all = link(article.url + "#article-files", label, "blog-card__files");
        all.setAttribute("aria-label", label + " · " + article.title);
        actions.append(all);
      }
      const more = link(article.url, "阅读全文 →", "blog-card__read");
      more.setAttribute("aria-label", "阅读全文 · " + article.title);
      actions.append(more);
      footer.append(tags, actions);
      node.append(meta, heading, element("p", "", article.summary));
      if (article.caseTitle) {
        const example = element("div", "blog-card__case");
        example.append(element("span", "", "案例"), link(article.url + "#worked-case", article.caseTitle));
        node.append(example);
      }
      if (labs.length) {
        const list = element("ul", "blog-card__experiments");
        list.setAttribute("aria-label", "交互实验");
        for (const lab of labs) {
          const item = element("li");
          const jump = lab.jump.startsWith("#") ? article.url + lab.jump : lab.jump;
          const experiment = link(jump, undefined, "blog-card__experiment");
          experiment.append(element("span", "", "实验 · " + lab.label),
            element("strong", "", lab.question));
          item.append(experiment);
          list.append(item);
        }
        heading.after(list);
      }
      if (files.length) {
        const list = element("ul", "blog-card__matches");
        list.setAttribute("aria-label", "匹配的随文文件");
        for (const name of files) {
          const item = element("li");
          const file = link(article.url + "#article-file-" + encodeURIComponent(name));
          const label = element("span");
          // Offer breaks between words and before the extension. A wbr
          // leaves the filename intact for selection, copying and lookup.
          const ext = name.lastIndexOf(".");
          for (const word of name.slice(0, ext).match(/[^_]+_?|_/g) || []) {
            label.append(word, element("wbr"));
          }
          label.append(name.slice(ext));
          file.append(label);
          file.setAttribute("aria-label", name + " · 查看下载项 · " + article.title);
          item.append(file);
          list.append(item);
        }
        node.append(list);
      }
      node.append(footer);
      return node;
    };

    let timer, renderedState;
    let composing = false;
    const apply = (updateURL = true) => {
      clearTimeout(timer);
      const state = {q: query.value.trim().slice(0, 120), topic: topic.value, material: material.value, sort: sort.value};
      // A back/forward cache hit brings the original links and their tab
      // position back. Replacing those nodes would discard the reader's focus.
      if (!updateURL && renderedState &&
          Object.keys(state).every(key => state[key] === renderedState[key])) return;
      const active = Boolean(state.q || state.topic || state.material || state.sort !== "newest");
      // Build before hiding the fallback, so a rendering failure cannot blank it.
      const matches = active ? selectRows(articles, state) : [];
      const fragment = document.createDocumentFragment();
      matches.forEach(row => fragment.append(card(row)));
      results.replaceChildren(fragment);
      original.hidden = active;
      if (pager) pager.hidden = active;
      results.hidden = !active || !matches.length;
      empty.hidden = !active || matches.length > 0;
      // Narrow native selects can clip a long topic. Keep the complete
      // selection available alongside the result count.
      const labels = [topic, material, sort].filter(field => field.value && field.value !== "newest")
        .map(field => field.selectedOptions[0].text);
      const count = matches.reduce((sum, row) => sum + row.files.length, 0);
      const labs = matches.reduce((sum, row) => sum + row.labs.length, 0);
      status.textContent = active
        ? [...labels, "找到 " + matches.length + " / " + articles.length + " 篇文章" +
          (labs ? "，含 " + labs + " 个实验" : "") +
          (count ? "，列出 " + count + " 个文件" : "") + "。"].join(" · ")
        : defaultStatus;
      reset.disabled = !active;
      renderedState = state;
      if (updateURL) {
        const url = new URL(location.href);
        for (const name of ["q", "topic", "material", "sort"]) {
          const value = state[name];
          if (value && !(name === "sort" && value === "newest")) url.searchParams.set(name, value);
          else url.searchParams.delete(name);
        }
        try {
          if (url.href !== location.href) history.replaceState(history.state, "", url);
        } catch {
          // Restricted history APIs must not disable local filtering.
        }
      }
    };
    const restore = () => {
      const state = readState(location.search, topics);
      query.value = state.q;
      topic.value = state.topic;
      material.value = state.material;
      sort.value = state.sort;
      apply(false);
    };
    form.addEventListener("submit", event => { event.preventDefault(); if (!composing) apply(); });
    query.addEventListener("compositionstart", () => {
      composing = true;
      clearTimeout(timer);
    });
    query.addEventListener("input", event => {
      clearTimeout(timer);
      if (!event.isComposing && !composing) timer = setTimeout(apply, 180);
    });
    query.addEventListener("compositionend", () => {
      composing = false;
      clearTimeout(timer);
      timer = setTimeout(apply, 180);
    });
    topic.addEventListener("change", () => apply());
    material.addEventListener("change", () => apply());
    sort.addEventListener("change", () => apply());
    reset.addEventListener("click", () => {
      query.value = "";
      topic.value = "";
      material.value = "";
      sort.value = "newest";
      apply();
      query.focus();
    });
    window.addEventListener("popstate", restore);
    window.addEventListener("pageshow", event => { if (event.persisted) restore(); });
    restore();
    form.hidden = false;
  });
})();
