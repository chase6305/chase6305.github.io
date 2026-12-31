// A share link is a snapshot. Editing the experiment never rewrites the
// reading URL, records history entries or forwards unrelated query fields.
(() => {
  'use strict';

  // A shared value must be a position the slider can actually select. Round
  // the computed stop, never an incoming value (e.g. 0.7223 on a 1 ms scale).
  function onSlider(value, {min, max, step = 1}) {
    if (!/^-?(0|[1-9]\d*)(\.\d+)?$/.test(value) || String(+value) !== value) return false;
    if (+value < min || +value > max || !(step > 0)) return false;
    const precision = x => (String(x).split('.')[1] || '').length;
    const index = Math.round((+value - min) / step);
    const stop = (min + step * index).toFixed(Math.max(precision(min), precision(step)));
    return +stop === +value;
  }

  function readSettings(params, spec) {
    const one = key => {
      const values = params.getAll(key);
      return values.length === 1 ? values[0] : null;
    };
    if (one('lab') !== spec.id) return null;
    const settings = {};
    for (const range of spec.ranges) {
      const value = one(range.name);
      if (!onSlider(value, range)) return null;
      settings[range.name] = value;
    }
    for (const {name, options} of spec.choices || []) {
      const value = one(name);
      if (!options.includes(value)) return null;
      settings[name] = value;
    }
    if (spec.half) {
      settings.half = one('half');
      if (!['0','1'].includes(settings.half)) return null;
    }
    if (spec.cells.length) {
      settings.neighbors = one('neighbors');
      const blocked = one('blocked');
      if (!spec.neighbors.includes(settings.neighbors) || !blocked) return null;
      settings.cells = blocked === 'none' ? [] : blocked.split('-');
      if (settings.cells.length !== new Set(settings.cells).size ||
          settings.cells.some(cell => !spec.cells.includes(cell))) return null;
    }
    return settings;
  }

  function mount(panel) {
    const root = panel.closest('.blog-experiment[id^="try-"]');
    const controls = root?.querySelector('[data-lab-fields], [data-controls], .path-lab__controls');
    const tools = panel.querySelector('[data-share-tools]');
    if (!controls || controls.hidden || !tools.hidden) return;
    const inline = controls.hasAttribute('data-lab-fields');
    const key = input => input.dataset.name || input.name;
    const ranges = [...controls.querySelectorAll('input[type=range]')];
    const radios = [...controls.querySelectorAll('input[type=radio]')];
    const boxes = [...controls.querySelectorAll('input[data-cell]')];
    const choices = [...controls.querySelectorAll('select[name], input[type=checkbox][name]')];
    const half = controls.querySelector('[data-half]');
    const spec = {
      id: root.id.slice(4),
      ranges: ranges.map(input => ({name:key(input), min:+input.min, max:+input.max, step:+input.step || 1})),
      choices: choices.map(input => ({name:input.name,
        options:input.type === 'checkbox' ? ['0','1'] : [...input.options].map(option => option.value)})),
      neighbors: radios.map(input => input.value),
      cells: boxes.map(input => input.dataset.cell),
      half: Boolean(half)
    };
    const button = panel.querySelector('[data-copy-settings]');
    const anchor = panel.querySelector('[data-replay]');
    const status = panel.querySelector('[role=status]');
    const manual = panel.querySelector('label');
    const field = manual.querySelector('input');
    const params = new URLSearchParams(location.search);
    // Several experiments can live on one page. A query for one of them
    // must never reset the other inputs or announce a failure on every card.
    const shared = params.has('lab') && (!inline || location.hash === '#' + root.id);
    const settings = shared && readSettings(params, spec);
    if (inline) {
      const label = document.querySelector('#article-experiments a[href="#' + root.id + '"]')?.textContent;
      if (label) {
        button.setAttribute('aria-label', button.textContent + '，' + label);
        anchor.setAttribute('aria-label', '另页复算，' + label);
      }
    }
    function restore() {
      // Validate the entire snapshot before changing a single control.
      for (const input of ranges) input.value = settings ? settings[key(input)] : input.defaultValue;
      for (const input of choices) {
        if (input.type === 'checkbox') input.checked = settings ? settings[input.name] === '1' : input.defaultChecked;
        else if (settings) input.value = settings[input.name];
        else input.selectedIndex = Math.max(0, [...input.options].findIndex(option => option.defaultSelected));
      }
      if (half) half.checked = settings ? settings.half === '1' : half.defaultChecked;
      for (const radio of radios) radio.checked = settings ? radio.value === settings.neighbors : radio.defaultChecked;
      for (const box of boxes) box.checked = settings ? settings.cells.includes(box.dataset.cell) : box.defaultChecked;
      if (inline && ranges.length) ranges[0].dispatchEvent(new Event('input', {bubbles:true}));
      else controls.dispatchEvent(new Event(inline ? 'change' : 'input', {bubbles:true}));
    }
    if (shared) restore();

    function snapshot() {
      const url = new URL(location.href);
      url.search = '';
      url.hash = root.id;
      url.searchParams.set('lab', spec.id);
      for (const input of ranges) url.searchParams.set(key(input), input.value);
      for (const input of choices) {
        url.searchParams.set(input.name, input.type === 'checkbox' ? String(+input.checked) : input.value);
      }
      if (half) url.searchParams.set('half', half.checked ? '1' : '0');
      if (boxes.length) {
        url.searchParams.set('neighbors', radios.find(radio => radio.checked).value);
        const cells = boxes.filter(box => box.checked).map(box => box.dataset.cell);
        url.searchParams.set('blocked', cells.join('-') || 'none');
      }
      return url.href;
    }

    let pending = false;
    function update() {
      const url = snapshot();
      if (anchor.href === url) return;
      anchor.href = url;
      field.value = url;
      if (document.activeElement !== field) manual.hidden = true;
      status.textContent = pending ? '参数已改变，正在复制上一次的设置。' : '';
    }
    controls.addEventListener('input', update);
    controls.addEventListener('change', update);
    window.addEventListener('pageshow', update);
    // Example buttons change multiple controls in one step, without input.
    controls.addEventListener('click', event => {
      if (event.target.closest('button')) update();
    });
    // The browser reuses this document for a repeated example URL. Reapply
    // its inputs only on explicit activation. Leave scrolling, focus, new
    // tabs and history traversal to the browser.
    if (settings) {
      for (const example of document.querySelectorAll('.content a[href^="?lab="]')) {
        if (example.search !== location.search || example.hash !== '#' + root.id) continue;
        example.addEventListener('click', event => {
          if (event.defaultPrevented || event.button !== 0 || event.shiftKey || event.ctrlKey ||
              event.metaKey || event.altKey || example.target || example.search !== location.search) return;
          restore();
          if (!pending) status.textContent = '已载入链接中的参数。';
        });
      }
    }
    field.addEventListener('focus', () => field.select());
    button.addEventListener('click', async () => {
      if (pending) return;
      const url = anchor.href;
      pending = true;
      button.setAttribute('aria-disabled', 'true');
      status.textContent = '正在复制…';
      let copied = false;
      try {
        await navigator.clipboard.writeText(url);
        copied = true;
      } catch {
        // Let the reader select the URL without disturbing later focus.
      } finally {
        pending = false;
        button.removeAttribute('aria-disabled');
      }
      if (url !== anchor.href) {
        status.textContent = copied ? '已复制先前的设置。请重新复制当前参数。' : '参数已改变，请重新复制。';
      } else if (copied) {
        if (document.activeElement !== field) manual.hidden = true;
        status.textContent = '已复制链接，打开后可复算当前参数。';
      } else {
        manual.hidden = false;
        status.textContent = '未能自动复制，请从下方复制链接。';
      }
    });
    update();
    if (shared) status.textContent = settings ? '已载入链接中的参数。' : '链接参数无效，已恢复默认示例。';
    panel.querySelector('[data-share-static]').hidden = true;
    tools.hidden = false;
  }

  if (typeof module !== 'undefined' && module.exports) module.exports = {readSettings};
  if (typeof document === 'undefined') return;
  // On history traversal the browser can restore its saved Y position before
  // the deferred calculators reveal their controls. Anchoring to the shorter
  // fallback would then add the height of earlier experiments a second time.
  const rootStyle = document.documentElement.style;
  if ('overflowAnchor' in rootStyle && !rootStyle.overflowAnchor &&
      window.performance?.getEntriesByType?.('navigation')[0]?.type === 'back_forward' &&
      document.querySelector('.lab-share--inline')) {
    rootStyle.overflowAnchor = 'none';
    // DOMContentLoaded can precede the first layout of the revealed fields.
    // Do not scroll, change history or reapply this on a later cache hit.
    window.addEventListener('pageshow', () => {
      if (rootStyle.overflowAnchor === 'none') rootStyle.removeProperty('overflow-anchor');
    }, {once: true});
  }
  // Each calculator mounts in its own deferred script. A missing calculator
  // leaves the static example and the explanation of the fallback visible.
  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('.lab-share').forEach(mount);
  });
})();
