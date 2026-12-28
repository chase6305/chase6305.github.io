// A share link is a snapshot. Editing the experiment never rewrites the
// reading URL, records history entries or forwards unrelated query fields.
(() => {
  'use strict';

  function readSettings(params, spec) {
    const one = key => {
      const values = params.getAll(key);
      return values.length === 1 ? values[0] : null;
    };
    if (one('lab') !== spec.id) return null;
    const settings = {};
    for (const {name, min, max} of spec.ranges) {
      const value = one(name);
      if (!/^(0|[1-9]\d*)$/.test(value) || +value < min || +value > max) return null;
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
    const controls = root?.querySelector('[data-controls], .path-lab__controls');
    const tools = panel.querySelector('[data-share-tools]');
    if (!controls || controls.hidden || !tools.hidden) return;
    const ranges = [...controls.querySelectorAll('input[type=range]')];
    const radios = [...controls.querySelectorAll('input[type=radio]')];
    const boxes = [...controls.querySelectorAll('input[data-cell]')];
    const half = controls.querySelector('[data-half]');
    const spec = {
      id: root.id.slice(4),
      ranges: ranges.map(input => ({name:input.dataset.name, min:+input.min, max:+input.max})),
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
    const shared = params.has('lab');
    const settings = shared && readSettings(params, spec);
    function restore() {
      // Validate the entire snapshot before changing a single control.
      for (const input of ranges) input.value = settings ? settings[input.dataset.name] : input.defaultValue;
      if (half) half.checked = settings ? settings.half === '1' : half.defaultChecked;
      for (const radio of radios) radio.checked = settings ? radio.value === settings.neighbors : radio.defaultChecked;
      for (const box of boxes) box.checked = settings ? settings.cells.includes(box.dataset.cell) : box.defaultChecked;
      controls.dispatchEvent(new Event('input', {bubbles:true}));
    }
    if (shared) restore();

    function snapshot() {
      const url = new URL(location.href);
      url.search = '';
      url.hash = root.id;
      url.searchParams.set('lab', spec.id);
      for (const input of ranges) url.searchParams.set(input.dataset.name, input.value);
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
  // Each calculator mounts in its own deferred script. A missing calculator
  // leaves the static example and the explanation of the fallback visible.
  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('.lab-share').forEach(mount);
  });
})();
