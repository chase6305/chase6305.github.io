(() => {
  'use strict';
  const toggle = document.querySelector('#paper-color');
  if (!toggle) return;
  const html = document.documentElement;
  const labels = ['亮色', '暖色', '暗色'];
  let mode = matchMedia('(prefers-color-scheme: dark)').matches ? 2 : 0;
  function render() {
    html.classList.toggle('warm', mode === 1);
    html.classList.toggle('dark', mode === 2);
    toggle.textContent = labels[mode];
    toggle.setAttribute('aria-label', '切换配色，当前为' + labels[mode]);
  }
  render();
  toggle.addEventListener('click', () => {mode = (mode + 1) % 3; render()});
  toggle.hidden = false;
  const bar = toggle.closest('nav');
  function measure(){
    const h = Math.ceil(bar.getBoundingClientRect().height);
    html.style.setProperty('--hextra-navbar-height', h + 'px');
  }
  if (typeof ResizeObserver === 'function') new ResizeObserver(measure).observe(bar);
  measure();
  const target = () => {
    let id = location.hash.slice(1);
    try { id = decodeURIComponent(id); } catch { return; }
    const el = document.getElementById(id);
    if (!el) return;
    for (let p=el; p; p=p.parentElement) {
      if (p.localName==='details') p.open=true;
    }
  };
  addEventListener('hashchange', target);
  target();
})();

// Embedded data URLs cannot be opened as ordinary tabs. Keep the site's
// image viewer, with a named download for the original in the local copy.
document.addEventListener('DOMContentLoaded', () => {
  const original = document.querySelector('[data-image-viewer-original]');
  if (!original) return;
  const links = [...document.querySelectorAll('.post-image-link[download]')];
  for (const link of links) {
    if (link.hasAttribute('aria-haspopup')) {
      link.setAttribute('aria-label', '放大查看，' + link.querySelector('img').alt);
    }
  }
  original.removeAttribute('target');
  new MutationObserver(() => {
    const source = links.find(link => link.href === original.href);
    if (!source) return;
    original.download = source.download;
    original.textContent = '下载原图';
  }).observe(original, {attributes: true, attributeFilter: ['href']});
}, {once: true});
