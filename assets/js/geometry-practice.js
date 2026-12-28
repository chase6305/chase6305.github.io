// Only explicit A/B captures are exported. No URLs, telemetry or persistence.
(() => {
  'use strict';
  const footer = document.querySelector('.export');
  const download = footer.querySelector('a');
  function refresh() {
    const lines = ['从像素到通行间隙 · 实验记录'];
    let count = 0;
    for (const article of document.querySelectorAll('article')) {
      const saved = article.querySelectorAll('[data-slot][data-saved]');
      if (!saved.length) continue;
      lines.push('',article.querySelector('h2').textContent);
      for (const block of saved) {
        lines.push(block.querySelector('h3').textContent, block.querySelector('p').textContent);
        count++;
      }
    }
    download.href = 'data:text/plain;charset=utf-8,' + encodeURIComponent('\ufeff'+lines.join('\n')+'\n');
    footer.querySelector('[role=status]').textContent = '已记录 '+count+' / 8 组结果。';
  }
  for (const article of document.querySelectorAll('article')) {
    const panel = article.querySelector('[data-controls],.path-lab__controls');
    if (!panel || panel.hidden) continue;
    const notes = article.querySelector('.notes');
    const result = article.querySelector('section[aria-labelledby] > [role=status]');
    for (const button of notes.querySelectorAll('[data-record]')) {
      button.addEventListener('click', () => {
        const key = button.dataset.record;
        const lines = [];
        if (panel.hasAttribute('data-controls')) {
          const [u,v,depth] = [...panel.querySelectorAll('input[type=range]')].map(field => field.value);
          lines.push('第 '+u+' 列，第 '+v+' 行，深度 '+depth+' 毫米，'+
            (panel.querySelector('[data-half]').checked ? '行列各加半像素。' : '整数索引。'));
        }
        for (const p of result.querySelectorAll('p')) lines.push(p.innerText);
        const slot = notes.querySelector('[data-slot="'+key+'"]');
        const existed = slot.hasAttribute('data-saved');
        slot.querySelector('p').textContent = lines.join('\n');
        slot.setAttribute('data-saved','');
        notes.querySelector('[role=status]').textContent = (existed ? '已更新 ' : '已记录 ') + key + '。';
        refresh();
      });
    }
    notes.hidden = false;
    footer.hidden = false;
  }
})();
