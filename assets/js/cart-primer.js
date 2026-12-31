// The same two activities run in the web lesson and the extracted HTML.
(() => {
  'use strict';

  // A gain step of 0.005 can produce a loss of 0.0000000028125.
  const fmt = n => n.toFixed(13).replace(/0+$/, '').replace(/\.$/, '');
  function travel(dx) {
    if (Math.abs(dx) < 1e-12) return '没有移动';
    return (dx > 0 ? '向前走 ' : '往回走 ') + fmt(Math.abs(dx)) + ' 米';
  }

  function finishLine(positions) {
    const names = ['甲', '乙', '丙'];
    const errors = positions.map(x => Math.abs(3 - x));
    const farthest = names[positions.indexOf(Math.max(...positions))];
    const gap = Math.min(...errors);
    const closest = names.filter((_, i) => Math.abs(errors[i] - gap) < 1e-10).join('和');
    if (positions.every(x => x === positions[0])) return '三车并排，离目标一样远。';
    if (!gap) return farthest + '跑得最远，' + (closest === farthest ? '也' : closest) + '正好到线。';
    return farthest + '跑得最远，' + (closest === farthest ? '也' : closest) + '离目标最近。';
  }

  function run(speed) {
    const left = 3 - speed;
    const half = left / 2;
    const hold = speed * 2;
    const reset = speed + 1;
    const sensor = speed + half;
    const shifts = [hold, reset, sensor].map(x => fmt(Math.abs(x - 2) * 100));
    const change = speed > 1 ? '多走' : '少走';
    return {
      speed, hold, reset, sensor, left, half, finish:finishLine([hold, reset, sensor]),
      'speed-change': speed === 1 ? '三辆车都在 2 米处。' :
        '和原来比，' + ['甲','乙','丙'].map((car,i) =>
          car + change + ' ' + shifts[i] + ' 厘米').join('，') + '。'
    };
  }

  // In centimetres, the smallest gain tick (1/200) needs four decimals.
  function shift(metres, previous = 0) {
    const cm = +Math.abs(100 * metres).toFixed(4);
    if (!cm) return '终点不变';
    const prefix = previous * metres > 0 ? '再' : '';
    return prefix + (metres > 0 ? '前移 ' : '后移 ') + cm + ' 厘米';
  }

  function feedback(gain) {
    const first = 3 * gain;
    const second = (3 - first) * gain;
    const end = first + second;
    // Keep the first move, but use the old rule for the second move.
    const intermediate = first + (3 - first) / 2;
    const early = intermediate - 2.25;
    const error = Math.abs(3 - end);
    const delta = 100 * (end - 2.25);
    return {
      gain, first:travel(first), second:travel(second), end, error, loss:error**2 / 2,
      intermediate, final:end, early:shift(early), late:shift(end - intermediate, early),
      'gain-change': Math.abs(delta) < 1e-10 ? '这就是每秒走一半的结果。' :
        '比起走一半，终点' + (delta > 0 ? '前' : '后') +
        '移了 ' + fmt(Math.abs(delta)) + ' 厘米。'
    };
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {run, feedback};
    return;
  }

  // Long decimals may wrap on a large-text phone. Break only between
  // triplets, leaving at least three digits at the end. No copyable spaces.
  function showLoss(node, text) {
    if (node.textContent === text) return;
    const digits = text.split('.');
    node.replaceChildren();
    if (digits.length === 1) {
      node.textContent = text;
      return;
    }
    const groups = digits[1].match(/.{3}(?=.{3})|.+/g);
    node.append(digits[0] + '.' + groups[0]);
    for (const group of groups.slice(1)) node.append(document.createElement('wbr'), group);
  }

  function mount(box) {
    const input = box.querySelector('input');
    if (input?.type !== 'range') return;
    const buttons = box.querySelectorAll('button');
    const speed = input.id === 'speed';
    // Only the web edition has a corresponding full exercise at a known URL.
    // Never forward a query from the current page or link out of the ZIP.
    const path = box.closest('.cart-primer').dataset[input.id + 'Url'];
    const route = path && new URL(path, document.baseURI);
    const resume = route && document.createElement('a');
    if (resume) {
      resume.className = 'primer-resume';
      route.searchParams.set('lab', 'cart-' + input.id);
      box.append(resume);
    }
    function update() {
      const value = input.valueAsNumber;
      for (const button of buttons) button.setAttribute('aria-pressed', String(+button.value === value));
      const results = speed ? run(value) : feedback(value);
      for (const [name,result] of Object.entries(results)) {
        const target = box.querySelector('[data-' + name + ']');
        const text = typeof result === 'number' ? fmt(result) : result;
        if (name === 'loss') showLoss(target, text);
        else if (target.textContent !== text) target.textContent = text;
      }
      if (resume) {
        route.searchParams.set(input.id, input.value);
        resume.href = route.href;
        resume.textContent = speed ? '用每秒 ' + input.value + ' 米继续算损失' :
          '用增益 ' + input.value + ' 继续算梯度';
      }
    }
    update();
    input.addEventListener('input', update);
    for (const button of buttons) {
      button.addEventListener('click', () => {
        input.value = button.value;
        update();
      });
    }
    window.addEventListener('pageshow', update);
    box.querySelector('[data-controls]').hidden = false;
  }

  for (const box of document.querySelectorAll('.cart-primer aside')) mount(box);

  // The site already manages disclosure state across printing. The offline
  // file also needs it in browsers without ::details-content.
  if (document.body.classList.contains('primer-file')) {
    const opened = new Set();
    window.addEventListener('beforeprint', () => {
      for (const item of document.querySelectorAll('.cart-primer details:not([open])')) {
        opened.add(item);
        item.open = true;
      }
    });
    window.addEventListener('afterprint', () => {
      for (const item of opened) item.open = false;
      opened.clear();
    });
  }
})();
