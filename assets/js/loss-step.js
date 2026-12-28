(() => {
  'use strict';

  // Unit scales, y - prediction residual, one gradient step from 20 mm.
  function step(reading) {
    const r = reading - 20;
    const square = r * r;
    return {
      huber: Math.min(1, Math.max(-1, r)) / 10,
      quadratic: r / 10,
      pseudo: r / Math.sqrt(1 + square) / 10,
      logcosh: Math.tanh(r) / 10,
      cauchy: r / (1 + square) / 10,
      welsch: r * Math.exp(-square) / 10,
      tukey: Math.abs(r) < 1 ? r * (1 - square) ** 2 / 10 : 0,
    };
  }

  function describe(change) {
    if (change === 0) return '20 mm（不变）';
    const direction = change > 0 ? '增加' : '减少';
    const amount = Math.abs(change);
    if (amount < 0.000001) return '约 20 mm（' + direction + '量小于 0.000001 mm）';
    return Number((20 + change).toFixed(6)) + ' mm（' + direction + '）';
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {step, describe};
    return;
  }

  for (const card of document.querySelectorAll('[data-loss-step]')) {
    const reading = card.querySelector('[name=reading]');
    const penalty = card.querySelector('[name=penalty]');
    function update() {
      const changes = step(reading.valueAsNumber);
      const label = reading.value + ' mm';
      reading.setAttribute('aria-valuetext', label);
      card.querySelector('[data-reading]').textContent = label;
      card.querySelector('[data-summary]').textContent =
        '读数 ' + label + '，残差 ' + (reading.valueAsNumber - 20) + ' mm。';
      card.querySelector('[data-choice]').textContent = penalty.selectedOptions[0].text + ' 更新后';
      card.querySelector('[data-result]').textContent = describe(changes[penalty.value]);
      card.querySelector('[data-reference]').textContent = describe(changes.huber);
    }
    card.addEventListener('input', update);
    window.addEventListener('pageshow', update);
    update();
    card.querySelector('fieldset').hidden = false;
  }
})();
