/* The target is a rotation about a known axis, optionally repeated every half turn. */
(() => {
  'use strict';

  function calculate(angle, threshold, swap) {
    const period = swap ? 180 : 360;
    const offset = angle - period * Math.round(angle / period);
    const degrees = Math.abs(offset);
    const radians = Math.PI / 180;
    const error = degrees * radians;
    const delta = threshold * radians;
    const cost = error <= delta ? error * error / 2 : delta * (error - delta / 2);
    const slope = degrees === period / 2 ? null : Math.sign(offset) * Math.min(error, delta);
    return {degrees, cost, slope};
  }

  function mount(card) {
    const controls = card.querySelector('[data-controls]');
    const angle = controls.querySelector('[name=angle]');
    const threshold = controls.querySelector('[name=threshold]');
    const swap = controls.querySelector('[name=swap]');
    const angleLabel = card.querySelector('[data-angle-label]');
    const settings = card.querySelector('[data-settings]');
    const errorAngle = card.querySelector('[data-error-angle]');
    const cost = card.querySelector('[data-cost]');
    const slope = card.querySelector('[data-slope]');
    const direction = card.querySelector('[data-direction]');
    const status = card.querySelector('[data-status]');

    function update() {
      const result = calculate(Number(angle.value), Number(threshold.value), swap.checked);
      angle.setAttribute('aria-valuetext', angle.value + '°');
      angleLabel.textContent = angle.value + '°';
      settings.textContent = '预测 ' + angle.value + '°，阈值 ' + threshold.value + '°，' +
        (swap.checked ? '允许夹指互换。' : '要求夹指方向一致。');
      errorAngle.textContent = result.degrees + '°';
      cost.textContent = result.cost.toFixed(6);
      if (result.slope === null) {
        slope.textContent = '左右导数不同';
        direction.textContent = '沿两个方向微调都能降低损失。';
      } else {
        const sign = result.slope > 0 ? '+' : '';
        slope.textContent = sign + result.slope.toFixed(6);
        direction.textContent = result.slope === 0 ? '已对齐有效目标。' :
          (result.slope > 0 ? '减小' : '增大') + '预测转角，损失会下降。';
      }
    }

    update();
    controls.addEventListener('input', update);
    controls.addEventListener('change', () => {
      update();
      status.textContent = '最短角 ' + errorAngle.textContent + '，损失 ' + cost.textContent +
        '，导数 ' + slope.textContent + '。' + direction.textContent;
    });
    controls.hidden = false;
  }

  if (typeof module !== 'undefined' && module.exports) module.exports = {calculate};
  if (typeof document !== 'undefined') document.querySelectorAll('[data-grasp-angle]').forEach(mount);
})();
