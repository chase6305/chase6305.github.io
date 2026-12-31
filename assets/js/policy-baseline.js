// The same fork supports three small calculations. The action baseline
// uses a fresh policy, the route change distinguishes state frequencies,
// and PPO-Clip reuses fixed records at a given candidate probability.
(() => {
  'use strict';

  function check(percent) {
    if (!Number.isInteger(percent) || percent <= 0 || percent >= 100) {
      throw new RangeError('Expected an integer percentage from 1 to 99');
    }
  }

  function compare(percent) {
    check(percent);
    const p = percent / 100;
    const value = 1 + 2 * p;
    function column(baseline) {
      const left = (1 - baseline) * -p;
      const right = (3 - baseline) * (1 - p);
      const mean = (1 - p) * left + p * right;
      const variance = (1 - p) * (left - mean) ** 2 + p * (right - mean) ** 2;
      return {left, right, mean, variance};
    }
    // Only for two deterministic rewards and a single logit. Solve
    // (1-b)(-p) = (3-b)(1-p), independently of the value baseline.
    const equalBase = 3 - 2 * p;
    return {value, raw: column(0), centered: column(value), equalBase, equal: column(equalBase)};
  }

  function compareRatio(percent) {
    check(percent);
    // Compare integer percentages first so 40% and 60% are exact boundaries.
    function record(rate, advantage) {
      const ratio = rate / 50;
      const raw = ratio * advantage;
      const capped = Math.min(60, Math.max(40, rate)) / 50 * advantage;
      return {ratio, raw, capped, score: Math.min(raw, capped)};
    }
    const left = record(100 - percent, -1);
    const right = record(percent, 1);
    const outside = [left, right].filter(t => t.ratio < 0.8 || t.ratio > 1.2).length;
    const reduced = [left, right].filter(t => t.score < t.raw).length;
    return {left, right, outside, reduced, mean:(left.score + right.score) / 2};
  }

  function compareRoute(shift) {
    if (!Number.isInteger(shift) || shift < 0 || shift > 75) {
      throw new RangeError('Shift must be a whole number from 0 to 75.');
    }
    // Work in hundredths of a point for the decision and retain the full
    // probability product for visits. Only the final display is rounded.
    const lower = 25 + shift;
    const scan = 75 - shift;
    const fork = 7 * shift / 100;
    const station = -12 * shift / 100;
    const oldStation = 0.25 * station;
    const newStation = lower / 100 * station;
    const predicted = fork + oldStation;
    const actual = fork + newStation;
    return {lower, scan, fork, oldStation, newStation, predicted, actual, score: 0.75 + actual};
  }

  if (typeof module !== 'undefined' && module.exports) module.exports = {compare, compareRatio, compareRoute};
  if (typeof document === 'undefined') return;

  // For whole percentages the exact variances have at most 8 decimal digits.
  const format = value => String(+value.toFixed(8)).replace('-', '−');
  for (const lab of document.querySelectorAll('[data-policy-baseline], [data-ppo-ratio], [data-route-change]')) {
    const controls = lab.querySelector('[data-lab-fields]');
    const slider = controls.querySelector('input');
    if (slider.type !== 'range') continue;
    const presets = controls.querySelectorAll('button[data-choice]');
    function render() {
      const setting = slider.valueAsNumber;
      const set = (key, text) => { lab.querySelector('[data-' + key + ']').textContent = text; };
      for (const button of presets) {
        button.setAttribute('aria-pressed', String(+button.dataset.choice === setting));
      }
      if (lab.hasAttribute('data-route-change')) {
        const {lower, scan, fork, oldStation, newStation, predicted, actual, score} = compareRoute(setting);
        const signed = x => (x > 0 ? '+' : '') + format(x);
        slider.setAttribute('aria-valuetext', setting + ' 个百分点');
        set('shift', setting);
        set('lower', lower + '%');
        set('scan', scan + '%');
        set('old-fork', signed(fork));
        set('new-fork', signed(fork));
        set('old-station', signed(oldStation));
        set('new-station', signed(newStation));
        set('predicted', signed(predicted));
        set('actual', signed(actual));
        const change = actual > 0 ? ' 升到 ' + format(score) + '，多得 ' + format(actual)
          : ' 降到 ' + format(score) + '，少得 ' + format(-actual);
        set('verdict', setting === 0 ? '两处概率都没变，平均分还是 0.75。'
          : '按旧频率估计增加 ' + format(predicted) + ' 分。按新策略重算，平均分从 0.75' + change + ' 分。');
        return;
      }
      const percent = setting;
      set('right-rate', percent + '%');
      set('left-rate', 100 - percent + '%');
      slider.setAttribute('aria-valuetext', percent + '%');
      if (lab.hasAttribute('data-ppo-ratio')) {
        const {left, right, outside, reduced, mean} = compareRatio(percent);
        for (const key of Object.keys(left)) {
          set('left-' + key, format(left[key]));
          set('right-' + key, format(right[key]));
        }
        const verdict = outside === 0 ? '两条概率比都在区间内，裁剪没有改变数值。' :
          reduced === 2 ? '两条概率比都越界，裁剪改变了两项。' :
            '两条概率比都越界，裁剪却没有改变任何一项。';
        const change = percent < 60 ? '小幅增加右转概率，目标会上升。' :
          percent === 60 ? '往上调，目标不变。往下调，目标会下降。' :
            '小幅增减右转概率，目标都不变。';
        set('verdict', verdict + '平均目标是 ' + format(mean) + '。' + change);
        return;
      }
      const {value, raw, centered, equalBase, equal} = compare(percent);
      for (const key of Object.keys(raw)) {
        set('raw-' + key, format(raw[key]));
        set('centered-' + key, format(centered[key]));
      }
      set('expected', format(value));
      set('equal-base', format(equalBase));
      set('equal-left', format(equal.left));
      set('equal-right', format(equal.right));
      const effect = centered.variance === 0 ? '变为零' :
        (centered.variance < raw.variance ? '减小到 ' : '增大到 ') + format(centered.variance);
      set('verdict', '两列的平均梯度都是 ' + format(raw.mean) +
        '。原来的方差是 ' + format(raw.variance) + '。减去均分后，方差' + effect + '。');
    }
    render();
    slider.addEventListener('input', render);
    for (const button of presets) {
      button.addEventListener('click', () => {
        slider.value = button.dataset.choice;
        render();
      });
    }
    window.addEventListener('pageshow', render);
    controls.hidden = false;
  }
})();
