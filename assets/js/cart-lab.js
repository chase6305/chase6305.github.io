(() => {
  'use strict';

  function trajectory(value, feedback) {
    const first = feedback ? 3 * value : value;
    const end = first + (feedback ? (3 - first) * value : value);
    const error = end - 3;
    const sensitivity = feedback ? 6 * (1 - value) : 2;
    // Counterfactual: reuse the original second command (speed) or
    // the original sensor reading (feedback), keeping the new position.
    const replay = first + (feedback ? 1.5 * value : 1);
    const sensorTravel = (3 - first) / 2;
    return {first, end, replay, sensorTravel, sensorEnd: first + sensorTravel, sensitivity,
      loss: error * error / 2, slope: error * sensitivity};
  }

  // All three cars take the same first speed. Their rules for the second move
  // yield different derivatives of position and thus of squared error.
  function speedSlopes(run) {
    return [run.slope, run.replay - 3, (run.sensorEnd - 3) / 2];
  }

  // Reflect the command about the optimum. The other run can lie
  // outside the slider, so calculate it without changing the input.
  function pairedRun(value, feedback) {
    const other = (feedback ? 2 : 3) - value;
    return {value: other, ...trajectory(other, feedback)};
  }

  // Keep the point of expansion fixed while the reader changes the command.
  function estimateEnd(value, feedback) {
    const initial = feedback ? .5 : 1;
    const origin = trajectory(initial, feedback);
    return origin.end + origin.sensitivity * (value - initial);
  }

  // Recompute the same update using centimetres for both state and target.
  // The speed changes units too, but the fraction of the gap does not.
  function centimetres(rate, feedback) {
    const start = feedback ? .5 : 100;
    const slope = feedback ? (225 - 300) * 300 : (200 - 300) * 2;
    const scaledRate = feedback ? rate / 10000 : rate;
    const rawNext = start - rate * slope;
    const next = start - scaledRate * slope;
    const first = feedback ? next * 300 : next;
    const end = first + (feedback ? next * (300 - first) : next);
    return {scaledRate, rawNext, next, end};
  }

  function oneStep(rate, feedback) {
    const start = feedback ? 0.5 : 1;
    const before = trajectory(start, feedback);
    const next = start - rate * before.slope;
    return {start, before, next, after: trajectory(next, feedback)};
  }

  // Unit mass, one second per command. Integrate constant acceleration
  // exactly on each interval, keeping position and velocity separate.
  function stopping(value, brake) {
    const speed = brake ? 2 : value;
    const middle = speed / 2;
    const force = brake ? -value * speed : 6 - 3 * speed;
    const final = speed + force;
    const arrival = middle + (speed + final) / 2;
    const state = {speed, middle, force, final, arrival};
    if (brake) {
      state.positionLoss = (arrival - 3) ** 2 / 2;
      state.total = state.positionLoss + final ** 2 / 2;
      state.derivative = -(arrival - 3) - 2 * final;
    }
    return state;
  }

  // Two one-second holds. For uniformly accelerated motion a is 1/2
  // with exact integration, or the average of 1/n, 2/n, ..., 1.
  function forceLoop(n) {
    function end(gain, a) {
      const firstForce = 3 * gain;
      const firstX = a * firstForce;
      const nextForce = (3 - firstX) * gain;
      const x = firstX + firstForce + a * nextForce;
      const dx = 3 * a + 3 + a * (3 - firstX - 3 * a * gain);
      return {firstX, nextForce, x, dx, gradient: (x - 3) * dx, gap: Math.abs(x - 3)};
    }
    const weight = (1 + 1 / n) / 2;
    const before = end(.5, weight);
    const gain = .5 - .01 * before.gradient;
    const reference = end(.5, .5);
    // Replay the exact run's two commands without using the simulated
    // position to select the second one. Only the integration differs.
    const fixedX = before.firstX + 1.5 + weight * reference.nextForce;
    return {before, fixedX, gain, after: end(gain, weight),
      reference, replay: end(gain, .5)};
  }

  // Full-backpropagation gain recovered from the first pair in velocity.csv.
  // The two vehicles share their reference, so the feedforward term cancels.
  function periodComparison(steps, duration) {
    const kp = 4.385397133012412;
    const dt = duration / steps;
    let held = 1, refreshed = 1, refreshedExact = 1;
    for (let i = 0; i < steps; i++) {
      held += dt * (-kp - held);
      refreshed += dt * (-kp * refreshed - refreshed);
      refreshedExact += -Math.expm1(-dt) * (-kp * refreshedExact - refreshedExact);
    }
    const heldExact = 1 + (1 + kp) * Math.expm1(-duration);
    return {held, refreshed, heldExact, refreshedExact};
  }

  // Both cameras see the same reference flight. For the second drop only
  // the ground-triggered camera moves its shutter by the change in hit time.
  function bounce(end) {
    const delay = end - .5;
    const up = 4;
    const height = up * delay - 5 * delay ** 2;
    const velocity = up - 10 * delay;
    const hit = Math.sqrt(2 * 1.251 / 10);
    const difference = t => 1000 * (8 * hit * t - 5 * t ** 2 - height);
    const speed = .8 * delay / .5;
    const timing = -velocity / 5;
    return {height, delay, velocity, speed, timing, total: speed + timing,
      release: difference(end - hit), ground: difference(delay)};
  }

  // Each interval uses its own initial, average and final speed.
  // Distances are reported in centimetres, derivatives in cm/N.
  function frame(count, balanced) {
    const h = 0.1 / count;
    const thrust = balanced ? 1 : 3;
    let speed = 1, dv = 0;
    const distance = [0, 0, 0], extra = [0, 0, 0];
    for (let i = 0; i < count; i++) {
      const next = speed + (thrust - 1) * h;
      const nextDv = dv + h;
      const velocities = [speed, (speed + next) / 2, next];
      const slopes = [dv, (dv + nextDv) / 2, nextDv];
      for (let j = 0; j < 3; j++) {
        distance[j] += 100 * h * velocities[j];
        extra[j] += 100 * h * slopes[j];
      }
      speed = next;
      dv = nextDv;
    }
    return {speed, thrust, distance, extra};
  }

  // One record at the old mean (0), unit standard deviation and baseline -1.
  function contributions(action) {
    const score = -0.5 * (action - 1) ** 2;
    const advantage = score + 1;
    const path = 1 - action;
    const ratio = action * advantage;
    // Move the mean by .01. Only the pathwise replay moves the sampled action.
    // At all 51 selectable actions the density ratio stays inside [.8, 1.2].
    const next = action + .01;
    const gain = -.5 * (next - 1) ** 2 - score;
    const delta = Math.expm1(.01 * action - .00005);
    const probe = {next, gain, weight: 1 + delta, change: advantage * delta};
    // The second record always has action -1, with contributions +2 and +1.
    return {score, advantage, path, ratio, probe, pathAverage: (path + 2) / 2, ratioAverage: (ratio + 1) / 2};
  }

  // N(0,1), fixed target 1. These are population moments before updating
  // the policy. The baseline is the exact expected score, held constant.
  function targetWidth(width, batch) {
    const t = width * width;
    const a = t + 1, b = t + 2;
    const baseline = width / Math.sqrt(a) * Math.exp(-0.5/a);
    const second = width / Math.sqrt(b) * Math.exp(-1/b);
    const mean = baseline / a;
    // E[((1-u) R / t)^2] and E[(u (R - baseline))^2] respectively.
    const path = second * 2 * a / (t * b * b);
    const score = second * (1 - 2*t/(b*b)) - baseline**2 * (1 + t*t) / (a*a);
    const error = moment => Math.sqrt((moment - mean**2) / batch);
    return {baseline, mean, apg: error(path), ppo: error(score)};
  }

  // Move the same independent draws 0.01 to the right. A hit can
  // change only in the strip before either edge of the gate. For every
  // available radius the strips are disjoint. Integrate each by Simpson.
  function gateCrossings(width, batch) {
    const shift = 0.01;
    const density = u => Math.exp(-u*u/2) / Math.sqrt(2*Math.PI);
    const strip = x => shift * (density(x-shift) + 4*density(x-shift/2) + density(x)) / 6;
    const enter = strip(1-width), leave = strip(1+width);
    return {enter, leave, untouched: (1-enter-leave)**batch};
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = trajectory;
    module.exports.pairedRun = pairedRun;
    module.exports.speedSlopes = speedSlopes;
    module.exports.estimateEnd = estimateEnd;
    module.exports.frame = frame;
    module.exports.contributions = contributions;
    module.exports.oneStep = oneStep;
    module.exports.centimetres = centimetres;
    module.exports.stopping = stopping;
    module.exports.forceLoop = forceLoop;
    module.exports.periodComparison = periodComparison;
    module.exports.bounce = bounce;
    module.exports.targetWidth = targetWidth;
    module.exports.gateCrossings = gateCrossings;
    return;
  }

  const format = n => String(Number(n.toFixed(12))).replace('-', '−');
  const signed = x => (x > 0 ? '+' : '') + format(x);
  const advice = x => signed(x) + '，' + (x === 0 ? '不动' : x > 0 ? '向右' : '向左');
  const decimal = (x, places) => format(Number(x.toFixed(places)));
  function showBounce(end, write) {
    const flight = bounce(end);
    const direction = x => (x > 0 ? '高了 ' : '低了 ') + decimal(Math.abs(x), 4) + ' 毫米';
    const phase = flight.velocity > 0 ? '正在上升' : flight.velocity < 0 ? '正在下落' : '正好到最高点';
    write('end', format(end));
    write('height', decimal(100 * flight.height, 4));
    write('phase', phase);
    write('release', '等 ' + format(end) + ' 秒，球' + direction(flight.release));
    write('ground', '等 ' + format(flight.delay) + ' 秒，球' + direction(flight.ground));
    for (const key of ['speed', 'timing', 'total']) write(key, signed(Number(flight[key].toFixed(4))));
  }

  function showPeriod(steps, duration, write) {
    const {held, refreshed, heldExact, refreshedExact} = periodComparison(steps, duration);
    const show = n => (n < 0 ? '−' : '+') + Math.abs(n).toFixed(5);
    write('duration', duration);
    write('count', steps);
    write('held', show(held));
    write('held-exact', show(heldExact));
    write('refreshed', show(refreshed));
    write('refreshed-exact', show(refreshedExact));
    // Both runs start one metre per second apart. Compare magnitudes and
    // use the exact transition for each command schedule as its own reference.
    const grows = Math.abs(heldExact) > 1;
    const verdict = steps === 1
      ? (grows ? '两行都只发一次指令。两种算法都算出速度差扩大了。' :
        '两行都只发一次指令。欧拉法算出速度差扩大，精确复算却是缩小。')
      : (grows ? '只发一次，速度差扩大。每步都发，速度差缩小，控制器也更频繁地读了速度。' :
        '只发一次，乙反超了甲。每步都发，甲仍稍快。两种开法的速度差都缩小了。');
    write('comment', verdict);
  }

  function showTarget(width, batch, write) {
    const {baseline, mean, apg, ppo} = targetWidth(width, batch);
    const {enter, leave, untouched} = gateCrossings(width, batch);
    write('gate-left', format(1-width));
    write('gate-right', format(1+width));
    write('gate-enter', (1e4*enter).toFixed(2));
    write('gate-leave', (1e4*leave).toFixed(2));
    write('gate-count', batch);
    write('gate-untouched', (100*untouched).toFixed(2) + '%');
    write('radius', format(width));
    write('count', batch);
    write('score', baseline.toFixed(4));
    write('mean', '+' + mean.toFixed(4));
    write('apg', apg.toFixed(4));
    write('ppo', ppo.toFixed(4));
    const [first, second] = apg < ppo ? ['APG','PPO'] : ['PPO','APG'];
    const factor = Math.max(apg, ppo) / Math.min(apg, ppo);
    write('comment', first + ' 的估计更稳。' + second + ' 的标准误约为它的 ' + factor.toFixed(2) + ' 倍。');
  }

  for (const root of document.querySelectorAll('.cart-physics')) {
    const input = root.querySelector('input');
    if (input.type !== 'range') continue;
    const presets = root.querySelectorAll('[data-preset]');
    const batch = root.querySelector('select[name=batch]');
    const duration = root.querySelector('select[name=duration]');
    const write = (key, text) => { root.querySelector('[data-' + key + ']').textContent = text; };
    const render = () => {
      const n = input.valueAsNumber;
      for (const button of presets) button.setAttribute('aria-pressed', String(+button.dataset.preset === n));
      if (batch) return showTarget(n, Number(batch.value), write);
      if (duration) return showPeriod(n, Number(duration.value), write);
      if (root.classList.contains('cart-bounce')) return showBounce(n, write);
      const {before, fixedX, gain, after, reference, replay} = forceLoop(n);
      write('first-x', decimal(before.firstX, 5));
      write('second-force', decimal(before.nextForce, 5));
      write('fixed-x', decimal(fixedX, 5));
      write('excess', decimal((fixedX - reference.x) * 100, 3));
      write('offset', decimal((fixedX - before.x) * 100, 3));
      write('net', decimal((before.x - reference.x) * 100, 3));
      write('count', n);
      write('end', decimal(before.x, 6));
      write('side', before.x > 3 ? '越过了目标' : '还没到目标');
      write('gradient', signed(Number(before.gradient.toFixed(6))));
      write('move', gain < .5 ? '调小' : '调大');
      write('gain', decimal(gain, 8));
      const describe = (oldGap, newGap) => '距目标从 ' + decimal(oldGap * 100, 2) +
        (newGap < oldGap ? ' 减到 ' : ' 增到 ') + decimal(newGap * 100, 2) + ' 厘米';
      write('local', describe(before.gap, after.gap));
      write('exact', describe(reference.gap, replay.gap));
      write('comment', replay.gap < reference.gap ? '两种算法都显示，车更接近目标了。' :
        '用平均速度复算，车反而离目标更远了。');
    };
    batch?.addEventListener('change', render);
    duration?.addEventListener('change', render);
    input.addEventListener('input', render);
    for (const button of presets) {
      button.addEventListener('click', () => { input.value = button.dataset.preset; render(); });
    }
    window.addEventListener('pageshow', render);
    render();
    root.querySelector('[data-physics-controls]').hidden = false;
  }
  for (const root of document.querySelectorAll('.cart-compare')) {
    const input = root.querySelector('input[type=range]');
    if (!input || input.type !== 'range') continue;
    const choices = root.querySelectorAll('[data-choice]');
    const balance = root.querySelector('[data-balance]');
    const forceLink = root.querySelector('[data-force-link]');
    const forcePath = forceLink?.getAttribute('href').split('?')[0];
    const write = (key, text) => { root.querySelector('[data-' + key + ']').textContent = text; };
    const render = () => {
      const value = input.valueAsNumber;
      for (const button of choices) button.setAttribute('aria-pressed', String(+button.dataset.choice === value));
      if (balance) {
        const state = frame(value, balance.checked);
        if (forceLink) {
          // Preserve the Hugo or offline reader path. Transfer only the count,
          // never the frame's duration, drag setting or unrelated URL fields.
          forceLink.setAttribute('href', forcePath + '?lab=force-loop&steps=' + value + '#try-force-loop');
          write('substeps', value);
        }
        write('count', value);
        write('thrust', state.thrust);
        write('end-speed', format(state.speed));
        for (const key of ['distance','extra']) {
          root.querySelectorAll('[data-' + key + ']').forEach((node, i) => {
            node.textContent = format(Number(state[key][i].toFixed(5)));
          });
        }
        write('comment', balance.checked ? '三种走法都是 10 厘米。多推一点，预测的增量却不同。' :
          value === 1 ? '用旧速度只算一步，推力尚未影响位置。' :
          '用旧速度少算、用新速度多算的距离都是 ' + format(Number((1 / value).toFixed(5))) + ' 厘米。');
      } else {
        const result = contributions(value);
        root.style.setProperty('--shot-position', ((value + 2) * 20) + '%');
        write('action', signed(value));
        write('score', signed(result.score));
        write('advantage', signed(result.advantage));
        const term = value < 0 ? '(' + format(value) + ')' : format(value);
        write('shot-score', '−½ × ' + format(Math.abs(result.path)) + '² = ' + signed(result.score));
        write('shot-advantage', format(result.score) + ' − (−1) = ' + signed(result.advantage));
        write('shot-path', '1 − ' + term + ' = ' + signed(result.path));
        write('shot-ratio', format(result.advantage) + ' × (' + format(value) + ' − 0) = ' + signed(result.ratio));
        write('path', advice(result.path));
        write('ratio', advice(result.ratio));
        write('path-note', result.path === 0 ? '已经命中，得分曲线在这里是平的。' :
          (result.path > 0 ? '右移' : '左移') + '会更接近目标。');
        write('ratio-note', value === 0 ? '落点在分布中心，密度对均值的导数为零。' :
          result.advantage > 0 ? '高于平均分，让这里附近的动作更常出现。' :
          '低于平均分，让这里附近的动作更少出现。');
        for (const [name, number] of Object.entries(result.probe)) {
          const rounded = Number(number.toFixed(6));
          write('shot-' + name, name === 'weight' ? format(rounded) : signed(rounded));
        }
        write('path-average', signed(result.pathAverage));
        write('ratio-average', signed(result.ratioAverage));
      }
    };
    for (const button of choices) {
      button.addEventListener('click', () => { input.value = button.dataset.choice; render(); });
    }
    input.addEventListener('input', render);
    if (balance) balance.addEventListener('change', render);
    window.addEventListener('pageshow', render);
    render();
    root.querySelector('[data-compare-controls]').hidden = false;
  }

  // Presets set a value. They are not toggles and an intermediate slider
  // position need not correspond to a button. Match numeric values on restore.
  function presetMarker(root, key) {
    const buttons = root.querySelectorAll('[data-' + key + ']');
    return value => {
      for (const button of buttons) {
        if (+button.dataset[key] === value) button.setAttribute('aria-current', 'true');
        else button.removeAttribute('aria-current');
      }
    };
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

  for (const root of document.querySelectorAll('.cart-lab')) {
    const feedback = root.dataset.cart === 'feedback';
    const input = root.querySelector('input');
    if (input.type !== 'range') continue;
    const mark = presetMarker(root, 'value');
    const render = () => {
      const value = input.valueAsNumber;
      mark(value);
      const run = trajectory(value, feedback);
      const {first, end, replay, sensorTravel, sensorEnd, loss, slope} = run;
      const write = (key, text) => { root.querySelector('[data-' + key + ']').textContent = text; };
      write('cart-value', feedback ? 'k = ' + format(value) : 'v = ' + format(value) + ' 米每秒');
      root.querySelectorAll('.cart-lab__row').forEach((row, i) => {
        const x = i === 0 ? first : end;
        row.querySelector('span').style.left = (25 * x) + '%';
        row.querySelector('b').textContent = format(x);
      });
      if (feedback) {
        const step = end - first;
        const direction = step < 0 ? '向左' : '向右';
        write('cart-travel', step === 0 ? '第二秒没有移动。' :
          '第二秒' + direction + '走了 ' + format(Math.abs(step)) + ' 米。');
      }
      const gap = Math.abs(3 - end);
      const note = gap < 1e-10 ? '终点正好到达目标。' :
        (end < 3 ? '终点还差 ' : '终点超过目标 ') + format(gap) + ' 米。';
      write('cart-end', (first > 3 ? '第一秒越过目标，第二秒往回走。' : '') + note);
      const change = feedback
        ? (slope < 0 ? '调大增益' : '调小增益')
        : (slope < 0 ? '加速' : '减速');
      write('cart-advice', gap < 1e-10 ? '已经命中，无需调整。' : '想减小误差，可以稍微' + change + '。');
      // A gain exactly 0.005 away from the goal needs 13 fractional digits.
      const lossText = loss.toFixed(13).replace(/0+$/, '').replace(/\.$/, '');
      showLoss(root.querySelector('[data-loss]'), lossText);
      write('slope', format(slope));
      const pair = pairedRun(value, feedback);
      write('paired-value', format(pair.value));
      write('paired-first', format(pair.first));
      write('paired-end', format(pair.end));
      showLoss(root.querySelector('[data-paired-loss]'), lossText);
      write('original-slope', signed(slope));
      write('paired-slope', signed(pair.slope));
      const higher = feedback ? '调大增益' : '加速';
      const lower = feedback ? '调小增益' : '减速';
      write('paired-advice', slope === 0 ? '两次设置重合，都已命中，导数为零。' :
        '要更接近旗标，原车应稍微' + (slope < 0 ? higher : lower) +
        '，另一辆应稍微' + (slope < 0 ? lower : higher) + '。');
      write('live-end', format(end));
      write('replay-end', format(replay));
      const estimate = estimateEnd(value, feedback);
      write('estimate', format(estimate));
      write('actual', format(end));
      write('offset', format(100 * Math.abs(estimate - end)));
      if (!feedback) {
        write('sensor-travel', format(sensorTravel));
        write('sensor-end', format(sensorEnd));
        const cars = ['甲', '乙', '丙'];
        write('speed-slopes', speedSlopes(run).map((g, i) =>
          cars[i] + ' ' + signed(g) + '（' + (g === 0 ? '不变' : g < 0 ? '加速' : '减速') + '）'
        ).join('，') + '。');
      } else {
        // Use k only once, then twice. This intermediate position uses a
        // fresh reading and half the remaining distance, unlike replay.
        write('half-end', format(sensorEnd));
        write('early-cm', signed((sensorEnd - 2.25) * 100));
        write('late-cm', signed((end - sensorEnd) * 100));
      }
      const difference = replay - end;
      write('replay-gap', Math.abs(difference) < 1e-10 ? '两车终点重合。' :
        '对照车位于原车' + (difference > 0 ? '右侧 ' : '左侧 ') +
        format(Math.abs(difference) * 100) + ' 厘米处。');
    };
    render();
    input.addEventListener('input', render);
    window.addEventListener('pageshow', render);
    for (const button of root.querySelectorAll('[data-value]')) {
      button.addEventListener('click', () => {
        input.value = button.dataset.value;
        render();
      });
    }
    root.querySelector('[data-cart-controls]').hidden = false;
  }

  for (const root of document.querySelectorAll('.cart-stop')) {
    const brake = root.dataset.stopMode === 'brake';
    const input = root.querySelector('input');
    if (input.type !== 'range') continue;
    const write = (key, text) => { root.querySelector('[data-' + key + ']').textContent = text; };
    const mark = presetMarker(root, 'preset');
    const render = () => {
      const value = input.valueAsNumber;
      mark(value);
      const state = stopping(value, brake);
      write('setting', format(value));
      for (const key of ['speed', 'middle', 'force', 'final', 'arrival']) {
        write(key, format(state[key]));
      }
      const gap = 3 - state.arrival;
      const motion = state.final === 0 ? '速度为零。' : '仍在向前走。';
      write('verdict', (gap < 1e-10 ? '到线时' : '还差 ' + format(100 * gap) + ' 厘米，') + motion);
      if (brake) {
        write('position-loss', format(state.positionLoss));
        write('total', format(state.total));
        write('derivative', format(state.derivative));
        write('direction', Math.abs(state.derivative) < 1e-10
          ? '在这个模型里，总损失已最小。'
          : (state.derivative < 0 ? '稍微多刹一点' : '稍微少刹一点') + '能降低总损失。');
      }
    };
    input.addEventListener('input', render);
    window.addEventListener('pageshow', render);
    for (const button of root.querySelectorAll('[data-preset]')) {
      button.addEventListener('click', () => {
        input.value = button.dataset.preset;
        render();
      });
    }
    render();
    root.querySelector('[data-stop-controls]').hidden = false;
  }

  for (const root of document.querySelectorAll('.cart-step')) {
    const feedback = root.dataset.stepMode === 'feedback';
    const input = root.querySelector('input');
    if (input.type !== 'range') continue;
    const write = (key, text) => { root.querySelector('[data-' + key + ']').textContent = text; };
    const mark = presetMarker(root, 'rate');
    const render = () => {
      const rate = input.valueAsNumber;
      mark(rate);
      const {start, before, next, after} = oneStep(rate, feedback);
      write('current-rate', rate.toFixed(2));
      write('rate-label', rate.toFixed(2));
      write('next', format(next));
      write('calc', format(start) + ' + ' + rate.toFixed(2) + ' × ' + format(-before.slope) + ' = ' + format(next));
      const cm = centimetres(rate, feedback);
      write('unit-rate', feedback ? format(cm.scaledRate) : rate.toFixed(2));
      write('unit-next', format(cm.next));
      if (feedback) {
        write('raw-rate', rate.toFixed(2));
        write('raw-next', decimal(cm.rawNext, 1));
      } else {
        write('unit-end', format(cm.end));
      }
      write('arrival', format(after.end));
      root.querySelector('[data-point]').style.left = (20 * after.end) + '%';
      write('new-loss', String(Number(after.loss.toFixed(after.loss < 1e-6 ? 12 : 8))));
      const gap = Math.abs(after.end - 3);
      const direction = after.end > 3 ? '超过目标 ' : '还差 ';
      const distance = Math.abs(before.loss - after.loss) < 1e-12 ? '与原来一样远。' :
        (before.loss > after.loss ? '比原来更近。' : '比原来更远。');
      const turn = feedback && after.first > 3 ? '第一秒越过旗标，第二秒往回走。' : '';
      const amount = gap < .1 ? '约 ' + format(Number((gap * 100).toFixed(3))) + ' 厘米' :
        format(gap) + ' 米';
      write('conclusion', gap < 1e-12 ? '两秒末恰好到达目标。' :
        turn + direction + amount + '，' + distance);
    };
    input.addEventListener('input', render);
    window.addEventListener('pageshow', render);
    for (const button of root.querySelectorAll('[data-rate]')) {
      button.addEventListener('click', () => {
        input.value = button.dataset.rate;
        render();
      });
    }
    render();
    root.querySelector('[data-step-controls]').hidden = false;
  }
})();
