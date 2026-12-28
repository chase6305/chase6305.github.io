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
    return {first, end, replay, sensorTravel, sensorEnd: first + sensorTravel, loss: error * error / 2, slope: error * sensitivity};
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
    // The second record always has action -1, with contributions +2 and +1.
    return {score, advantage, path, ratio, pathAverage: (path + 2) / 2, ratioAverage: (ratio + 1) / 2};
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = trajectory;
    module.exports.frame = frame;
    module.exports.contributions = contributions;
    module.exports.oneStep = oneStep;
    module.exports.stopping = stopping;
    return;
  }

  const format = n => String(Number(n.toFixed(12))).replace('-', '−');
  const signed = x => (x > 0 ? '+' : '') + format(x);
  const advice = x => signed(x) + '，' + (x === 0 ? '不动' : x > 0 ? '向右' : '向左');
  for (const root of document.querySelectorAll('.cart-compare')) {
    const input = root.querySelector('input[type=range]');
    if (!input || input.type !== 'range') continue;
    const choices = root.querySelectorAll('[data-choice]');
    const balance = root.querySelector('[data-balance]');
    const write = (key, text) => { root.querySelector('[data-' + key + ']').textContent = text; };
    const render = () => {
      const value = input.valueAsNumber;
      for (const button of choices) button.setAttribute('aria-pressed', String(+button.dataset.choice === value));
      if (balance) {
        const state = frame(value, balance.checked);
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
        write('action', signed(value));
        write('score', signed(result.score));
        write('advantage', signed(result.advantage));
        write('path', advice(result.path));
        write('ratio', advice(result.ratio));
        write('path-note', result.path === 0 ? '已经命中，得分曲线在这里是平的。' :
          (result.path > 0 ? '右移' : '左移') + '会更接近目标。');
        write('ratio-note', value === 0 ? '落点在分布中心，密度对均值的导数为零。' :
          result.advantage > 0 ? '高于平均分，让这里附近的动作更常出现。' :
          '低于平均分，让这里附近的动作更少出现。');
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

  for (const root of document.querySelectorAll('.cart-lab')) {
    const feedback = root.dataset.cart === 'feedback';
    const input = root.querySelector('input');
    if (input.type !== 'range') continue;
    const render = () => {
      const value = input.valueAsNumber;
      const {first, end, replay, sensorTravel, sensorEnd, loss, slope} = trajectory(value, feedback);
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
      write('loss', format(loss));
      write('slope', format(slope));
      write('live-end', format(end));
      write('replay-end', format(replay));
      if (!feedback) {
        write('sensor-travel', format(sensorTravel));
        write('sensor-end', format(sensorEnd));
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
    const render = () => {
      const value = input.valueAsNumber;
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
    const render = () => {
      const rate = input.valueAsNumber;
      const {start, before, next, after} = oneStep(rate, feedback);
      write('current-rate', rate.toFixed(2));
      write('rate-label', rate.toFixed(2));
      write('next', format(next));
      write('calc', format(start) + ' + ' + rate.toFixed(2) + ' × ' + format(-before.slope) + ' = ' + format(next));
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
