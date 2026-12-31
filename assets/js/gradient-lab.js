(() => {
  'use strict';

  function damping({b, k, n}) {
    const h = 0.5 / n;
    let v = 1, dv = 0;
    for (let t = 0; t < n; t++) {
      const start = v, tangent = dv;
      for (let j = 0; j < k; j++) {
        dv = tangent - h * (v + b * dv);
        v = start - h * b * v;
      }
    }
    const root = (1 + h * b) ** (-n);
    const flow = Math.exp(-0.5 * b);
    let note = '速度接近时，导数仍可能相差很大。';
    if (h * b >= 1) note = '当前固定点迭代不收敛。增加时间步数 N，缩短每一步，再比较结果。';
    else if (dv === 0) note = '迭代导数为零，方程解的导数仍为负。';
    else if (dv > 0) note = '迭代导数与方程解导数异号。增加 K，观察方向何时一致。';
    else if (Math.abs(dv + 0.5 * root / (1 + h*b)) < 5e-7) {
      note = '迭代导数已接近方程解的导数。' + (n === 64
        ? '把 N 改回 16，比较两次结果与连续解的差距。'
        : '增加 N，观察它与连续解的差距。');
    }
    return {
      inputs: 'b = ' + b + ' kg/s，K = ' + k + '，N = ' + n,
      values: [v, dv, root, -0.5 * root / (1 + h*b), flow, -0.5 * flow],
      note
    };
  }

  function policy({theta, target, rate}) {
    const a = 1 + theta;
    const loss = z => (z*z + (z*z - target)**2) / 2;
    const cross = a * (a*a - target);
    const cut = a + cross, full = cut + cross;
    const before = loss(a), after = loss(a-rate*full), truncated = loss(a-rate*cut);
    const change = x => x === before ? '保持损失不变' : x < before ? '降低损失' : '增大损失';
    const direction = cross === 0 ? '跨段贡献为零，两种梯度相等。' :
      full * cut < 0 ? '两种梯度方向相反。' :
      full * cut > 0 ? '两种梯度方向相同。' : '至少一个梯度为零。';
    return {
      inputs: 'θ = ' + theta + '，第二步目标 = ' + target + '，学习率 = ' + rate,
      values: [before, cross, full, cut, after, truncated],
      note: direction + (change(after) === change(truncated)
        ? '两种更新都' + change(after)
        : '完整更新' + change(after) + '，截断更新' + change(truncated)) + '。'
    };
  }

  function impact({distance, radius}) {
    // Work in integer centimetres to keep equality with the wall exact.
    const left = distance-radius, right = distance+radius;
    const span = Math.max(0, Math.min(right, 100)-left);
    const probability = span/(2*radius);
    const quotient = (Number(right<=100)-Number(left<=100))*50/radius;
    const inside = -50/radius;
    const minus = left<=100 && right>100 ? inside : 0;
    const plus = left<100 && right>=100 ? inside : 0;
    let note;
    if (minus !== plus) {
      note = '端点恰好碰墙。左右斜率不同，成功概率在这里不可导。';
    } else if (minus === 0) {
      note = probability === 1 ? '整个区间都能碰墙。稍微移动中心，成功概率仍是 100%。'
        : '整个区间都碰不到墙。增大扰动半径，或把起点移近墙。';
    } else {
      note = '区间跨过碰墙边界。两点斜率等于成功概率的导数。';
    }
    return {
      inputs: '起点 ' + distance + ' cm，半径 ' + radius + ' cm',
      values: [left, right, 100*probability, quotient, minus, plus],
      note
    };
  }

  function clipping({mu, width}) {
    // Old policy N(0,1), fixed actions -1 and 1 with advantages -1 and 1.
    const negative = Math.exp(-mu-mu*mu/2), positive = Math.exp(mu-mu*mu/2);
    const low = negative < 1-width, high = positive > 1+width;
    const outside = [negative, positive].filter(ratio => ratio < 1-width || ratio > 1+width).length;
    const first = low ? 0 : negative*(1+mu);
    const second = high ? 0 : positive*(1-mu);
    let note;
    if (low && high) note = '两项都进入裁剪平台。旧样本的 PPO 梯度为零，APG 仍有梯度。';
    else if (low || high) note = '只有动作 ' + (low ? '−1' : '+1') + ' 进入裁剪平台。另一项仍有梯度。';
    else if (negative > 1+width || positive < 1-width) {
      note = '概率比越界的方向使目标变差，PPO 保留了纠正它的梯度。';
    } else note = '两个概率比都在区间内，PPO 使用两项的完整贡献。';
    return {
      inputs: '候选均值 ' + mu + '，裁剪半径 ' + width,
      values: [negative, positive, first, second, 1-mu, (first+second)/2],
      note: '概率比越界比例为 ' + (outside*50) + '%。' + note
    };
  }

  const calculators = {damping, policy, impact, clipping};
  if (typeof module !== 'undefined' && module.exports) module.exports = calculators;
  if (typeof document === 'undefined') return;
  for (const lab of document.querySelectorAll('.gradient-lab[data-gradient]')) {
    const controls = lab.querySelector('[data-controls]');
    const fields = [...controls.querySelectorAll('select')];
    const presets = controls.querySelectorAll('[data-preset]');
    const calculate = calculators[lab.dataset.gradient];
    function update() {
      const inputs = {};
      for (const field of fields) inputs[field.name] = Number(field.value);
      const result = calculate(inputs);
      const selection = fields.map(field => field.value).join(',');
      for (const button of presets) {
        button.setAttribute('aria-pressed', String(button.dataset.preset === selection));
      }
      lab.querySelector('[data-inputs]').textContent = result.inputs;
      lab.querySelectorAll('dd').forEach((dd, i) => {
        const value = result.values[i];
        dd.textContent = lab.dataset.gradient === 'impact'
          ? value.toFixed(i < 2 ? 0 : 2)
          : value.toFixed(6);
      });
      lab.querySelector('[data-note]').textContent = result.note;
    }
    update();
    controls.addEventListener('change', update);
    for (const button of presets) {
      button.addEventListener('click', () => {
        const values = button.dataset.preset.split(',');
        fields.forEach((field, i) => { field.value = values[i]; });
        update();
      });
    }
    window.addEventListener('pageshow', update);
    controls.hidden = false;
  }
})();
