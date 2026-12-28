// A* and disk distances are in cm, the U-bracket dimensions are in mm.
(() => {
  'use strict';
  const labels = ['000', '100', '010', '110', '001', '101', '011', '111'];
  function steps(a, b) {
    const d = a ^ b;
    return (d & 1) + ((d >> 1) & 1) + (d >> 2);
  }

  function cube(neighbors, occupied) {
    if (![6, 26].includes(neighbors) || !Array.isArray(occupied) ||
        occupied.some(n => !Number.isInteger(n) || n < 1 || n > 6)) throw Error('Invalid cube configuration');
    const blocked = new Set(occupied);
    const goal = 7;
    const estimate = i => Math.sqrt(steps(i, goal));
    const cost = Array(8).fill(Infinity);
    const previous = Array(8).fill(-1);
    cost[0] = 0;
    const open = new Set([0]);
    while (open.size) {
      // There are only eight cells. Prefer the nearer goal on an exact tie.
      const a = [...open].sort((i, j) => (cost[i] + estimate(i)) - (cost[j] + estimate(j))
        || estimate(i) - estimate(j) || i - j)[0];
      open.delete(a);
      if (a === goal) {
        const route = [];
        for (let i = goal; i >= 0; i = previous[i]) route.unshift(i);
        return {route, length: 5 * cost[a]};
      }
      for (let b = 0; b < 8; b++) {
        const axes = steps(a,b);
        if (axes === 0 || (neighbors === 6 && axes > 1)) continue;
        // Check every nonempty subset of changed coordinates. This also
        // catches a face or corner shared with an occupied intermediate cell.
        const change = a ^ b;
        let clear = true;
        for (let mask = change; mask; mask = (mask - 1) & change) {
          if (blocked.has(a ^ mask)) { clear = false; break; }
        }
        const next = cost[a] + Math.sqrt(axes);
        if (!clear || next >= cost[b]) continue;
        cost[b] = next;
        previous[b] = a;
        open.add(b);
      }
    }
    return {route: [], length: null};
  }

  function disk(radius) {
    if (!Number.isInteger(radius) || radius < 0 || radius > 55) throw Error('Invalid radius');
    // A=(-100,50), B=(0,100), C=(100,50). The perpendicular to AB
    // lands on that segment. BC has the same distance by symmetry.
    const limit = 40 + radius;
    const direct = 50 - limit;
    const detour = 10000 / Math.hypot(100,50) - limit;
    const length = direct > 0 ? 200 : detour > 0 ? 2 * Math.hypot(100,50) : null;
    return {limit, direct, detour, length};
  }

  function slot(width) {
    if (!Number.isInteger(width) || width < 8 || width > 24) throw Error('Invalid slot width');
    const depth = 192 / width;
    // The point halfway across the mouth is farthest from the U.
    // Every point on the U is at most 4 mm from the front or back of its hull.
    const boundary = Math.min(width / 2, depth);
    const radius = Math.cbrt(3 * 192 * 8 / (4 * Math.PI));
    return {depth, gap:(width - 10) / 2, boundary, radius, score:Math.max(boundary, radius)};
  }

  const signed = (v, decimals) => (v < 0 ? '−' : v > 0 ? '+' : '') + Math.abs(v).toFixed(decimals) + ' cm';

  function setupCube(area, controls) {
    const nodes = [...area.querySelectorAll('[data-node]')];
    const points = nodes.map(node => {
      const matrix = node.transform.baseVal.getItem(0).matrix;
      return matrix.e + ',' + matrix.f;
    });
    const radios = [...controls.querySelectorAll('[type=radio]')];
    const boxes = [...controls.querySelectorAll('[type=checkbox]')];
    return preset => {
      if (preset) {
        const selected = {clear: [], trapped: [1,2,4], default: [1]}[preset];
        boxes.forEach(input => { input.checked = selected.includes(+input.value); });
        if (preset === 'default') radios.find(input => input.value === '26').checked = true;
      }
      const neighbors = +radios.find(input => input.checked).value;
      const occupied = boxes.filter(input => input.checked).map(input => +input.value);
      const {route, length} = cube(neighbors, occupied);
      nodes.forEach((node, i) => {
        node.toggleAttribute('data-used', route.includes(i));
        node.toggleAttribute('data-blocked', occupied.includes(i));
      });
      const obstacles = occupied.map(i => labels[i]).join('、');
      const settings = neighbors + ' 邻接，' + (obstacles ? '障碍格 ' + obstacles : '没有障碍') + '。';
      if (!route.length) {
        return {settings, points:'', conclusion:'没有可行路径。',
          detail:'保留当前邻接规则，尝试移除一个障碍。空路径没有可比较的长度。'};
      }
      const conclusion = route.map(i => labels[i]).join(' → ') + '，' + (route.length - 1) +
        ' 步，共 ' + length.toFixed(2) + ' cm。';
      const detail = neighbors === 6 ? '每一步只能改变一个坐标，每次走 5 cm。'
        : !occupied.length ? '三个坐标同时变化，一步就能走完体对角线。'
        : '体对角线擦到障碍格。绕行比空地图直连多 ' + (length - 5 * Math.sqrt(3)).toFixed(2) + ' cm。';
      return {points:route.map(n => points[n]).join(' '), settings, conclusion, detail};
    };
  }

  function setupDisk(area, controls) {
    const input = controls.querySelector('[type=range]');
    return preset => {
      if (preset) input.value = preset;
      const r = input.valueAsNumber;
      const {limit, direct, detour, length} = disk(r);
      input.setAttribute('aria-valuetext', r + ' 厘米');
      controls.querySelector('[data-radius]').textContent = r + ' cm';
      area.querySelector('[data-limit]').setAttribute('r', limit * 1.3);
      const settings = '圆盘半径 ' + r + ' cm，膨胀后半径 ' + limit + ' cm。';
      const points = length === null ? '' : direct > 0 ? '30,90 290,90' : '30,90 160,25 290,90';
      const conclusion = length === null ? '原折线也与障碍相交，需要重新规划。'
        : (direct > 0 ? '从 A 直达 C' : '保留折点 B') + '，路线长 ' + length.toFixed(2) + ' cm。';
      const detail = '直连余量 ' + signed(direct,0) + '，折线余量 ' + signed(detour,2) + '。';
      return {points, settings, conclusion, detail};
    };
  }

  function setupSlot(area, controls) {
    const input = controls.querySelector('[type=range]');
    return preset => {
      if (preset) input.value = preset;
      const width = input.valueAsNumber;
      const {depth, gap, boundary, score} = slot(width);
      const left = 140 - 3 * width, right = 140 + 3 * width, bottom = 42 + 6 * depth;
      input.setAttribute('aria-valuetext', width + ' 毫米');
      controls.querySelector('[data-width]').textContent = width + ' mm';
      area.querySelector('[data-span]').setAttribute('d', `M${left} 22v12m0 -6H${right}m0 -6v12`);
      area.querySelector('[data-height]').setAttribute('d', `M254 42h12m-6 0V${bottom}m-6 0h12`);
      area.querySelector('[data-width-label]').textContent = width;
      const label = area.querySelector('[data-depth-label]');
      label.setAttribute('y', 48 + 3 * depth);
      label.textContent = depth.toFixed(2);
      const points = `32,42 ${left},42 ${left},${bottom} ${right},${bottom} ${right},42 248,42 248,222 32,222 32,42`;
      const settings = '槽宽 ' + width + ' mm，深度 ' + depth.toFixed(2) + ' mm。';
      const conclusion = gap > 0 ? '量规可通过，每侧横向余量 ' + gap.toFixed(1) + ' mm。'
        : gap === 0 ? '量规刚好接触两侧，横向余量为零。' : '量规与两侧各重叠 ' + (-gap).toFixed(1) + ' mm。';
      const detail = '边界距离 ' + boundary.toFixed(2) + ' mm，组合指标 ' + score.toFixed(2) + ' mm。';
      return {points, settings, conclusion, detail};
    };
  }

  function mount(area) {
    const controls = area.querySelector('.path-lab__controls');
    const output = area.querySelector('[data-route]');
    const initialize = {cube:setupCube, disk:setupDisk, slot:setupSlot}[area.dataset.pathLab];
    const calculate = initialize(area, controls);
    function render(preset) {
      const {points, settings, conclusion, detail} = calculate(preset);
      output.setAttribute('points', points);
      area.querySelector('[data-settings]').textContent = settings;
      area.querySelector('[data-conclusion]').textContent = conclusion;
      area.querySelector('[data-detail]').textContent = detail;
    }
    render();
    controls.addEventListener('input', () => render());
    controls.querySelectorAll('button').forEach(button =>
      button.addEventListener('click', () => render(button.dataset.preset)));
    controls.hidden = false;
  }

  if (typeof module !== 'undefined' && module.exports) module.exports = {cube, disk, slot};
  if (typeof document === 'undefined') return;
  for (const area of document.querySelectorAll('[data-path-lab]')) {
    // Keep the default figure and text intact when enhancement is unavailable.
    const original = area.cloneNode(true);
    try { mount(area); } catch { area.replaceWith(original); }
  }
})();
