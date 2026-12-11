#!/usr/bin/env node
// Independent oracle: distance between points on a unit circle and numerical slopes.
const assert = require('node:assert/strict');
const {calculate} = require('../assets/js/grasp-angle.js');
const rad = Math.PI / 180;

function reference(theta, delta, swap) {
  const x = Math.cos(theta);
  const y = Math.sin(theta);
  // The targets on the circle are (1, 0) and optionally (-1, 0).
  let error = Math.atan2(Math.abs(y), x);
  if (swap) error = Math.min(error, Math.atan2(Math.abs(y), -x));
  const core = Math.min(error, delta);
  return {error, cost: core * (error - core / 2)};
}

let cases = 0;
for (let angle = -180; angle <= 180; angle++) {
  for (const delta of [1, 5, 30]) {
    for (const swap of [false, true]) {
      const result = calculate(angle, delta, swap);
      const theta = angle * rad;
      const expected = reference(theta, delta * rad, swap);
      assert.ok(Math.abs(result.degrees * rad - expected.error) < 1e-14);
      assert.ok(Math.abs(result.cost - expected.cost) < 1e-14);
      const step = 1e-6;
      const below = reference(theta - step, delta * rad, swap).cost;
      const above = reference(theta + step, delta * rad, swap).cost;
      if (Math.abs(angle) === (swap ? 90 : 180)) {
        assert.equal(result.slope, null);
        assert.ok(below < expected.cost && above < expected.cost);
      } else {
        assert.ok(Number.isFinite(result.slope));
        // At the Huber join the second derivative changes.
        assert.ok(Math.abs(result.slope - (above - below) / (2 * step)) < 3e-7);
      }
      cases++;
    }
  }
}
console.log('Validated angle, Huber cost and derivative for all ' + cases + ' selectable settings.');
