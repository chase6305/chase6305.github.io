#!/usr/bin/env node
// Compare every slider stop against a closed form and an independent rollout.
const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const path = require('node:path');
const evaluate = require('../assets/js/cart-lab.js');

const directory = path.join(__dirname, '../content/posts/robotics/dynamics/differentiable-simulation');
const rows = JSON.parse(execFileSync('python3', ['-B', '-S', '-c', `
import cart, json
print(json.dumps([[closed, i*step, *cart.cart(i*step, closed)]
                  for closed, n, step in [(False, 200, .01), (True, 260, .005)]
                  for i in range(n+1)]))
`], {cwd: directory, encoding:'utf8'}));
const near = (a, b) => assert(Math.abs(a - b) < 1e-10, String(a) + ' vs ' + b);
assert.equal(rows.length, 462);
for (const [closed, k, first, end, loss, slope] of rows) {
  const result = evaluate(k, closed);
  for (const [name, expected] of Object.entries({first, end, loss, slope})) near(result[name], expected);
  near(result.loss, closed ? 4.5 * (1 - k) ** 4 : 2 * (k - 1.5) ** 2);
  near(result.slope, closed ? -18 * (1 - k) ** 3 : 4 * (k - 1.5));
  near(result.replay - result.end, closed ? 3 * k * (k - .5) : 1 - k);
  assert(first >= 0 && first <= 4 && end >= 0 && end <= 4);
}
for (const [closed, start, next] of [[false, 1, 1.2], [true, .5, .725]]) {
  const initial = evaluate(start, closed);
  near(start - .1 * initial.slope, next);
  assert(evaluate(next, closed).loss < initial.loss);
}
// Closed-form endpoint errors after a single gradient descent step.
for (const feedback of [false, true]) {
  for (let i = 0; i <= 60; i++) {
    const rate = i / 100;
    const {next, after, before} = evaluate.oneStep(rate, feedback);
    const error = feedback ? -3 * (.5 - 2.25 * rate) ** 2 : 4 * rate - 1;
    near(after.end, 3 + error);
    near(after.loss, error ** 2 / 2);
    near(after.first, feedback ? 3 * next : next);
    near(before.loss, feedback ? .28125 : .5);
    assert(after.end >= 0 && after.end <= 5);
  }
}
near(evaluate.oneStep(.25, false).after.loss, 0);
near(evaluate.oneStep(.5, false).after.loss, .5);
near(evaluate.oneStep(.25, true).after.end, 2.98828125);
near(evaluate.oneStep(.6, true).after.end, .8325);
console.log('Verified 462 trajectory settings and 122 learning-rate settings.');

// Integrate by two half-second steps per command. This oracle has no
// endpoint constraint shortcut and evaluates a policy at its current speed.
function drive(first, second) {
  let x = 0, v = 0;
  for (const command of [() => first, second]) {
    const a = command(v);
    for (let i = 0; i < 2; i++) {
      x += v / 2 + a / 8;
      v += a / 2;
    }
  }
  return {x, v, cost: ((x - 3) ** 2 + v ** 2) / 2};
}
for (let i = 30; i <= 60; i++) {
  const thrust = i / 20;
  const result = evaluate.stopping(thrust, false);
  const {x,v} = drive(thrust, () => result.force);
  near(result.arrival, x);
  near(x, 3);
  near(result.final, v);
  near(result.speed, thrust);
  near(result.middle, thrust / 2);
}
const brake = r => drive(2, speed => -r * speed);
for (let i = 0; i <= 100; i++) {
  const r = i / 100;
  const result = evaluate.stopping(r, true);
  const {x,v,cost} = brake(r);
  near(result.arrival, x);
  near(result.final, v);
  near(result.positionLoss, r ** 2 / 2);
  near(result.total, cost);
  // Use the smooth unconstrained formula on both sides of the endpoints.
  const h = 1e-4;
  near(result.derivative, (brake(r+h).cost - brake(r-h).cost) / (2*h));
  assert(result.total >= .4 - 1e-10);
}
near(evaluate.stopping(.8,true).derivative,0);
near(evaluate.stopping(.8,true).total,.4);
near(evaluate.stopping(.79,true).total,.40025);
near(evaluate.stopping(.81,true).total,.40025);
console.log('Verified 31 equal-position trajectories and 101 braking settings.');

// Independently integrate the two end rectangles and the exact ramp.
for (let steps = 1; steps <= 100; steps++) {
  for (const balanced of [false, true]) {
    const {speed, thrust, distance, extra} = evaluate.frame(steps, balanced);
    const a = balanced ? 0 : 2;
    near(thrust, a + 1);
    near(speed, 1 + .1*a);
    for (let i = 0; i < 3; i++) {
      const response = .5 + (i-1) / (2*steps);
      near(distance[i], 10 + a*response);
      near(extra[i], response);
    }
  }
}
// Check both objective derivatives numerically, before either policy moves.
function slopes(u) {
  const reward = x => -.5 * (x - 1) ** 2;
  const advantage = reward(u) + 1;
  const policy = mu => {
    const ratio = Math.exp(-.5*((u-mu)**2-u**2));
    return Math.min(advantage*ratio, advantage*Math.max(.8, Math.min(1.2, ratio)));
  };
  const delta = 1e-5;
  const diff = fn => (fn(delta)-fn(-delta))/(2*delta);
  return [diff(mu => reward(u+mu)), diff(policy)];
}
const second = slopes(-1);
for (let i = -20; i <= 30; i++) {
  const u = i/10;
  const result = evaluate.contributions(u);
  const [path, ratio] = slopes(u);
  const pairs = [[result.path,path],[result.ratio,ratio],
    [result.pathAverage,(path+second[0])/2],[result.ratioAverage,(ratio+second[1])/2]];
  for (const [actual,expected] of pairs) assert(Math.abs(actual-expected) < 1e-7, u+' '+actual+' vs '+expected);
}
console.log('Verified 200 frame settings and 51 individual and paired policy contributions.');
