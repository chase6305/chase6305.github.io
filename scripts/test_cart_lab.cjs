#!/usr/bin/env node
// Compare every slider stop against a closed form and an independent rollout.
const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const path = require('node:path');
const evaluate = require('../assets/js/cart-lab.js');
const primer = require('../assets/js/cart-primer.js');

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
  if (!closed) {
    // Independently rerun each rule after a small change of first speed.
    const second = [v => v, () => 1, v => (3 - v) / 2];
    const slopes = evaluate.speedSlopes(result);
    second.forEach((rule, i) => {
      const lossAt = v => (v + rule(v) - 3) ** 2 / 2;
      const h = 1e-3;
      near(slopes[i], (lossAt(k + h) - lossAt(k - h)) / (2 * h));
    });
  } else {
    const withOldSecond = 3 - 1.5 * (1 - k);
    near(result.sensorEnd, withOldSecond);
    near(withOldSecond - 2.25, 1.5 * (k - .5));
    near(result.end - withOldSecond, 3 * (1 - k) * (k - .5));
  }
  // The feedback endpoint is quadratic, so this remainder is exact on
  // both sides of k = .5. The open-loop endpoint is affine in the speed.
  const estimate = evaluate.estimateEnd(k, closed);
  near(estimate - end, closed ? 3 * (k - .5) ** 2 : 0);
  near(result.sensitivity, closed ? 6 - 6 * k : 2);
  assert(first >= 0 && first <= 4 && end >= 0 && end <= 4);
}
// The short course compares endpoints to a fixed starting run, whereas
// the full article compares live and replayed commands within the same run.
// Check both the values and the reader-facing signs in those two frames.
for (let i = 50; i <= 200; i++) {
  const compact = primer.run(i / 100);
  const long = evaluate(i / 100, false);
  near(compact.hold, long.end);
  near(compact.reset, long.replay);
  near(compact.sensor, long.sensorEnd);
  near(compact.half, long.sensorTravel);
  // Compare integer half-centimetres. A speed of 1.67 is just across the
  // point where the car closest to the line changes from A to B.
  const ticks = [4*i, 2*i+200, 300+i];
  const names = ['甲', '乙', '丙'];
  const far = names[ticks.indexOf(Math.max(...ticks))];
  const gaps = ticks.map(t => Math.abs(t-600));
  const close = names[gaps.indexOf(Math.min(...gaps))];
  const hit = gaps.includes(0);
  const ranking = compact.finish;
  if (i === 100) assert.match(ranking, /并排/);
  else {
    assert.equal(ranking.slice(0, 5), far + '跑得最远');
    assert.equal(ranking.split('，')[1], (far === close ? '也' : close) + (hit ? '正好到线。' : '离目标最近。'));
  }
  const text = compact['speed-change'];
  const differences = [...text.matchAll(/(多|少)走 ([\d.]+) 厘米/g)].map(([, sign, cm]) =>
    sign === '多' ? +cm : -cm);
  const dx = i - 100;
  assert.deepEqual(differences, dx ? [2*dx, dx, dx/2] : []);
  if (!dx) assert.match(text, /都在 2 米处/);
}
for (let i = 0; i <= 240; i++) {
  const compact = primer.feedback(i / 200);
  const long = evaluate(i / 200, true);
  near(compact.end, long.end);
  near(compact.loss, long.loss);
  // Compare three endpoints: two old gains, one new gain, two new gains.
  // Express changes in centimetres using the integer slider index.
  near(compact.intermediate, 1.5 + 1.5*i/200);
  near(compact.final, long.end);
  const shiftCm = label => {
    if (label === '终点不变') return 0;
    const parsed = label.match(/^再?(前|后)移 (\d+(?:\.\d{1,4})?) 厘米$/);
    assert(parsed, label);
    return (parsed[1] === '前' ? 1 : -1) * Number(parsed[2]);
  };
  assert.equal(shiftCm(compact.early), 3 * (i - 100) / 4);
  assert.equal(shiftCm(compact.late), 3 * (i - 100) * (200 - i) / 400);
  near(shiftCm(compact.early) + shiftCm(compact.late), (long.end - 2.25) * 100);
  const text = compact['gain-change'];
  const match = text.match(/(前|后)移了 ([\d.]+) 厘米/);
  if (i === 100) assert.match(text, /每秒走一半/);
  else {
    assert(match, text);
    // 3 - 3(1-k)^2 minus the 2.25 m endpoint, converted into cm.
    assert.equal((match[1] === '前' ? 1 : -1) * +match[2], (30000 - 3*(200-i)**2) / 400);
  }
}
console.log('Verified all 392 short-course settings and signed changes from the initial run.');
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
    const cm = evaluate.centimetres(rate, feedback);
    near(cm.end, 100 * after.end);
    near(cm.next, next * (feedback ? 1 : 100));
    near(cm.rawNext, feedback ? .5 + 225 * i : 100 + 2 * i);
    near(cm.scaledRate, feedback ? i / 1e6 : rate);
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
  // A finite move can lower the score even where its local derivative vanishes.
  const weight = Math.exp(-.5*(u-.01)**2) / Math.exp(-.5*u**2);
  assert(weight>.8 && weight<1.2);
  near(result.probe.next, u+.01);
  near(result.probe.gain, .01*path-.00005);
  near(result.probe.weight, weight);
  near(result.probe.change, result.advantage*weight-result.advantage);
  if (u===1 || u===0) assert((u===1 ? result.probe.gain : result.probe.change)<0);
  const pairs = [[result.path,path],[result.ratio,ratio],
    [result.pathAverage,(path+second[0])/2],[result.ratioAverage,(ratio+second[1])/2]];
  for (const [actual,expected] of pairs) assert(Math.abs(actual-expected) < 1e-7, u+' '+actual+' vs '+expected);
}
console.log('Verified 200 frame settings and 51 individual and paired policy contributions.');

// Python advances velocity, position and their derivatives at every step.
// The web calculator instead uses a single weighted sum per controller call.
const trials = JSON.parse(execFileSync('python3', ['-B', '-S', '-c', `
import json
from force_loop import rollout, closed_form, replay_commands, START, RATE
rows = []
for steps in range(1,101):
    before = rollout(START, steps)
    gain = START - RATE * before.gradient
    def values(result):
        return [result.x, result.dx, result.gradient, abs(3-result.x)]
    rows.append([steps, gain, replay_commands(steps), values(before), values(rollout(gain, steps)),
                 values(closed_form(START)), values(closed_form(gain))])
print(json.dumps(rows))
`], {cwd: path.join(directory,'../analytic-policy-gradient'), encoding: 'utf8'}));
assert.equal(trials.length, 100);
for (const [steps, gain, [x1, force, fixed, feedback], ...expected] of trials) {
  const result = evaluate.forceLoop(steps);
  near(result.before.firstX, x1);
  near(result.before.nextForce, force);
  near(result.fixedX, fixed);
  near(result.before.x, feedback);
  assert.equal(fixed > 3, steps < 7);
  assert.equal(result.before.x > 3, steps < 6);
  near(result.gain, gain);
  for (const [i, key] of ['before','after','reference','replay'].entries()) {
    const actual = result[key];
    for (const [index, field] of ['x','dx','gradient','gap'].entries()) {
      near(actual[field], expected[i][index]);
    }
  }
  assert(result.before.dx > 0);
  assert(result.after.gap < result.before.gap);
  assert.equal(result.replay.gap < result.reference.gap, steps >= 6);
}
console.log('Verified 100 held-force updates and independent exact replays.');

// Obtain the gain from the actual CSV, not from the browser's numeric literal.
const periods = JSON.parse(execFileSync('python3', ['-B','-S','-c',`
import json
from pathlib import Path
from sample_period import read_gains, factors, split_euler
kp = read_gains(Path('velocity.csv'))['full'][0]
print(json.dumps([[n, h, *split_euler(kp,h,n), factors(kp,h)[0], factors(kp,h/n)[0]**n]
                  for h in (.4,.5) for n in range(1,65)]))
`], {cwd:path.join(directory,'../analytic-policy-gradient'), encoding:'utf8'}));
assert.equal(periods.length, 128);
for (const [steps, duration, ...values] of periods) {
  const result = evaluate.periodComparison(steps, duration);
  for (const [i, key] of ['held','refreshed','heldExact','refreshedExact'].entries()) {
    near(result[key], values[i]);
  }
  assert.equal(result.refreshedExact > 0, steps > 1);
  assert.equal(Math.abs(result.heldExact) > 1, duration === .5);
}
console.log('Verified 128 control schedules against CSV-derived closed forms.');

// The Python replay finds both collisions by bisection, and uses the mean
// speed over the flight. Contrast predictions with finite 1 mm lifts.
const cameras = JSON.parse(execFileSync('python3', ['-B', '-S', '-c', `
import json
from gradient_check import camera_pair, replay_bounce, central
rows = []
for k in range(550,1251):
    t = k/1000
    at_release = lambda h: replay_bounce(h,t)
    at_ground = lambda h: replay_bounce(h,t,delay=t-.5)
    rows.append((t,at_release(1.25),*camera_pair(t),
                 central(at_release,1.25),central(at_ground,1.25)))
print(json.dumps(rows))
`], {cwd: directory, encoding:'utf8'}));
assert.equal(cameras.length, 701);
for (const [time, height, release, ground, total, speed] of cameras) {
  const trial = evaluate.bounce(time);
  near(trial.delay, time - .5);
  near(trial.height, height);
  near(trial.velocity, 9 - 10*time);
  near(trial.release, release);
  near(trial.ground, ground);
  assert(Math.abs(trial.total-total) < 1e-8);
  assert(Math.abs(trial.speed-speed) < 1e-8);
  near(trial.timing, 2*time - 1.8);
  near(trial.speed + trial.timing, trial.total);
  assert(trial.ground > 0);
  assert.equal(trial.release < 0, time <= .722);
}
assert(evaluate.bounce(.7223).total > 0 && evaluate.bounce(.7223).release < 0);
console.log('Verified 701 shutter times for both cameras and both derivative paths.');

// Compare all 100 standard errors with direct density-weighted integration.
// Both methods use the same independent draws and exact population baseline.
const targets = JSON.parse(execFileSync('python3', ['-B', '-S', '-c', `
import target_width as tw, json
from statistics import NormalDist
cdf = NormalDist().cdf
rows = []
for w in tw.WIDTHS:
    r = tw.integrate(w)
    for n in tw.BATCHES:
        a,b = [cdf(t)-cdf(t-0.01) for t in (1-w,1+w)]
        rows.append([w,n,r.baseline,r.mean,*r.standard_errors(n),a,b,(1-a-b)**n])
print(json.dumps(rows))
`], {cwd: path.join(directory,'../analytic-policy-gradient'), encoding:'utf8'}));
assert.equal(targets.length, 100);
for (const [width,batch,baseline,mean,apg,ppo,enter,leave,untouched] of targets) {
  const gate = evaluate.gateCrossings(width,batch);
  near(gate.enter, enter);
  near(gate.leave, leave);
  near(gate.untouched, untouched);
  const t = evaluate.targetWidth(width,batch);
  for (const [actual,value] of [[t.baseline,baseline],[t.mean,mean],[t.apg,apg],[t.ppo,ppo]]) {
    near(actual,value);
  }
  assert.equal(t.apg<t.ppo, width>=1.1);
  if (batch===128) {
    const smaller = evaluate.targetWidth(width,32);
    near(smaller.mean,t.mean);
    near(smaller.apg,2*t.apg);
    near(smaller.ppo,2*t.ppo);
  }
}
console.log('Verified 20 target widths and 5 batch sizes against numerical integration.');
