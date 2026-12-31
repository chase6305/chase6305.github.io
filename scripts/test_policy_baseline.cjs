#!/usr/bin/env node
// Check the baseline, state frequencies and PPO-Clip against exact
// probabilities and complete trajectories, without an RL environment.
const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const path = require('node:path');
const {compare, compareRatio, compareRoute} = require('../assets/js/policy-baseline.js');
const {readSettings} = require('../assets/js/lab-share.js');

const examples = path.resolve(__dirname, '../content/posts/rl');
const expected = JSON.parse(execFileSync('python3', ['-B', '-S', '-c', `
import json
from policy_baseline import compare
from ppo_clip import compare as clip
print(json.dumps([[*compare(k), clip(k)] for k in range(1, 100)], default=float))
`], {cwd: examples, encoding: 'utf8'}));
const spec = {id: 'policy-baseline', ranges: [{name: 'right', min: 1, max: 99}], cells: []};
const restore = right => readSettings(new URLSearchParams({lab: spec.id, right}), spec);
const exact = n => Number(n.toFixed(8));

assert.equal(expected.length, 99);
for (const [i, [value, raw, centered, equalBase, equal, clip]] of expected.entries()) {
  const percent = i + 1;
  const actual = compare(percent);
  assert.deepEqual(restore(percent), {right: String(percent)});
  assert.equal(exact(actual.value), value);
  assert.equal(exact(actual.equalBase), equalBase);
  for (const [column, row] of [[actual.raw, raw], [actual.centered, centered], [actual.equal, equal]]) {
    assert.deepEqual([column.left, column.right, column.mean, column.variance].map(exact), row);
  }
  assert.equal(actual.centered.variance > actual.raw.variance, percent >= 84);
  const [left, right, outside, reduced, mean, lo, hi] = clip;
  const pair = compareRatio(percent);
  const settings = {id:'ppo-ratio', ranges:spec.ranges, cells:[]};
  assert.deepEqual(readSettings(new URLSearchParams({lab: settings.id, right: percent}), settings),
    {right:String(percent)});
  for (const [item, row] of [[pair.left, left], [pair.right, right]]) {
    assert.deepEqual([item.ratio, item.raw, item.score].map(exact), row);
    assert.equal(exact(item.capped), Math.sign(row[1]) * Math.max(0.8, Math.min(row[0], 1.2)));
  }
  assert.deepEqual([pair.outside, pair.reduced, exact(pair.mean)], [outside, reduced, mean]);
  if (percent > 1) assert.equal(exact(100 * (pair.mean - compareRatio(percent - 1).mean)), lo);
  if (percent < 99) assert.equal(exact(100 * (compareRatio(percent + 1).mean - pair.mean)), hi);
}
for (const bad of [null, '50', true, NaN, Infinity, -1, 0, 100, 3.5]) {
  assert.throws(() => compare(bad), RangeError);
  assert.throws(() => compareRatio(bad), RangeError);
}
for (const bad of ['', '1.0', '050', '50%', '５', '90 ', 0, 2.5, 100]) {
  assert.equal(restore(bad), null);
}
assert.equal(readSettings(new URLSearchParams('lab=policy-baseline&right=50&right=90'), spec), null);
const paths = JSON.parse(execFileSync('python3', ['-B', '-S', '-c', `
import json
from route_change import compare
print(json.dumps([compare(k) for k in range(76)], default=float))
`], {cwd: examples, encoding: 'utf8'}));
const routeSpec = {id:'route-change', ranges:[{name:'shift',min:0,max:75}], cells:[]};
const replay = shift => readSettings(new URLSearchParams({lab:routeSpec.id, shift}), routeSpec);
assert.equal(paths.length, 76);
for (const [i, path] of paths.entries()) {
  const {lower, scan, fork, oldStation, newStation, predicted, actual, score} = compareRoute(i);
  assert.deepEqual([lower, scan], [25+i,75-i]);
  assert.deepEqual([fork, oldStation, newStation, predicted, actual, 0.75, score].map(exact), path);
  assert.deepEqual(replay(i), {shift:String(i)});
}
for (const bad of [null, '50', true, NaN, Infinity, -1, 76, 3.5]) {
  assert.throws(() => compareRoute(bad), RangeError);
}
for (const bad of ['', '00', '3.0', '-1', '76', '34%', ' 4', '０']) assert.equal(replay(bad), null);
assert.equal(readSettings(new URLSearchParams('lab=route-change&shift=34&shift=33'),routeSpec), null);
console.log('Verified 99 policies, 76 route changes, 99 PPO candidates, one-sided slopes, moments and restored links.');
