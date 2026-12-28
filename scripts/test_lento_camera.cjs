#!/usr/bin/env node
// Cross-check the article's browser camera against its metric Python example.
const assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const path = require("node:path");
const {world, measure} = require("../assets/js/lento-camera.js");

const inputs = [];
for (const u of [16, 255, 256, 306, 316, 495]) {
  for (const v of [16, 231, 256, 495]) {
    for (const depth of [300, 377, 600, 800]) {
      for (const half of [false, true]) inputs.push([u, v, depth, half]);
    }
  }
}
const python = execFileSync("python3", ["-B", "-S", "-c", `
import json, sys
from lento_checks import world
points = [world(u, v, mm / 1000, 0.5 if half else 0)
          for u, v, mm, half in json.load(sys.stdin)]
json.dump(points, sys.stdout)
`], {cwd: path.join(__dirname, "../content/posts/ai/lento-1"), input: JSON.stringify(inputs)});
const meters = JSON.parse(python);
assert.equal(meters.length, inputs.length);
for (const [index, args] of inputs.entries()) {
  const {surface: result, approachZ, span, halfStep} = measure(...args);
  assert.equal(result.length, 3);
  const [u, v, depth, half] = args;
  const other = meters[index + (half ? -1 : 1)];
  const sign = half ? 1 : -1;
  assert.ok(Math.abs((meters[index][0] - other[0]) * 1000 - sign * halfStep) < 1e-9);
  assert.ok(Math.abs((meters[index][1] - other[1]) * 1000 + sign * halfStep) < 1e-9);
  assert.equal(meters[index][2], other[2]);
  assert.ok(Math.abs(approachZ - 1000 * (meters[index][2] + 0.05)) < 1e-9);
  const nearby = world(u + 10, v, depth, half);
  assert.ok(Math.abs(span - (nearby[0] - result[0])) < 1e-9);
  for (const [i, mm] of result.entries()) {
    assert.ok(Math.abs(mm - 1000 * meters[index][i]) < 1e-9, [args, i, mm]);
  }
}
assert.deepEqual(world(306, 231, 600, false), [460, 130, 200]);
assert.deepEqual(world(306, 231, 600, true), [460.6, 129.4, 200]);
console.log(inputs.length + " Lento camera examples passed");
