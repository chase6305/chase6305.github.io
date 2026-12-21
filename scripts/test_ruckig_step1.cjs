// node scripts/test_ruckig_step1.cjs [--ruckig]
// PYTHON may point to an isolated interpreter with ruckig==0.19.4.
const assert = require('node:assert/strict');
const path = require('node:path');
const {execFileSync} = require('node:child_process');
const {profile, paths} = require('../assets/js/ruckig-step1.js');

const compareLibrary = process.argv.includes('--ruckig');
const cases = JSON.parse(execFileSync(process.env.PYTHON || 'python3', ['-B', '-c', `
import json, random, sys
from ruckig_step1 import Case, plan, shortest_time
library = sys.argv[1] == 'true'
if library:
    import ruckig
rng = random.Random(1215)
inputs = [(rng.randint(1, 10000) / 1000, rng.randint(10, 300) / 100) for _ in range(256)]
for v in (.1, .32, .49, .5, .51, 1, 2, 3):
    dv = v*(2*v)**.5 if v <= .5 else v*(v+.5)
    for d in (0, .001, .256, .499, .5, .501, .896, 3, 5, 8, 10, dv-.001, dv, dv+.001):
        if d <= 10:
            inputs.append((d,v))
rows = []
for d,v in inputs:
    t = shortest_time(d,v)
    if library:
        traj = plan(ruckig,[Case(d,0,0,(),v)])
        if abs(traj.duration-t)>1e-9:
            raise AssertionError((d,v,t,traj.duration))
    rows.append((d,v,t))
print(json.dumps(rows))
`, String(compareLibrary)], {
  cwd: path.join(__dirname, '../content/posts/trajectory/ruckig'),
  timeout: 20000, encoding: 'utf8'
}));

function near(got, expected) {
  assert.ok(Math.abs(got - expected) < 1e-9, got + ' != ' + expected);
}
for (const [distance, limit, duration] of cases) {
  const p = profile(distance, limit);
  near(p.duration, duration);
  assert.equal(p.times.length, 7);
  let t = 0, x = 0, v = 0, a = 0, peak = 0, amplitude = 0;
  const graph = paths(p);
  assert(!/NaN|Infinity/.test(graph.velocity + graph.acceleration));
  const speed = graph.velocity.split('Q').slice(1);
  const acc = graph.acceleration.split('L').slice(1);
  for (const [index, dt] of p.times.entries()) {
    assert(dt >= 0);
    if (!dt) continue;
    const j = [2,0,-2,0,-2,0,2][index];
    const [cx,cy,ex,ey] = speed.shift().split(' ').map(Number);
    const [ax,ay] = acc.shift().split(' ').map(Number);
    near(cx, 600 * (t + dt/2) / duration);
    // Compare the Bézier midpoint with the independent constant-jerk integral.
    const mid = (86 - 80*v/p.speed + 2*cy + ey)/4;
    near(mid, 86 - 80*(v + a*dt/2 + j*dt*dt/8)/p.speed);
    x += v*dt + a*dt*dt/2 + j*dt**3/6;
    v += a*dt + j*dt*dt/2;
    a += j*dt;
    t += dt;
    near(ex, 600*t/duration);
    near(ax, ex);
    near(ey, 86 - 80*v/p.speed);
    near(ay, 68 - 62*a/p.acceleration);
    peak = Math.max(peak, v);
    amplitude = Math.max(amplitude, Math.abs(a));
  }
  near(t, duration); near(x, distance); near(v, 0); near(a, 0);
  near(p.speed, peak); near(p.acceleration, amplitude);
  assert(peak <= limit + 1e-10 && amplitude <= 1 + 1e-10);
  assert.equal(speed.length + acc.length, 0);
}
for (const [distance, limit, hold, cruise] of [
  [.5, 2, 0, 0], [5, 2, 1.5, 0], [.256,.32,0,0], [.896,.32,0,2], [8,2,1.5,1.5]
]) {
  const {times} = profile(distance,limit);
  near(times[1], hold); near(times[3], cruise);
}
for (const bad of [NaN, Infinity, -1, undefined, null, '2', 11]) {
  assert.throws(() => profile(bad, 2), RangeError);
  assert.throws(() => profile(1, bad), RangeError);
}
// Exhaust the actual slider grid. This checks identities, not 2.9 million library calls.
let gridCases = 0, maxDistanceError = 0;
for (let k = 10; k <= 300; ++k) {
  const limit = k / 100;
  let last = -1;
  for (let mm = 0; mm <= 10000; ++mm) {
    const distance = mm / 1000;
    const p = profile(distance, limit);
    const [r, b, , c] = p.times;
    const error = Math.abs(2*r*(r+b)*(2*r+b+c) - distance);
    if (!(r >= 0 && b >= 0 && c >= 0 && p.duration > last &&
          p.speed <= limit + 1e-11 && p.acceleration <= 1 + 1e-11 && error < 1e-10)) {
      assert.fail(JSON.stringify({distance, limit, p, error}));
    }
    maxDistanceError = Math.max(error, maxDistanceError);
    last = p.duration;
    gridCases++;
  }
}
console.log({cases: cases.length, library: compareLibrary, gridCases, maxDistanceError});
