#!/usr/bin/env node
// Cross-check every interactive setting against continuous closed-box contact
// and an independent all-pairs shortest path or the exact disk example.
const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const path = require('node:path');
const {cube, disk, slot} = require('../assets/js/path-lab.js');
const reference = JSON.parse(execFileSync('python3', ['-B', '-c', `
import json
from shortcut_check import ROUTE, disk_case, hit_box, origin_distance_sq

points = [tuple(10 * int(bool(i & bit)) for bit in (1,2,4)) for i in range(8)]
boxes = [(tuple(x-5 for x in p), tuple(x+5 for x in p)) for p in points]
touch = [[[k for k, box in enumerate(boxes) if hit_box(a,b,*box)] for b in points] for a in points]
disk_counts = []
for radius in range(56):
    try:
        disk_counts.append(len(disk_case(radius)))
    except ValueError:
        disk_counts.append(0)
print(json.dumps(dict(touch=touch, centers=points, disk_counts=disk_counts,
    distances=[float(origin_distance_sq(ROUTE[0], p))**0.5 for p in [ROUTE[2],ROUTE[1]]])))
`], {cwd:path.join(__dirname,'../content/posts/ai/algorithms/Astar/Astar-introduction'), encoding:'utf8'}));

const close = (a,b) => assert(Math.abs(a-b) < 1e-10, 'Expected ' + a + ' to equal ' + b);
let trials = 0, unreachable = 0;
for (let mask = 0; mask < 64; mask++) {
  const occupied = [1,2,3,4,5,6].filter(id => (mask & (1 << (id-1))) !== 0);
  for (const neighbors of [6,26]) {
    const {route,length} = cube(neighbors,occupied);
    const edge = reference.centers.map((a,i) => reference.centers.map((b,j) => {
      const distance = Math.hypot(...a.map((v,k) => v-b[k])) / 2;
      if ((neighbors===6 && distance>5) || reference.touch[i][j].some(k => occupied.includes(k))) return Infinity;
      return distance;
    }));
    const cost = edge.map(row => row.slice());
    for (let k=0;k<8;k++) for (let i=0;i<8;i++) for (let j=0;j<8;j++)
      cost[i][j] = Math.min(cost[i][j], cost[i][k]+cost[k][j]);
    if (!Number.isFinite(cost[0][7])) {
      assert.deepEqual(route, []);
      assert.equal(length, null);
      unreachable++;
    } else {
      assert.equal(route[0], 0);
      assert.equal(route.at(-1), 7);
      assert.equal(new Set(route).size, route.length);
      close(length, cost[0][7]);
      close(length, route.slice(1).reduce((sum,v,k) => sum + edge[route[k]][v], 0));
    }
    trials++;
  }
}
for (let r = 0; r < 56; r++) {
  const {limit,direct,detour,length} = disk(r);
  assert.equal(limit,40+r);
  close(direct,reference.distances[0]-limit);
  close(detour,reference.distances[1]-limit);
  const n = reference.disk_counts[r];
  if (!n) assert.equal(length,null);
  else close(length, n===2 ? 200 : Math.sqrt(50000));
}
for (const radius of [-1,0.5,56,NaN,Infinity,'0',null,true]) assert.throws(() => disk(radius));
const spans = JSON.parse(execFileSync('python3', ['-B',
  path.join(__dirname,'../content/posts/thesis/coacd/slot_geometry.py'),'--all'], {encoding:'utf8'}));
assert.equal(spans.length,17);
for (const row of spans) {
  const result=slot(row.width);
  for (const key of ['depth','boundary','gap','radius','score']) close(result[key],row[key]);
  close(row.width * result.depth * 8,1536);
}
for (const width of [7, 25, 12.1, NaN, Infinity, '8', null, true]) assert.throws(() => slot(width));
for (const cell of [0,7,-1,2.5,false,'3']) assert.throws(() => cube(6,[cell]));
assert.throws(() => cube(18,[]));
console.log('Matched', trials, 'cube configurations including', unreachable, 'unreachable cases, 56 disk radii and 17 slot widths.');
