#!/usr/bin/env node
// The same public coordinates appear in the article, diagram and shared URL.
const assert = require('node:assert/strict');
const {readSettings} = require('../assets/js/lab-share.js');

const spec = (id, ranges) => ({id, ranges, cells:[], neighbors:[], half:false});
const camera = {...spec('camera', [{name:'u', min:16, max:495}, {name:'v', min:16, max:495},
  {name:'depth', min:300, max:800}]), half:true};
const grid = {...spec('grid', []), cells:['100','010','001','110','101','011'], neighbors:['6','26']};
const slot = spec('slot', [{name:'width', min:8, max:24}]);
const disk = spec('shortcut', [{name:'radius', min:0, max:55}]);
let valid = 0, invalid = 0;
function check(schema, input, expected) {
  const params = new URLSearchParams(input);
  const before = params.toString();
  assert.deepEqual(readSettings(params,schema),expected,before);
  assert.equal(params.toString(),before);
  if (expected) valid++;
  else invalid++;
}

for (const schema of [slot,disk]) {
  const {name,min,max} = schema.ranges[0];
  for (let v=min;v<=max;v++) check(schema,{lab:schema.id,[name]:v},{[name]:String(v)});
  for (const v of ['',-1, min-1, max+1,' 10','010','10.0','1e1','0xA','∞','１０','NaN'])
    check(schema,{lab:schema.id,[name]:v},null);
}
for (const neighbors of grid.neighbors) for (let mask=0;mask<64;mask++) {
  const cells=grid.cells.filter((_,i)=>mask & (1<<i));
  check(grid,{lab:'grid',neighbors,blocked:cells.join('-')||'none'},{cells,neighbors});
}
for (const blocked of ['','100-100','000','111','11','100-','100--001','100,010','none-010','1','101-001-111'])
  check(grid,{lab:'grid',neighbors:26,blocked},null);
for (const neighbors of [0,'06',18,'26.0','']) check(grid,{lab:'grid',neighbors,blocked:'none'},null);
for (const u of ['16','256','306','495']) for (const v of ['16','231','495'])
  for (const depth of ['300','377','600','800']) for (const half of ['0','1']) {
    const values={u,v,depth,half};
    check(camera,{lab:'camera',...values,utm_source:'discard-me'},values);
  }
for (const [key,value] of [['u',496],['v',15],['depth',299],['depth',801],['half',2],['half','true']])
  check(camera,{lab:'camera',u:306,v:231,depth:600,half:0,[key]:value},null);
for (const [schema,settings] of [
  [camera,{u:316,v:231,depth:600,half:1}], [grid,{neighbors:6,blocked:'100-010'}],
  [slot,{width:10}], [disk,{radius:9}]
]) {
  const fields={lab:schema.id,...settings};
  for (const key of Object.keys(fields)) {
    const query = new URLSearchParams(fields);
    query.append(key,fields[key]);
    check(schema,query,null);
    query.delete(key);
    check(schema,query,null);
  }
  check(schema,{...fields,lab:'another'},null);
}
console.log('Validated', valid, 'settings and rejected', invalid, 'malformed links');
