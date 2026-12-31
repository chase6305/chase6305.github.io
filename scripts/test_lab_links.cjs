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

// A decimal or negative slider encodes the value the reader sees. Do not let
// the browser clamp a typo, round a finer time to the nearest tick, or silently
// restore half a snapshot. Test every selectable number in the two articles.
const previous = valid, previousBad = invalid;
for (const [id,name,scale,from,to,increment] of [
  ['cart-speed','speed',100,0,200,1],
  ['cart-gain','gain',1000,0,1300,5],
  ['speed-step','rate',100,0,60,1],
  ['gain-step','rate',100,0,60,1],
  ['cart-arrival','thrust',100,150,300,5],
  ['cart-brake','brake',100,0,100,1],
  ['cart-vote','action',10,-20,30,1],
  ['bounce','time',1000,550,1250,1],
  ['force-loop','steps',1,1,100,1],
  ['cart-frame','steps',1,1,100,1],
]) {
  const schema = spec(id,[{name,min:from/scale,max:to/scale,step:increment/scale}]);
  const frame = id === 'cart-frame';
  if (frame) schema.choices = [{name:'balanced', options:['0','1']}];
  for (let n=from;n<=to;n+=increment) {
    for (const balanced of frame ? ['0','1'] : [null]) {
      const values = {[name]:String(n/scale)};
      if (frame) values.balanced = balanced;
      check(schema,{lab:id,...values,from:'other'},values);
    }
  }
  for (const value of [String((from-1)/scale),String((to+1)/scale),String((from+.1)/scale),
    '0.7223','0.6000000000000001','2.05e-1','-0','01','-01','1.00',' .9','+1','ｘ','','NaN']) {
    check(schema,{lab:id,[name]:value,...(frame?{balanced:'0'}:{})},null);
  }
  if (frame) {
    for (const balanced of ['true','2','',null])
      check(schema,{lab:id,steps:'2',...(balanced===null?{}:{balanced})},null);
  }
}
for (const [id,options] of Object.entries({
  damping:{b:['1','0.5','1.4','1.9','2','2.1'], k:['2','1','3','6','12','24'], n:['1','2','4','16','64']},
  apg:{theta:['-0.5','-1','-0.8','-0.3','0','0.2'],target:['1','0','0.5','1.5'],rate:['0.1','0.01','0.5','1']},
  impact:{distance:['102','95','97','98','99','100','101','103','105','107'],radius:['5','1','2','3','10']},
  clipping:{mu:['0.3','-0.5','-0.3','-0.1','0','0.1','0.2','0.31','0.4','0.5'],width:['0.2','0.1','0.3','0.4']},
})) {
  const choices = Object.entries(options).map(([name,values])=>({name,options:values}));
  const schema = {...spec(id,[]),choices};
  let variants = [{}];
  for (const [name,values] of Object.entries(options))
    variants = variants.flatMap(item=>values.map(value=>({...item,[name]:value})));
  for (const values of variants) check(schema,{lab:id,...values},values);
  for (const name of ['lab',...Object.keys(options)]) {
    const query = new URLSearchParams({lab:id,...variants[0]});
    query.append(name,query.get(name));
    check(schema,query,null);
    query.delete(name);
    check(schema,query,null);
    query.set(name,'0.1234567');
    check(schema,query,null);
  }
}
const targetWidth = {
  ...spec('target-width', [{name:'width',min:0.1,max:2,step:0.1}]),
  choices:[{name:'batch',options:['1','8','32','128','512']}],
};
for (const batch of targetWidth.choices[0].options) {
  for (let i=1;i<=20;i++) {
    const width=String(i/10);
    check(targetWidth,{lab:targetWidth.id,width,batch},{width,batch});
  }
  for (const width of ['0','0.01','2.1','1e-1','-1','0.30000000000000004','1.25','']) {
    check(targetWidth,{lab:targetWidth.id,width,batch},null);
  }
}
for (const batch of ['0','2','8.0','08','-1','1000','']) {
  check(targetWidth,{lab:targetWidth.id,width:'1',batch},null);
}
check(targetWidth,'lab=target-width&width=0.5',null);
check(targetWidth,'lab=target-width&width=0.5&batch=8&batch=128',null);

const period = spec('control-period',[{name:'steps',min:1,max:64,step:1}]);
period.choices = [{name:'duration',options:['0.4','0.5']}];
for (const duration of period.choices[0].options) {
  for (let i=1;i<=64;i++) {
    const values = {steps:String(i),duration};
    check(period,{lab:period.id,...values},values);
  }
  for (const steps of ['0','65','1.5','01']) check(period,{lab:period.id,duration,steps},null);
}
for (const duration of ['0.3','0.40','1','']) check(period,{lab:period.id,duration,steps:'2'},null);
check(period,'lab=control-period&steps=2',null);
check(period,'lab=control-period&steps=2&duration=0.4&duration=0.5',null);
console.log('Validated',valid-previous,'physics settings and rejected',invalid-previousBad,'malformed ones.');
