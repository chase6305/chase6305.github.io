#!/usr/bin/env node
// Keyboard, data-to-figure mapping, static fallback and native paper output.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {execFileSync} = require('node:child_process');
const {connect} = require('./lib/browser.cjs');
const {cube, disk, slot} = require('../assets/js/path-lab.js');

async function check() {
  const [base, port, output] = process.argv.slice(2);
  fs.mkdirSync(output,{recursive:true});
  const b = await connect(Number(port));
  const {cdp, evaluate, key} = b;
  const report = {layouts:[], documents:[], configurations:0, exceptions:b.exceptions};
  const articles = [['cube','ai/algorithms/astar/astar-cpp'],['disk','ai/algorithms/astar/astar-introduction'],
                    ['slot','thesis/coacd']];
  const get = selector => 'lab.querySelector(' + JSON.stringify(selector) + ')';
  const activate = async selector => {
    await evaluate(get(selector) + '.focus()');
    await key(' ', 'Space', 32);
    assert(await evaluate('document.activeElement === ' + get(selector)));
  };
  async function interactive(type) {
    if (type==='cube') {
      const states = await evaluate(`(() => {
        const result=[];
        for (const radio of lab.querySelectorAll('input[type=radio]')) {
          radio.click();
          for (let mask=0;mask<64;mask++) {
            const occupied=[];
            for (const input of lab.querySelectorAll('input[type=checkbox]')) {
              const v=Number(input.value), active=!!(mask & (1 << (v-1)));
              if (active!==input.checked) input.click();
              if (active) occupied.push(v);
            }
            const points = [...lab.querySelector('[data-route]').points];
            const nodes = [...lab.querySelectorAll('[data-node]')];
            const route=points.map(p=>nodes.findIndex(el=>{
              const m=el.transform.baseVal.getItem(0).matrix;
              return m.e===p.x && m.f===p.y;
            }));
            const blocked=nodes.filter(e=>e.hasAttribute('data-blocked')).map(e=>Number(e.dataset.node));
            result.push({neighbors:Number(radio.value),occupied,blocked,route,
              text:lab.querySelector('[data-conclusion]').textContent});
          }
        }
        return result;
      })()`);
      assert.equal(states.length,128);
      for (const row of states) {
        const expected = cube(row.neighbors,row.occupied);
        assert.deepEqual(row.route,expected.route);
        assert.deepEqual(row.blocked,row.occupied.slice().sort());
        assert(row.text.includes(expected.length === null ? '没有可行路径' : expected.length.toFixed(2)+' cm'));
      }
      report.configurations += states.length;
      await activate('[data-preset="default"]');
      await activate('[type=checkbox][value="1"]');
      assert.match(await evaluate(get('[data-conclusion]')+'.textContent'), /8\.66 cm/);
      await activate('[type=radio][value="6"]');
      assert.match(await evaluate(get('[data-conclusion]')+'.textContent'), /15\.00 cm/);
      await activate('[data-preset="trapped"]');
      assert.equal(await evaluate(get('[data-route]')+'.points.length'),0);
      await activate('[data-preset="clear"]');
      assert.equal(await evaluate(get('[data-route]')+'.points.length'),4);
    } else if (type==='slot') {
      const rows=await evaluate(`(() => {
        const input=lab.querySelector('input');
        return Array.from({length:17}, (_,i)=>{
          input.value=i+8;
          input.dispatchEvent(new Event('input',{bubbles:true}));
          const svg=lab.querySelector('svg').viewBox.baseVal;
          const labels=[...lab.querySelectorAll('svg text')];
          const clipped=labels.some(el=>{
            const box=el.getBBox();
            return box.x<0 || box.y<0 || box.x+box.width>svg.width || box.y+box.height>svg.height;
          });
          return {w:i+8, labels:labels.map(e=>e.textContent), clipped,
            points:[...lab.querySelector('[data-route]').points].map(p=>[p.x,p.y]),
            text:lab.querySelector('[role=status]').innerText, value:input.getAttribute('aria-valuetext')};
        });
      })()`);
      for (const row of rows) {
        const {w,points:p,text}=row;
        const {gap,score,depth,boundary}=slot(w);
        assert.equal(row.value,w+' 毫米');
        assert.deepEqual(row.labels,[String(w),depth.toFixed(2)]);
        assert(!row.clipped);
        assert.equal(p[4][0]-p[1][0],w*6);
        assert(Math.abs(p[2][1]-p[1][1]-depth*6) < 0.0001);
        assert(text.includes(gap===0?'刚好接触':gap<0?'各重叠':'可通过'));
        assert(text.includes('边界距离 '+boundary.toFixed(2)+' mm，组合指标 '+score.toFixed(2)+' mm'));
      }
      report.configurations += rows.length;
      await activate('[data-preset="10"]');
      assert.match(await evaluate(get('[data-conclusion]')+'.textContent'), /刚好接触/);
      await evaluate(get('input')+'.focus()');
      await key('ArrowRight','ArrowRight',39);
      assert.match(await evaluate(get('[data-conclusion]')+'.textContent'), /0\.5 mm/);
    } else {
      const states = await evaluate(`(() => {
        const range=lab.querySelector('input');
        return Array.from({length:56},(_,r)=>{
          range.value=r;
          range.dispatchEvent(new Event('input',{bubbles:true}));
          return {r,size:lab.querySelector('[data-limit]').r.baseVal.value,
            count:lab.querySelector('[data-route]').points.length,
            text:lab.querySelector('[data-conclusion]').textContent,
            label:range.getAttribute('aria-valuetext')};
        });
      })()`);
      for (const row of states) {
        const expected=disk(row.r);
        assert.equal(row.count,expected.length===null?0:expected.direct>0?2:3);
        assert(Math.abs(row.size - 1.3*expected.limit) < .0001);
        assert(row.text.includes(expected.length === null ? '重新规划' : expected.length.toFixed(2)+' cm'));
        assert.equal(row.label,row.r+' 厘米');
      }
      report.configurations += states.length;
      await activate('[data-preset="50"]');
      assert.equal(await evaluate(get('[data-route]')+'.points.length'),0);
      await activate('[data-preset="10"]');
      await evaluate(get('input')+'.focus()');
      await key('ArrowLeft','ArrowLeft',37);
      assert.equal(await evaluate(get('[data-route]')+'.points.length'),2);
      assert.match(await evaluate(get('[data-detail]')+'.textContent'), /\+1 cm/);
    }
  }
  async function pdf(type,scripts,size) {
    const paper=scripts?[8.5,11]:[8.27,11.69], label=type+'-'+(scripts?'active':'native')+'-'+size;
    const before=await evaluate(`[lab.querySelector('[role=status]').innerText, lab.querySelector('[data-route]').getAttribute('points'),
      document.activeElement?.outerHTML.slice(0,140)]`);
    const {data}=await cdp('Page.printToPDF',{paperWidth:paper[0],paperHeight:paper[1],printBackground:true,generateTaggedPDF:true});
    const file=path.join(output,label+'.pdf');
    fs.writeFileSync(file,Buffer.from(data,'base64'));
    const pages=execFileSync('pdftotext',['-layout',file,'-'],{encoding:'utf8'})
      .split('\f').map(s=>s.normalize('NFKC').replace(/\s/g,''));
    const expected=before[0].normalize('NFKC').replace(/\s/g,'');
    const index=pages.findIndex(p=>p.includes(expected));
    assert(index>=0,'Missing or split results in '+label+' '+expected);
    assert(!pages.join('').includes('恢复示例'));
    const after=await evaluate(`[lab.querySelector('[role=status]').innerText, lab.querySelector('[data-route]').getAttribute('points'),
      document.activeElement?.outerHTML.slice(0,140)]`);
    assert.deepEqual(after,before);
    report.documents.push({label,page:index+1,expected});
  }
  try {
    for (const scripts of [true,false]) {
      await cdp('Emulation.setScriptExecutionDisabled',{value:!scripts});
      for (const [type,slug] of articles) {
        for (const [width,size] of [[320,100],[320,200],[1440,100],[1440,200]]) {
          await b.viewport(width,860);
          await b.navigate(base.replace(/\/$/,'')+'/posts/'+slug+'/');
          await evaluate(`window.lab=document.querySelector('[data-path-lab]');
            document.documentElement.style.fontSize='${size}%';document.fonts.ready`);
          assert.equal(await evaluate("lab.dataset.pathLab"),type);
          assert.equal(await evaluate(get('.path-lab__controls')+'.hidden'),!scripts);
          const initial=await evaluate(get('[data-conclusion]')+'.textContent');
          assert(initial.includes({disk:'223.61 cm',cube:'12.07 cm',slot:'3.0 mm'}[type]));
          if (scripts) await interactive(type);
          const state=await evaluate(`(() => {
            const bad=[...lab.querySelectorAll('label,legend,button,input,svg')].filter(e=>{
              const r=e.getBoundingClientRect();
              return r.width>0 && (r.left<0 || r.right>document.documentElement.clientWidth+1 ||
                e.scrollWidth>e.clientWidth+1 || (e.matches('label,button') && r.height<44));
            }).map(e=>e.outerHTML.slice(0,120));
            return {bad,page:document.documentElement.scrollWidth-document.documentElement.clientWidth,
              width:lab.querySelector('svg').getBoundingClientRect().width};
          })()`);
          report.layouts.push({scripts,type,width,size,state});
          assert(state.page<=1 && state.width>120 && !state.bad.length,JSON.stringify(report.layouts.at(-1)));
          if (width===320) await pdf(type,scripts,size);
        }
      }
    }
    assert.deepEqual(b.exceptions,[]);
    console.log('Passed',report.layouts.length,'layouts,',report.configurations,'interactive states and',report.documents.length,'native PDFs.');
  } finally {
    fs.writeFileSync(path.join(output,'results.json'),JSON.stringify(report,null,2)+'\n');
    await b.close();
  }
}
check().catch(error=>{console.error(error);process.exitCode=1;});
