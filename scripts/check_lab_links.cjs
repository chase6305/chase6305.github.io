#!/usr/bin/env node
// Run serially on a loopback browser. The clipboard double never changes the
// desktop clipboard, and exercises both denied and delayed writes.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {execFileSync} = require('node:child_process');
const {connect} = require('./lib/browser.cjs');
const {contrastAudit} = require('./lib/contrast.cjs');

const examples = [
  ['camera', 'ai/lento-1', ['460.0，y = 130.0', '460.6，y = 129.4'],
    'u=316&v=231&depth=377&half=1', 'u=316&v=231&depth=377&half=0&half=1'],
  ['grid', 'ai/algorithms/astar/astar-cpp', ['000 → 001 → 111', '没有可行路径'],
    'neighbors=6&blocked=010-001', 'neighbors=6&blocked=010-111'],
  ['shortcut', 'ai/algorithms/astar/astar-introduction', ['+0.44 cm', '−0.56 cm'],
    'radius=0', 'radius=1e1'],
  ['slot', 'thesis/coacd', ['各重叠 1.0 mm', '横向余量 1.0 mm'],
    'width=24', 'width=7']
];

function read() {
  const area = document.querySelector('.blog-experiment');
  const select = selector => area.querySelector(selector);
  const controls = select('[data-controls],.path-lab__controls');
  return {
    url:location.href, target:document.querySelector(':target')?.id,
    message:select('.lab-share [role=status]').textContent,
    fallback:select('[data-share-static]').checkVisibility(),
    interactive:controls.checkVisibility(), share:select('[data-share-tools]').checkVisibility(),
    href:select('[data-replay]').getAttribute('href'),
    values:[...controls.querySelectorAll('input')].map(i=>i.type==='range'?i.value:i.checked),
    result:select('[role=status]').textContent.trim(), svg:select('svg').outerHTML,
  };
}

function compare(current, expected) {
  for (const field of ['values','result','svg','href']) assert.deepEqual(current[field],expected[field],field);
}

async function check() {
  const [base,port,out] = process.argv.slice(2);
  const origin = new URL(base.replace(/\/?$/,'/'));
  assert(['localhost','127.0.0.1','[::1]'].includes(origin.hostname));
  fs.mkdirSync(out,{recursive:true});
  const browser = await connect(Number(port));
  const {cdp,evaluate,key,navigate,pause,viewport} = browser;
  const run = (fn,value=null)=>evaluate('('+fn.toString()+')('+JSON.stringify(value)+')');
  const report = {examples:[], repeated:[], replays:[], invalid:[], fallbacks:[], layouts:[], pdfs:[],
    exceptions:browser.exceptions, contrastSamples:0};
  try {
    for (const [id,slug,answers,query,bad] of examples) {
      const page = new URL('posts/'+slug+'/',origin).href;
      const hash = '#try-'+id, shared = page+'?lab='+id+'&';
      await viewport(390,844);
      await navigate(page+hash);
      const initial=await run(read);
      assert(initial.interactive && initial.share && !initial.fallback, id);
      const links=await run(()=>[...document.querySelectorAll('.content a[href^="?lab="]')].map(a=>a.href));
      assert.equal(links.length,answers.length,id);
      for (const [index,url] of links.entries()) {
        assert(url.startsWith(shared) && url.endsWith(hash),url);
        await navigate(url);
        const state=await run(read);
        assert.equal(state.href,url);
        assert.equal(state.target,hash.slice(1));
        assert.match(state.message,/已载入/);
        assert(state.result.includes(answers[index]), JSON.stringify([id,state.result]));
        report.examples.push({id,target:state.target,result:state.result});
        await run(id=>{
          const root=document.querySelector('.blog-experiment');
          if (id==='camera') root.querySelector('[data-half]').click();
          else root.querySelector('[data-preset="'+({grid:'clear',shortcut:9,slot:10})[id]+'"]').click();
          const link=[...document.querySelectorAll('.content a[href^="?lab="]')].find(a=>a.href===location.href);
          // Cancel the browser action after the page listener sees Ctrl+click.
          link.addEventListener('click',event=>event.preventDefault(),{once:true});
          link.dispatchEvent(new MouseEvent('click',{ctrlKey:true,bubbles:true,cancelable:true}));
        },id);
        const tweaked=await run(read);
        assert.notEqual(tweaked.href,url);
        await run(()=>[...document.querySelectorAll('.content a[href^="?lab="]')]
          .find(a=>a.href===location.href).click());
        await pause(60);
        compare(await run(read),state);
        report.repeated.push(url);
      }
      await navigate(shared+bad+hash);
      const invalid=await run(read);
      assert.match(invalid.message,/无效/);
      compare(invalid,initial);
      report.invalid.push(id);
      const canonical=shared+query+hash;
      await navigate(shared+query+'&utm_source=unrelated&debug=1'+hash);
      const loaded=await run(read);
      assert.equal(loaded.href,canonical);
      assert.match(loaded.message,/已载入/);
      if (id==='camera') {
        assert(loaded.result.includes('0.377 毫米'));
        assert.match(loaded.svg,/cx="316\.5" cy="231\.5"/);
      }
      await run(id=>{
        const scope=document.querySelector('.blog-experiment');
        if (id==='camera') scope.querySelector('[data-half]').click();
        else scope.querySelector('[data-preset="'+({grid:'clear',shortcut:10,slot:8})[id]+'"]').click();
      },id);
      const edited=await run(read);
      assert.equal(edited.message,'');
      assert.equal(edited.url,loaded.url);
      assert.equal(edited.href,shared+({
        camera:'u=316&v=231&depth=377&half=0',grid:'neighbors=6&blocked=none',
        shortcut:'radius=10',slot:'width=8'
      })[id]+hash);
      await run(()=>{
        window.writes=[];
        Object.defineProperty(navigator,'clipboard',{configurable:true,value:{
          writeText:text=>new Promise((resolve,reject)=>window.writes.push({text,resolve,reject}))
        }});
        document.querySelector('[data-copy-settings]').focus();
      });
      await key('Enter','Enter',13);
      await key('Enter','Enter',13);
      assert.deepEqual(await run(()=>[writes.length,writes[0].text,document.activeElement.getAttribute('aria-disabled')]),
        [1,edited.href,'true']);
      await key('Tab','Tab',9);
      await run(()=>writes[0].resolve());
      assert(await run(()=>document.activeElement.matches('[data-replay]') &&
        document.querySelector('.lab-share [role=status]').textContent.includes('已复制链接')));
      // A pending write must not claim it captured later changes.
      await run(id=>{
        document.querySelector('[data-copy-settings]').click();
        const p = document.querySelector('.blog-experiment');
        if (id==='camera') p.querySelector('[data-controls] button').click();
        else p.querySelector('[data-preset="'+({grid:'trapped',shortcut:9,slot:12})[id]+'"]').click();
        writes[1].resolve();
      },id);
      const changed=await run(read);
      assert.notEqual(changed.href,edited.href);
      assert.match(changed.message,/先前/);
      assert(await run(()=>document.activeElement.matches('[data-replay]')));
      await run(()=>{
        document.querySelector('[data-copy-settings]').click();
        writes[2].reject(new Error('test denial'));
      });
      assert.deepEqual(await run(()=>{
        const input=document.querySelector('.lab-share input');
        return [document.activeElement.matches('[data-replay]'),input.checkVisibility(),input.readOnly,input.value];
      }),[true,true,true,changed.href]);
      await key('Tab','Tab',9);
      assert(await run(()=>{
        const field=document.querySelector('.lab-share input');
        return document.activeElement===field && field.selectionStart===0 && field.selectionEnd===field.value.length;
      }));
      await navigate(edited.href);
      compare(await run(read),edited);
      report.replays.push(id);

      for (const [width,size] of [[320,100],[320,200],[1440,100]]) {
        await viewport(width,900);
        await run(size=>{
          document.documentElement.style.fontSize=size+'%';
          document.querySelector('.lab-share').scrollIntoView({block:'center'});
          return document.fonts.ready;
        },size);
        for (const theme of ['light','dark','warm']) {
          await run(theme=>document.querySelector('[data-item="'+theme+'"]').click(),theme);
          await pause(270);
          const state=await run(()=>{
            const panel=document.querySelector('.lab-share');
            const bad=[...panel.querySelectorAll('button,a')].filter(node=>{
              const r=node.getBoundingClientRect();
              return r.height<44 || r.left<0 || r.right>innerWidth+1 || node.scrollWidth>node.clientWidth+1;
            });
            return {overflow:document.documentElement.scrollWidth-innerWidth, bad:bad.map(n=>n.textContent)};
          });
          assert(state.overflow<=1 && !state.bad.length, JSON.stringify({id,width,size,theme,state}));
          const audit=await run(contrastAudit,'.blog-experiment');
          assert.deepEqual(audit.issues,[]);
          report.contrastSamples+=audit.checked;
          report.layouts.push({id,width,size,theme});
          if ((theme==='light'&&size===100)||(theme==='dark'&&size===200))
            await browser.screenshot(path.join(out,[id,width,size,theme].join('-')+'.png'));
        }
        if (width===320 && size===200) {
          const {data}=await cdp('Page.printToPDF',{paperWidth:8.27,paperHeight:11.69,printBackground:true});
          const text=execFileSync('pdftotext',['-layout','-','-'],{input:Buffer.from(data,'base64'),encoding:'utf8'});
          const compact=value=>value.normalize('NFKC').replace(/\s/g,'');
          assert(!compact(text).includes('复制实验链接'));
          assert(compact(text).includes(compact(edited.result)), id+' printed a stale result');
          compare(await run(read),edited);
          report.pdfs.push(id);
        }
      }
      for (const mode of ['no-js','calculator-blocked','sharing-blocked']) {
        // Visiting the same URL with the same hash can reuse the document.
        // Start independently so each network policy affects a fresh load.
        await navigate('about:blank');
        await cdp('Emulation.setScriptExecutionDisabled',{value:mode==='no-js'});
        const module=id==='camera'?'lento-camera':'path-lab';
        await cdp('Network.setBlockedURLs',{urls:mode==='no-js'?[]:
          ['*'+(mode==='calculator-blocked'?module:'lab-share')+'*.js*']});
        await navigate(canonical);
        const native=await run(read);
        assert(native.fallback && !native.share && !native.href, id+' '+mode);
        assert.equal(native.interactive,mode==='sharing-blocked',id+' '+mode);
        assert.deepEqual(native.values,initial.values);
        assert.equal(native.result,initial.result);
        report.fallbacks.push({id,mode});
        await cdp('Network.setBlockedURLs',{urls:[]});
        await cdp('Emulation.setScriptExecutionDisabled',{value:false});
      }
    }
    assert.deepEqual(report.exceptions,[]);
    console.log(JSON.stringify(Object.fromEntries(Object.entries(report).map(([key,value])=>
      [key,Array.isArray(value)?value.length:value]))));
  } finally {
    fs.writeFileSync(path.join(out,'results.json'),JSON.stringify(report,null,2)+'\n');
    await cdp('Emulation.setScriptExecutionDisabled',{value:false}).catch(()=>{});
    await cdp('Network.setBlockedURLs',{urls:[]}).catch(()=>{});
    await browser.close();
  }
}
check().catch(error=>{console.error(error);process.exitCode=1});
