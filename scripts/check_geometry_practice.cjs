#!/usr/bin/env node
// Download the real workbook, disconnect the tab, and exercise the saved file.
const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {connect} = require('./lib/browser.cjs');
const {contrastAudit} = require('./lib/contrast.cjs');

async function main() {
  const [base,port,output] = process.argv.slice(2);
  const axeIndex=process.argv.indexOf('--axe');
  let axe;
  if (axeIndex!==-1) {
    axe=fs.readFileSync(process.argv[axeIndex+1],'utf8');
    assert.equal(crypto.createHash('sha256').update(axe).digest('hex'),
      '20c09fe157a8a34a30e241aaa1fcdade657734f08ab379ecfbeb7d45cc46e878','Use pinned axe-core 4.14.0');
  }
  const origin = new URL(base.replace(/\/?$/,'/'));
  assert(['127.0.0.1','localhost','[::1]'].includes(origin.hostname));
  fs.mkdirSync(output,{recursive:true});
  const dir=fs.mkdtempSync(path.resolve(output,'offline-'));
  const b=await connect(Number(port));
  const {evaluate,viewport,navigate,cdp,key} = b;
  const run = (fn,arg=null)=>evaluate('('+fn.toString()+')('+JSON.stringify(arg)+')');
  const report = {layouts:[], samples:0, examples:[], semantics:[], exceptions:b.exceptions};
  const getFile=async filename=>{
    const target=path.join(dir,filename);
    const end=Date.now()+8000;
    while (Date.now()<end) {
      if (fs.existsSync(target) && fs.statSync(target).size>0) return target;
      await b.pause(80);
    }
    throw Error('Missing download '+filename);
  };
  const connection = offline=>cdp('Network.emulateNetworkConditions',
    {offline,latency:0,downloadThroughput:-1,uploadThroughput:-1});
  try {
    await cdp('Page.setDownloadBehavior',{behavior:'allow',downloadPath:dir});
    await viewport(390,844);
    const hub=new URL('experiments/',origin).href;
    await navigate(hub);
    const url=await run(()=>{
      const a=document.querySelector('.experiment-index__practice [download]');
      a.focus();return a.href;
    });
    assert.equal(url,new URL('downloads/geometry-practice.html',origin).href);
    const response=await fetch(url,{redirect:'error'});
    assert(response.ok);
    const expected=Buffer.from(await response.arrayBuffer());
    await key('Enter','Enter',13);
    const saved=await getFile('geometry-practice.html');
    assert(fs.readFileSync(saved).equals(expected));
    report.bytes=expected.length;
    assert.equal(await evaluate('location.href'),hub);
    await navigate('about:blank');
    await connection(true);
    const start=b.requests.length;
    const local=pathToFileURL(saved).href;
    for (const scripts of [false,true]) {
      await cdp('Emulation.setScriptExecutionDisabled',{value:!scripts});
      await navigate(local);
      const state=await run(()=>({
        blocks:document.querySelectorAll('article').length,
        tools:[...document.querySelectorAll('.notes')].filter(x=>x.checkVisibility()).length,
        static:document.querySelectorAll('article details').length,
        resources:document.querySelectorAll('[src],link[rel=stylesheet]').length,
        ids:[...document.querySelectorAll('[id]')].map(a=>a.id),
        targets:[...document.querySelectorAll('a[href^="#"]')].every(a=>document.getElementById(a.hash.slice(1)))
      }));
      assert.equal(state.tools,scripts?4:0);
      assert.equal(state.blocks,4);
      assert.equal(state.static,4);
      assert.equal(state.resources,0);
      assert.equal(state.ids.length,new Set(state.ids).size);
      assert(state.targets);
      if (!scripts) {
        const native=await cdp('Page.printToPDF',{paperWidth:8.27,paperHeight:11.69,printBackground:true});
        const nativeText=execFileSync('pdftotext',['-layout','-','-'],
          {input:Buffer.from(native.data,'base64'),encoding:'utf8'}).normalize('NFKC').replace(/\s+/g,'');
        assert.equal(nativeText.match(/解答/g)?.length,4);
        assert(!nativeText.includes('等待记录'));
        await run(()=>document.querySelector('summary').focus());
        await key('Enter','Enter',13);
        assert(await run(()=>document.querySelector('details').open));
      } else {
        assert(!await evaluate("document.querySelector('.export a').hasAttribute('href')"));
        await run(()=>document.querySelector('#camera [data-record="A"]').focus());
        await key('Enter','Enter',13);
        report.examples=await run(()=>{
          const samples=[];
          for (const article of document.querySelectorAll('article')) {
            const q=selector=>article.querySelector(selector);
            const preset=key=>q('[data-preset="'+key+'"]').click();
            const a=q('[data-slot="A"] p'), b=q('[data-slot="B"] p');
            if (article.id==='grid') {
              preset('clear');
              for (const cell of ['100','010']) q('[data-cell="'+cell+'"]').click();
            } else if (article.id==='shortcut') preset(9);
            else if (article.id==='slot') preset(8);
            if (article.id!=='camera') q('[data-record="A"]').click();
            const captured=a.textContent;
            if (article.id==='camera') q('[data-half]').click();
            else if (article.id==='grid') q('[data-cell="001"]').click();
            else if (article.id==='shortcut') preset(10);
            else preset(12);
            q('[data-record="B"]').click();
            samples.push([article.id,captured,a.textContent,b.textContent]);
          }
          return samples;
        });
        const numbers={camera:['x = 460.0','x = 460.6'],grid:['12.07 cm','没有可行路径'],
          shortcut:['200.00 cm','223.61 cm'],slot:['各重叠 1.0 mm','横向余量 1.0 mm']};
        for (const [id,first,a,c] of report.examples) {
          assert.equal(first,a);
          assert(a.includes(numbers[id][0]) && c.includes(numbers[id][1]),id);
        }
      }
      for (const [width,size,scheme] of [[320,100,'light'],[320,200,'dark'],[390,100,'dark'],[1220,100,'light']]) {
        await viewport(width,width>500?1030:844);
        await cdp('Emulation.setEmulatedMedia',{features:[{name:'prefers-color-scheme',value:scheme}]});
        await run(size=>{
          document.documentElement.style.fontSize=size+'%';
          scrollTo(0,0);
          return document.fonts.ready;
        },size);
        const bad=await run(()=>[...document.querySelectorAll('main *:not(svg *)')].filter(n=>{
          const r=n.getBoundingClientRect();
          return r.width>0 && (r.left < -1 || r.right>innerWidth+1);
        }).map(n=>n.outerHTML.substring(0,75)));
        assert.deepEqual(bad,[],[scripts,width,size,scheme,JSON.stringify(bad.slice(0,4))].join(' '));
        const contrast=await run(contrastAudit,'body');
        assert.deepEqual(contrast.issues,[]);
        report.samples+=contrast.checked;
        report.layouts.push({scripts,width,size,scheme});
        if (scripts) {
          await b.screenshot(path.join(output,'workbook-'+width+'-'+size+'.png'));
          await run(()=>document.querySelector('#slot .pair').scrollIntoView({block:'center'}));
          await b.screenshot(path.join(output,'results-'+width+'-'+size+'.png'));
        }
      }
      if (axe) {
        // Enable only the injected test engine after inspecting the native document.
        if (!scripts) await cdp('Emulation.setScriptExecutionDisabled',{value:false});
        await evaluate(axe+'\n;void 0');
        const audit=await run(async()=>{
          const result=await window.axe.run(document,{rules:{'color-contrast':{enabled:false}}});
          const summary=list=>list.map(rule=>[rule.id,rule.nodes.map(n=>n.target)]);
          return {version:result.testEngine.version,violations:summary(result.violations),
            incomplete:summary(result.incomplete)};
        });
        report.semantics.push({scripts,...audit});
        assert.equal(audit.version,'4.14.0');
        assert.deepEqual(audit.violations,[]);
      }
      if (!scripts) await navigate('about:blank');
    }
    await run(()=>document.querySelector('.export a').focus());
    await key('Enter','Enter',13);
    const notes=fs.readFileSync(await getFile('geometry-notes.txt'),'utf8');
    for (const [, ,a,c] of report.examples) assert(notes.includes(a)&&notes.includes(c));
    assert(!notes.includes(local));
    const {data}=await cdp('Page.printToPDF',{paperWidth:8.27,paperHeight:11.69,printBackground:true});
    const pdf=Buffer.from(data,'base64');
    fs.writeFileSync(path.join(output,'workbook.pdf'),pdf);
    function checkPaper(bytes,format) {
      const pages=execFileSync('pdftotext',['-layout','-','-'],{input:bytes,encoding:'utf8'})
        .split('\f').map(page=>page.normalize('NFKC').replace(/\s+/g,'')).filter(Boolean);
      assert.equal(pages.length,4,format);
      const expected=[['460.6','0.85'],['没有可行路径','三个轴向出口'],
        ['223.61','原折线也会失效'],['横向余量1.0mm','临界情形']];
      pages.forEach((page,i)=>{
        for (const match of ['记录A','记录B','解答',...expected[i]]) {
          assert(page.includes(match),format+' '+(i+1)+' '+match);
        }
        assert(!page.includes('下载实验记录')&&!page.includes('查看解答'));
      });
    }
    checkPaper(pdf,'A4');
    const letter=await cdp('Page.printToPDF',{paperWidth:8.5,paperHeight:11,printBackground:true});
    const letterPdf=Buffer.from(letter.data,'base64');
    fs.writeFileSync(path.join(output,'letter.pdf'),letterPdf);
    checkPaper(letterPdf,'Letter');
    await navigate('about:blank');
    await navigate(local);
    assert.equal(await evaluate("document.querySelectorAll('[data-saved]').length"),0);
    assert(!await evaluate("document.querySelector('.export a').hasAttribute('href')"));
    report.remote=b.requests.slice(start).filter(url=>/^https?:/.test(url));
    assert.deepEqual(report.remote,[]);
    assert.deepEqual(report.exceptions,[]);
    console.log(report.bytes,'bytes,',report.layouts.length,'offline layouts,',report.samples,
      'contrast samples, 8 saved results, HTML and TXT downloads, A4/Letter print, zero HTTP requests');
  } finally {
    fs.writeFileSync(path.join(output,'results.json'),JSON.stringify(report,null,2)+'\n');
    await cdp('Page.setDownloadBehavior',{behavior:'default'}).catch(()=>{});
    await cdp('Emulation.setScriptExecutionDisabled',{value:false}).catch(()=>{});
    await connection(false).catch(()=>{});
    await b.close();
  }
}
main().catch(error=>{console.error(error);process.exitCode=1});
