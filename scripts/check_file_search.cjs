#!/usr/bin/env node
// File-name search and native browser fragments. Use a dedicated loopback CDP browser.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {connect} = require('./lib/browser.cjs');

async function main() {
  const [base, port, output, ...flags] = process.argv.slice(2);
  const origin = new URL(base);
  assert(['127.0.0.1', 'localhost', '[::1]'].includes(origin.hostname));
  fs.mkdirSync(output,{recursive:true});
  const b = await connect(Number(port));
  const run = fn => b.evaluate('(' + fn.toString() + ')()');
  const report = {indexes:[], history:[], sharedDownloads:[], arrivals:[], failures:[], exceptions:b.exceptions};
  const save = () => fs.writeFileSync(path.join(output,'results.json'), JSON.stringify(report,null,2)+'\n');
  const postURL = new URL('posts/', origin);
  const arrive = async href => {
    const limit = Date.now()+10000;
    while (Date.now()<limit) {
      await b.pause(60);
      try {
        if (await b.evaluate("document.readyState==='complete' && location.href===" + JSON.stringify(href))) return;
      } catch (error) {
        if (!/context|attached|navigated or closed/i.test(error.message)) throw error;
      }
    }
    assert.fail('Navigation did not finish at ' + href);
  };
  const goBack = async href => {
    // Return the evaluation result before a history traversal replaces the
    // execution context. Wait for the actual destination on both BFCache paths.
    await b.evaluate('setTimeout(() => history.back(), 0)');
    await arrive(href);
  };
  try {
    await b.viewport(390,844);
    await b.navigate(postURL.href);
    const posts = await run(() => JSON.parse(document.getElementById('blog-filter-data').textContent).articles);
    const inventory = posts.flatMap(post => post.files.map(name => ({
      name, href:new URL(post.url+'#article-file-'+encodeURIComponent(name),origin).href
    })));
    assert(inventory.length);
    const byURL = new Map(inventory.map(row=>[row.href,row.name]));
    assert.equal(byURL.size,inventory.length);
    const longest = inventory.reduce((a,z)=>a.name.length>=z.name.length ? a : z);
    const longestList = posts.reduce((a,z)=>a.files.length>=z.files.length ? a : z);
    const selected = flags.includes('--all') ? inventory : inventory.filter(row =>
      row === longest || row.name === longestList.files.at(-1) ||
      ['lento_checks.py','compiler-pair.zip','login-events.csv','egl_probe.cpp','pink_planar_ik.py',
       'gradient-lab.zip','cart.py','compare_updates.py'].includes(row.name));

    for (const [width, size] of [[320,100],[320,200],[1440,100]]) {
      await b.viewport(width,844);
      await b.navigate(postURL.href+'?material=files&sort=oldest');
      await b.evaluate("document.documentElement.style.fontSize='"+size+"%';document.fonts.ready");
      const state = await run(() => {
        const links=[...document.querySelectorAll('.blog-card__matches a')];
        const bad = links.filter(a=>{
          const rect=a.getBoundingClientRect();
          return rect.left < -1 || rect.right > innerWidth+1 || rect.height<44 || a.scrollWidth>a.clientWidth+1;
        });
        return {urls:links.map(a=>[a.href,a.textContent]), bad:bad.map(a=>a.textContent),
          status:document.querySelector('[data-blog-filter-status]').textContent,
          width:document.documentElement.scrollWidth - innerWidth};
      });
      assert.deepEqual(new Map(state.urls),byURL);
      assert.equal(state.urls.length,inventory.length);
      assert(state.status.includes(inventory.length+' 个文件'));
      assert.deepEqual(state.bad,[]);
      assert(state.width<=1);
      report.indexes.push({width,size,links:state.urls.length});
      await b.evaluate("document.querySelector('.blog-card__matches').scrollIntoView({block:'center'})");
      await b.screenshot(path.join(output,'index-'+width+'-'+size+'.png'));
      if (size === 100) {
        const marker = await run(() => {
          const files = [...document.querySelectorAll('.blog-card__matches a')]
            .filter(a => a.closest('li').nextElementSibling);
          const a = files[Math.floor(files.length / 2)];
          a.scrollIntoView({block:'center',behavior:'instant'});
          a.focus({preventScroll:true});
          window.savedFileLink = a;
          // Exercise the restore handlers even on browsers that evict the
          // page during actual navigation. An unchanged list keeps its nodes.
          dispatchEvent(new PageTransitionEvent('pageshow',{persisted:true}));
          dispatchEvent(new PopStateEvent('popstate'));
          return {page:location.href, href:a.href, focused:document.activeElement===a,
            next:a.closest('li').nextElementSibling.querySelector('a').href,
            top:a.getBoundingClientRect().top};
        });
        assert(marker.focused, 'Unchanged filter results lost keyboard focus');
        await b.key('Enter','Enter',13);
        await arrive(marker.href);
        await goBack(marker.page);
        await b.pause(120);
        const returned = await run(() => {
          const a = window.savedFileLink;
          return {persisted:Boolean(a), focused:document.activeElement===a,
            top:a?.getBoundingClientRect().top, count:document.querySelectorAll('.blog-card__matches a').length};
        });
        report.history.push({width,marker,returned});
        assert.equal(returned.count,inventory.length);
        if (returned.persisted) {
          assert(returned.focused && Math.abs(marker.top-returned.top)<=1, JSON.stringify(returned));
          await b.key('Tab','Tab',9);
          assert.equal(await run(()=>document.activeElement.href),marker.next);
        }
      }
    }
    const q='?q='+encodeURIComponent('Lento ＣＨＥＣＫＳ.PY')+'&material=python';
    await b.navigate(postURL.href+q);
    const hits=await run(()=>[...document.querySelectorAll('.blog-card__matches a')].map(a=>a.textContent));
    assert.deepEqual(hits,['lento_checks.py']);
    const result = await run(()=>{
      const link = document.querySelector('.blog-card__matches a');
      link.focus();
      return {page:location.href, href:link.href};
    });
    await b.key('Enter','Enter',13);
    await arrive(result.href);
    assert.equal(await run(()=>document.querySelector(':target')?.download),'lento_checks.py');
    await goBack(result.page);
    assert.equal(await run(()=>document.querySelector('.blog-card__matches a')?.textContent),'lento_checks.py');
    // The same exercise archive belongs to two posts. A file-name match
    // alone cannot detect a link that sends readers to the other post.
    await b.viewport(320,844);
    await b.navigate(postURL.href+'?q=gradient-lab.zip&material=zip');
    const shared = inventory.filter(row => row.name === 'gradient-lab.zip').map(row => row.href);
    assert.equal(shared.length,2);
    for (const href of shared) {
      const links = await run(()=>[...document.querySelectorAll('.blog-card__matches a')].map(a=>a.href));
      assert.deepEqual([...links].sort(),[...shared].sort());
      const source = await b.evaluate('location.href');
      await b.evaluate("document.querySelectorAll('.blog-card__matches a')["+links.indexOf(href)+"].focus()");
      await b.key('Enter','Enter',13);
      await arrive(href);
      const target = await run(()=>{
        const a = document.querySelector(':target');
        return {file:a?.download, focused:a === document.activeElement, url:a?.href};
      });
      assert.equal(target.file,'gradient-lab.zip');
      assert(target.focused);
      assert.equal(target.url,new URL(target.file,href).href);
      report.sharedDownloads.push({href,...target});
      await goBack(source);
    }
    for (const scripts of [true,false]) {
      await b.cdp('Emulation.setScriptExecutionDisabled',{value:!scripts});
      for (const [width,size] of [[320,100],[320,200],[1440,100]]) {
        await b.viewport(width,844);
        for (const row of selected) {
          const url = new URL(row.href);
          assert.equal(url.origin,origin.origin);
          const target=url.hash;
          if (size!==100) url.hash='';
          await b.navigate(url.href);
          if (size!==100) {
            await b.evaluate("document.documentElement.style.fontSize='"+size+"%';document.fonts.ready");
            await b.evaluate('location.hash='+JSON.stringify(target));
          }
          await b.evaluate('document.fonts.ready');
          await b.pause(55);
          const state = await run(()=>{
            const a=document.querySelector(':target');
            if (!a) return {missing:true};
            const r=a.getBoundingClientRect();
            const top=document.querySelector('.hextra-nav-container nav').getBoundingClientRect().bottom;
            return {name:a.download, open:!a.closest('details:not([open])'), visible:r.top>=top-1&&r.top<=innerHeight-44,
              pos:[r.top,r.bottom,top], height:r.height, focused:document.activeElement===a,
              clipped:r.left<0||r.right>innerWidth+1||a.scrollWidth>a.clientWidth+1||document.documentElement.scrollWidth>innerWidth+1};
          });
          const record={url:row.href,width,size,scripts,...state};
          report.arrivals.push(record);
          if (state.name!==row.name || !state.open || !state.focused || !state.visible || state.clipped || state.height<44) {
            report.failures.push(record);
            if(report.failures.length<5) await b.screenshot(path.join(output,'failure-'+report.failures.length+'.png'));
          }
          if (row === longest && scripts)
            await b.screenshot(path.join(output,'long-'+width+'-'+size+'.png'));
        }
        save();
      }
    }
    assert.deepEqual(report.failures.slice(0,3),[]);
    assert.deepEqual(b.exceptions,[]);
    console.log('All',inventory.length,'file names matched; direct arrivals:',report.arrivals.length);
  } finally {
    save();
    await b.close();
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
