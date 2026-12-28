#!/usr/bin/env node
// Check the native directory and direct experiment arrivals in a private Chrome tab.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {connect} = require('./lib/browser.cjs');
const groups = require('../data/blog_experiments.json');
const topics = require('../data/blog_topics.json');
const article = source => source.toLowerCase().replace(/\/index\.md$|\.md$/, '') + '/';

async function check() {
  const [base, port, output] = process.argv.slice(2);
  fs.mkdirSync(output,{recursive:true});
  const root = new URL(base.replace(/\/?$/, '/'));
  assert(['127.0.0.1','[::1]','localhost'].includes(root.hostname));
  const absolute = url => new URL(url.replace(/^\//,''),root).href;
  const entries = groups.flatMap(group=>group.items);
  const review = require('../docs/blog-editorial-review.json').posts;
  const b = await connect(Number(port));
  const {cdp, evaluate} = b;
  const results = {arrivals:[], filters:[], errors:[], exceptions:b.exceptions};
  const visible = entries.filter(e=>review.some(row=>row.path==='content/'+e.post &&
    (!row.draft || process.argv.includes('--drafts'))));
  const stages = new Map();
  for (const topic of topics) {
    let current;
    for (const source of topic.posts) {
      const next=topic.stages.find(stage=>stage.first===source);
      if (next) current=absolute('learning-paths/#'+topic.id+'-'+next.id);
      stages.set(source,current);
    }
  }
  const wanted = visible.map(e=>({
    id:'experiment-'+e.id, title:e.question, text:e.tryIt, article:absolute(article(e.post)),
    stage:stages.get(e.post),
    target:absolute(e.standalone || article(e.post)+'#try-'+e.id)
  }));
  try {
    const questions = wanted.map(item => [item.title,item.target]).sort();
    for (const [width,size] of [[320,100],[320,200],[1440,100]]) {
      await b.viewport(width,840);
      await b.navigate(absolute('posts/?material=lab'));
      await evaluate("document.documentElement.style.fontSize='"+size+"%';document.fonts.ready");
      const inventory = await evaluate(`(() => {
        const links=[...document.querySelectorAll('.blog-card__experiment')];
        return {
          rows:links.map(a=>[a.querySelector('strong').textContent,a.href]).sort(),
          status:document.querySelector('[data-blog-filter-status]').textContent,
          smallOrClipped:links.filter(a=>{
            const r=a.getBoundingClientRect();
            return r.left<0||r.right>innerWidth+1||r.height<44||a.scrollWidth>a.clientWidth+1;
          }).map(a=>a.href),
          overflow:document.documentElement.scrollWidth-innerWidth
        };
      })()`);
      assert.deepEqual(inventory.rows,questions);
      assert.deepEqual(inventory.smallOrClipped,[]);
      assert(inventory.overflow<=1 && inventory.status.includes(questions.length+' 个实验'));
      const lookups = await evaluate(`(() => {
        const form = document.querySelector('[data-blog-filter]');
        form.elements.material.value='';
        return ${JSON.stringify(visible.flatMap(e=>[e.label,e.question]))}.map(query=>{
          form.elements.q.value=query;
          form.requestSubmit();
          return [...document.querySelectorAll('.blog-card__experiment')].map(link=>link.href);
        });
      })()`);
      for (const [index,row] of wanted.entries()) {
        assert(lookups[2*index].includes(row.target),row.id);
        assert.deepEqual(lookups[2*index+1],[row.target],row.title);
      }
      results.filters.push({width,size,links:questions.length,lookups:lookups.length});
    }
    // A mixed query should open the experiment, not the article's general guide.
    const search = absolute('posts/?q='+encodeURIComponent('Lento 半个像素 checks.py'));
    await b.navigate(search);
    const match = await evaluate(`(() => {
      const a=document.querySelector('.blog-card__experiment');
      a.focus();
      window.experimentLink=a;
      dispatchEvent(new PageTransitionEvent('pageshow',{persisted:true}));
      return [document.activeElement===a, a.href,document.querySelector('.blog-card__matches a').textContent];
    })()`);
    assert.deepEqual(match,[true,absolute('posts/ai/lento-1/#try-camera'),'lento_checks.py']);
    await b.key('Enter','Enter',13);
    const waitForURL = async url => {
      const end = Date.now()+8000;
      while (Date.now()<end) {
        await b.pause(80);
        try {
          if (await evaluate('document.readyState==="complete" && location.href==='+JSON.stringify(url))) return;
        } catch (error) {
          if (!/context|attached|navigated or closed/i.test(error.message)) throw error;
        }
      }
      assert.fail('Did not reach '+url);
    };
    await waitForURL(match[1]);
    assert(await evaluate("document.querySelector(':target .lento-camera') !== null"));
    await evaluate('history.back()');
    await waitForURL(search);
    assert(await evaluate(`document.querySelector('.blog-card__experiment')?.href===${JSON.stringify(match[1])}
      && (!window.experimentLink || document.activeElement===window.experimentLink)`));
    results.keyboardReturn = true;
    for (const scripts of [true,false]) {
      await cdp('Emulation.setScriptExecutionDisabled', {value:!scripts});
      for (const width of [320,1440]) {
        await b.viewport(width,840);
        await b.navigate(absolute('experiments/'));
        const links = await evaluate(`Array.from(document.querySelectorAll('.experiment-index__item'),item=>{
          const open = item.querySelector('.experiment-index__open');
          return {id:item.id,title:open.textContent.trim(),text:item.querySelector('p').textContent.trim(),
            stage:item.querySelector('.experiment-index__stage').href,
            article:item.querySelector('.experiment-index__meta a').href,target:open.href};
        })`);
        assert.deepEqual(links,wanted);
        await b.navigate(absolute('learning-paths/'));
        const reverse=await evaluate(`Array.from(document.querySelectorAll('.blog-path-stage__labs a'),a=>{
          const stage=a.closest('.blog-path-stage').querySelector('h3');
          return [a.href,new URL('#'+stage.id,location.href).href,a.textContent];
        })`);
        assert.deepEqual(reverse.sort(),wanted.map(link=>[link.target,link.stage,link.title]).sort());
        for (const link of links) {
          const hash = new URL(link.target).hash;
          await b.navigate(link.target);
          await evaluate('document.fonts.ready');
          const scope = hash ? 'document.querySelector(":target")' : 'document.querySelector("main")';
          const read = () => evaluate(`(()=>{
            const area = ${scope};
            if (!area) return null;
            const rect = area.getBoundingClientRect();
            const nav = document.querySelector('.hextra-nav-container nav');
            const controls=[...area.querySelectorAll('input,select,button,textarea')]
              .filter(node=>node.checkVisibility() && !node.disabled);
            return {top:rect.top, height:rect.height, controls:controls.length,
              nav:nav?.getBoundingClientRect().bottom || 0, visible:area.innerText.trim().length,
              overflow:document.documentElement.scrollWidth-document.documentElement.clientWidth};
          })()`);
          const deadline = Date.now()+4500;
          await b.pause(65);
          let state=await read();
          while (scripts && !state?.controls && Date.now()<deadline) {
            await b.pause(80); state=await read();
          }
          const row = {id:link.id, width, scripts, ...state};
          if (hash) {
            row.guide = await evaluate(`[...document.querySelectorAll('#article-experiments a')]
              .some(a=>a.href===location.href)`);
            if (scripts && state?.controls) {
              await b.key('Tab','Tab',9);
              row.firstTab = await evaluate('document.querySelector(":target").contains(document.activeElement)');
            }
          }
          results.arrivals.push(row);
          if (!state || state.overflow>1 || state.height<20 || state.visible<12 ||
              (scripts && !state.controls) || (hash && (!row.guide || row.firstTab===false ||
              state.top<state.nav-1 || state.top>innerHeightLimit(width)))) {
            results.errors.push(row);
            if (results.errors.length<5) await b.screenshot(path.join(output,'issue-'+results.errors.length+'.png'));
          }
        }
      }
    }
    assert.deepEqual(results.errors.slice(0,3),[]);
    assert.deepEqual(b.exceptions,[]);
    console.log('Passed',results.filters.reduce((n,row)=>n+row.lookups,0),'index lookups and',
      results.arrivals.length,'direct experiment visits, including native fallbacks.');
  } finally {
    fs.writeFileSync(path.join(output,'results.json'),JSON.stringify(results,null,2)+'\n');
    await b.close();
  }
}
function innerHeightLimit(width) {
  // A sufficiently large part of the chart and its description should be in view.
  return width < 768 ? 500 : 430;
}
check().catch(error=>{console.error(error);process.exitCode=1;});
