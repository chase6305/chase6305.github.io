// node check_preparation.cjs <loopback URL> <CDP port> <output directory> [--drafts]
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {connect} = require('../../../scripts/lib/browser.cjs');
const {posts} = require('../../blog-editorial-review.json');

function inspect() {
  const root = document.querySelector('main .content');
  const guide = root.querySelector(':scope > .blog-reading-guide');
  const prep = guide.querySelector(':scope > .blog-preparation');
  const summary = prep.querySelector('summary');
  const next = (root.querySelector(':scope > .blog-mobile-toc') || guide).nextElementSibling;
  const visible = el => el.checkVisibility();
  const actions = [...guide.querySelectorAll(':scope > dl a')];
  const inside = prep.querySelector('a');
  return {
    open:prep.open, details:visible(prep.querySelector('dl')),
    height:summary.getBoundingClientRect().height, time:/约\s*\d+\s*分钟/.test(summary.textContent),
    links:actions.length, accessible:actions.every(el => visible(el) && el.origin === location.origin &&
      (el.pathname === location.pathname ? document.getElementById(decodeURIComponent(el.hash.slice(1))) :
        el.pathname.includes('/labs/') ||
        (el.pathname.endsWith('/experiments/two-second-cart/') && ['#simulation','#policy'].includes(el.hash)))),
    focus:document.activeElement === summary, stage:!!inside, stageFocus:!!inside && document.activeElement === inside,
    rest:Math.round(next.getBoundingClientRect().top + scrollY),
    overflow:document.documentElement.scrollWidth > innerWidth + 1 || guide.scrollWidth > guide.clientWidth + 1
  };
}

async function main() {
  const [base, port, out] = process.argv.slice(2);
  const site = new URL(base.replace(/\/?$/, '/'));
  assert(['localhost','127.0.0.1','[::1]'].includes(site.hostname));
  fs.mkdirSync(out,{recursive:true});
  const rows = [];
  const b = await connect(+port);
  const snapshot = () => b.evaluate('('+inspect.toString()+')()');
  const focus = () => b.evaluate('document.querySelector(".blog-preparation > summary").focus()');
  try {
    await b.viewport(320,844);
    for (const enabled of [false,true]) {
      await b.cdp('Emulation.setScriptExecutionDisabled',{value:!enabled});
      for (const post of posts.filter(p => !p.draft || process.argv.includes('--drafts'))) {
        const slug = post.path.replace(/^content\//,'').replace(/(\/index)?\.md$/,'').toLowerCase();
        await b.navigate(new URL(slug+'/',site).href);
        await b.evaluate('document.fonts.ready');
        await b.pause(130);
        const initial = await snapshot();
        const note = state => JSON.stringify({slug,enabled,state});
        assert(!initial.open && !initial.details && initial.height >= 44 && initial.time &&
          initial.links && initial.accessible && !initial.overflow, note(initial));
        await focus();
        await b.key('Enter','Enter',13);
        await b.evaluate('document.documentElement.style.fontSize="200%";document.fonts.ready');
        const expanded = await snapshot();
        assert(expanded.open && expanded.details && expanded.focus && expanded.accessible &&
          expanded.links === initial.links && !expanded.overflow, note(expanded));
        if (expanded.stage) {
          await b.key('Tab','Tab',9);
          assert((await snapshot()).stageFocus, note('stage link'));
          await focus();
        }
        await b.key('Enter','Enter',13);
        const closed = await snapshot();
        assert(!closed.open && !closed.details && closed.focus && !closed.overflow && closed.accessible, note(closed));
        rows.push({slug,enabled,...initial});
      }
    }
    assert.deepEqual(b.exceptions,[]);
  } finally {
    await b.close();
    fs.writeFileSync(path.join(out,'preparation.json'),JSON.stringify(rows,null,2));
  }
  for (const enabled of [false,true]) {
    const tops = rows.filter(row => row.enabled === enabled).map(row => row.rest).sort((a,b) => a-b);
    const median = (tops[Math.floor((tops.length-1)/2)] + tops[Math.floor(tops.length/2)])/2;
    console.log({enabled, count:tops.length, median, inView:tops.filter(y => y<844).length});
  }
}
main().catch(error => {console.error(error);process.exitCode = 1;});
