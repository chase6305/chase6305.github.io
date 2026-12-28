// node check_openings.cjs <loopback URL> <CDP port> <output directory> [--drafts]
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {connect} = require('../../../scripts/lib/browser.cjs');
const {posts} = require('../../blog-editorial-review.json');

function measure() {
  const root = document.querySelector('main .content');
  const lead = root.querySelector(':scope > .blog-lede');
  const guide = root.querySelector(':scope > .blog-reading-guide');
  const toc = root.querySelector(':scope > .blog-mobile-toc');
  const first = (toc || guide).nextElementSibling;
  const box = e => e.getBoundingClientRect();
  const errors = [];
  if (root.firstElementChild !== lead || lead.nextElementSibling !== guide ||
      root.querySelectorAll('.blog-lede').length !== 1 ||
      root.querySelectorAll('.blog-reading-guide').length !== 1) errors.push('order');
  if (!lead.textContent.trim() || !first || !lead.querySelector(':scope > p')) errors.push('missing text');
  if (box(lead).bottom > box(guide).top + 1 ||
      box(guide).bottom > box(first).top + 1) errors.push('overlap');
  if (document.documentElement.scrollWidth > innerWidth + 1 ||
      [lead,guide].some(e => e.scrollWidth > e.clientWidth + 1)) errors.push('overflow');
  const range = document.createRange();
  range.selectNodeContents(lead);
  if ([...range.getClientRects()].some(rect => rect.left < -1 || rect.right > innerWidth + 1))
    errors.push('text outside viewport');
  return {top:Math.round(box(lead).top), bottom:Math.round(box(lead).bottom),
          rest:Math.round(box(first).top), errors};
}

async function main() {
  const [base, port, directory] = process.argv.slice(2);
  const site = new URL(base.replace(/\/?$/, '/'));
  assert(['localhost','127.0.0.1','[::1]'].includes(site.hostname));
  fs.mkdirSync(directory,{recursive:true});
  const articles = posts.filter(p => !p.draft || process.argv.includes('--drafts'));
  const b = await connect(+port);
  const rows = [];
  try {
    for (const enabled of [false,true]) {
      await b.cdp('Emulation.setScriptExecutionDisabled',{value:!enabled});
      for (const post of articles) {
        const slug = post.path.replace(/^content\//,'').replace(/(\/index)?\.md$/,'').toLowerCase();
        await b.viewport(320,844);
        await b.navigate(new URL(slug+'/',site).href);
        for (const width of [320,390,768,1440]) {
          await b.viewport(width,844);
          for (const size of [100,200]) {
            await b.evaluate('document.documentElement.style.fontSize="'+size+'%";document.fonts.ready');
            await b.pause(120);
            const result = await b.evaluate('('+measure.toString()+')()');
            rows.push({id:post.id, enabled, width, size, ...result});
          }
        }
      }
    }
    fs.writeFileSync(path.join(directory,'results.json'),JSON.stringify(rows));
    const failures = rows.filter(r => r.errors.length);
    const narrow = rows.filter(r => !r.enabled && r.width === 320 && r.size === 100);
    console.log({layouts:rows.length, failures:failures.length, exceptions:b.exceptions.length,
                 bottomAt320:Math.max(...narrow.map(r=>r.bottom))});
    assert.deepEqual(failures.slice(0,3),[]);
    assert.equal(b.exceptions.length,0);
  } finally {
    await b.close();
  }
}
main().catch(e => {console.error(e);process.exitCode=1;});
