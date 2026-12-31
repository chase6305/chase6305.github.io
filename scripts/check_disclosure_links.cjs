// Check links to folded worked examples, including native fragment handling.
// node scripts/check_disclosure_links.cjs <loopback site> <CDP port>
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {connect} = require('./lib/browser.cjs');

async function main() {
  const [base, port] = process.argv.slice(2);
  const site = new URL(base.replace(/\/?$/, '/'));
  assert(['127.0.0.1', 'localhost', '[::1]'].includes(site.hostname));
  const root = path.resolve(__dirname, '..');
  const posts = JSON.parse(fs.readFileSync(path.join(root, 'docs/blog-editorial-review.json'))).posts;
  const cases = posts.filter(post => !post.draft).flatMap(({path: source}) => {
    const markdown = fs.readFileSync(path.join(root, source), 'utf8');
    const ids = [...markdown.matchAll(/<details\b[^>]*\sid="([^"]+)"/g)].map(m => m[1]);
    const route = source.replace(/^content\//, '').replace(/\/index\.md$/, '').replace(/\.md$/, '') + '/';
    return ids.length ? [{url:new URL(route.toLowerCase(),site), ids}] : [];
  });
  assert(cases.length);
  const b = await connect(+port);
  let count = 0, immediate = 0;
  try {
    for (const scripts of [false,true]) {
      await b.cdp('Emulation.setScriptExecutionDisabled', {value:!scripts});
      for (const {url,ids} of cases) {
        await b.navigate(url.href);
        await b.evaluate('document.fonts.ready');
        for (const [width,size] of [[320,100],[320,200],[768,200],[1440,100]]) {
          await b.viewport(width,844);
          await b.evaluate("document.documentElement.style.fontSize='"+size+"%'");
          await b.evaluate('document.fonts.ready');
          for (const id of ids) {
            await b.navigate(url.href + '#' + encodeURIComponent(id));
            await b.pause(50);
            const state = await b.evaluate(`(() => {
              const target = document.querySelector('details:target');
              const label = target?.querySelector(':scope > summary');
              if (!label) return null;
              const rect = label.getBoundingClientRect();
              const nav = document.querySelector('.hextra-nav-container nav');
              const hit = document.elementFromPoint(rect.left+8, rect.top+12);
              return {top:rect.top, bar:nav?.getBoundingClientRect().bottom || 0,
                      visible:label.contains(hit), width:document.documentElement.scrollWidth};
            })()`);
            assert(state && state.top >= state.bar-1 && state.visible && state.width <= width+1,
              JSON.stringify({id,width,size,scripts,state}));
            count++;
          }
        }
      }
    }
    // First reproduce an immediate jump after enlarging text. A wait between
    // those actions hides the stale 64px height until the next observer turn.
    await b.viewport(320,844);
    const example = cases.find(test => test.ids.includes('same-two-frames'));
    assert(example);
    await b.navigate(example.url.href);
    await b.evaluate("document.fonts.ready");
    await b.evaluate("new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done(true))))");
    const offsets = await b.evaluate(`(() => {
      const root = document.documentElement, nav = document.querySelector('.hextra-nav-container nav');
      const old = nav.getBoundingClientRect().bottom;
      root.style.fontSize = '200%';
      const bar = nav.getBoundingClientRect().bottom;
      const nodes = [document.querySelector('#same-two-frames'),document.querySelector('.article-figure')];
      return nodes.map(node => {
        node.scrollIntoView({block:'start', behavior:'instant'});
        return {id:node.id,old,bar,top:node.getBoundingClientRect().top,margin:getComputedStyle(node).scrollMarginTop};
      });
    })()`);
    for(const row of offsets) {
      assert(row.old < row.bar && row.top >= row.bar - 1 && row.top < 820, JSON.stringify(row));
      immediate++;
    }
    assert.deepEqual(b.exceptions,[]);
    console.log(count,'disclosure destinations and',immediate,'immediate reflow jumps passed');
  } finally {
    await b.close();
  }
}
main().catch(error => {console.error(error); process.exitCode = 1;});
