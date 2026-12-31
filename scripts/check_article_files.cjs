#!/usr/bin/env node
// Test native article file fragments, download names and chapter links.
// Use a private loopback Chrome endpoint, serially with other keyboard checks.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {connect} = require('./lib/browser.cjs');

async function check() {
  const [base, port, output, ...flags] = process.argv.slice(2);
  const origin = new URL(base);
  assert(['127.0.0.1', 'localhost', '[::1]'].includes(origin.hostname));
  fs.mkdirSync(output, {recursive: true});
  const folder = fs.mkdtempSync(path.resolve(output, 'downloads-'));
  const b = await connect(Number(port));
  const {cdp, evaluate} = b;
  const results = {layouts: [], downloads: [], history: [], failures: [], exceptions:b.exceptions};
  const waitFor = async condition => {
    const end = Date.now() + 5000;
    while (!await condition()) {
      if (Date.now() >= end) throw Error('Timeout: ' + condition);
      await b.pause(40);
    }
  };
  const download = async ext => {
    if (results.downloads.some(row => row.name.endsWith(ext))) return;
    const file = await evaluate(`(() => {
      const link = document.querySelector('.blog-file [download$="${ext}"]');
      if (!link) return;
      link.scrollIntoView({block:'center'});
      link.focus();
      return {name:link.download, href:link.href, page:location.href};
    })()`);
    if (!file) return;
    assert.equal(path.basename(file.name), file.name);
    assert.equal(new URL(file.href).origin, origin.origin);
    const target = path.join(folder, file.name);
    assert(!fs.existsSync(target));
    const response = await fetch(file.href, {redirect:'error'});
    assert(response.ok);
    const reference = Buffer.from(await response.arrayBuffer());
    await b.key('Enter','Enter',13);
    await waitFor(() => fs.existsSync(target) && fs.statSync(target).size === reference.length);
    assert(fs.readFileSync(target).equals(reference));
    assert.equal(await evaluate('location.href'), file.page);
    results.downloads.push({...file, bytes:reference.length});
  };
  try {
    await b.navigate(new URL('posts/', origin).href);
    const inventory = await evaluate('JSON.parse(document.getElementById("blog-filter-data").textContent).articles');
    const available = inventory.filter(row => row.files.length);
    const samples = [available.find(row => row.files.length === 1),
      available.reduce((a, z) => a.files.length > z.files.length ? a : z),
      ...['.zip', '.csv', '.py'].map(ext => available.find(row => row.files.some(name => name.endsWith(ext))))];
    assert(samples.every(Boolean));
    await cdp('Page.setDownloadBehavior', {behavior:'allow', downloadPath:folder});
    for (const scripts of [true, false]) {
      await cdp('Emulation.setScriptExecutionDisabled', {value:!scripts});
      for (const [width, size] of [[320,100],[320,200],[1440,100],[1440,200]]) {
        await b.viewport(width,840);
        const rows = flags.includes('--all-articles') && (width === 320 || size === 100)
          ? available : [...new Set(samples)];
        for (const row of rows) {
          const url = new URL(row.url, origin);
          assert.equal(url.origin, origin.origin);
          if (size === 100) url.hash = 'article-files';
          await b.navigate(url.href);
          if (size === 200) {
            await evaluate("document.documentElement.style.fontSize = '200%'; document.fonts.ready");
            await evaluate("location.hash = 'article-files'");
          }
          await evaluate('document.fonts.ready');
          await b.pause(45);
          const state = await evaluate(`(() => {
            const area = document.querySelector('.blog-files');
            const target = document.querySelector(':target');
            const heading = area.querySelector('summary') || area.querySelector(':scope > span');
            const links = [...area.querySelectorAll('a[download]')];
            const nav = document.querySelector('.hextra-nav-container nav').getBoundingClientRect().bottom;
            const top = heading.getBoundingClientRect().top;
            const first = links[0].getBoundingClientRect();
            const issues = [];
            if (target?.id !== 'article-files' || !area.contains(target)) issues.push('fragment');
            if (area.matches('details:not([open])')) issues.push('closed');
            if (first.top < nav - 1 || first.top > innerHeight - 44 || top < nav - 1) issues.push('position');
            if (document.documentElement.scrollWidth > document.documentElement.clientWidth + 1) issues.push('page width');
            for (const link of area.querySelectorAll('summary, a')) {
              const r = link.getBoundingClientRect();
              if (r.height < 44 || r.left < 0 || r.right > innerWidth || link.scrollWidth > link.clientWidth + 1)
                issues.push(link.textContent.trim() + ' size');
            }
            return {top, nav, first:first.top, count:links.length, issues};
          })()`);
          if (state.count !== row.files.length) state.issues.push('inventory');
          const record = {url:row.url, scripts, width, size, ...state};
          results.layouts.push(record);
          if (state.issues.length) {
            results.failures.push(record);
            if (results.failures.length <= 3) await b.screenshot(path.join(output, 'failure-' + results.failures.length + '.png'));
            continue;
          }
          if (size === 100 && width === 320 && scripts)
            for (const ext of ['.py','.zip','.csv']) if (row.files.some(name => name.endsWith(ext))) await download(ext);
          if (scripts && row === samples[1]) {
            const top = await evaluate(`(() => {
              const link = [...document.querySelectorAll('.blog-file a[href^="#"]')].at(-1);
              window.lastFileJump = link;
              link.scrollIntoView({block:'center'});
              link.focus();
              return link.getBoundingClientRect().top;
            })()`);
            await b.key('Enter', 'Enter', 13);
            await waitFor(() => evaluate('document.activeElement === document.querySelector(":target")'));
            await evaluate('history.back()');
            await waitFor(() => evaluate('location.hash === "#article-files" && document.activeElement === lastFileJump'));
            const after = await evaluate('lastFileJump.getBoundingClientRect().top');
            assert(Math.abs(after - top) <= 1, JSON.stringify({width,size,top,after}));
            results.history.push({width,size,top,after});
          }
          const chapters = await evaluate(`(() => {
            const issues = [];
            const jumps = [...document.querySelectorAll('.blog-file a[href^="#"]')];
            for (const link of jumps) {
              link.click();
              const id = decodeURIComponent(link.hash.slice(1));
              const chapter = document.getElementById(id);
              const top = chapter.getBoundingClientRect().top;
              const nav = document.querySelector('.hextra-nav-container nav').getBoundingClientRect().bottom;
              if (!chapter.matches('h2,h3,h4,h5,h6') || location.hash !== link.hash || top < nav - 1 ||
                  top >= innerHeight - 24 || (${scripts} && document.activeElement !== chapter)) issues.push({id, top, nav});
            }
            return {links:jumps.length, issues};
          })()`);
          record.links = chapters.links;
          if (chapters.issues.length) results.failures.push({...record, issues:chapters.issues});
        }
      }
    }
    const jumps = results.layouts.reduce((n, row) => n + (row.links || 0), 0);
    assert.deepEqual(results.failures.slice(0,3), []);
    assert.equal(results.downloads.length, 3);
    assert.deepEqual(b.exceptions, []);
    console.log('Passed', results.layouts.length, 'file lists,', jumps, 'chapter links and three real downloads.');
  } finally {
    fs.writeFileSync(path.join(output,'results.json'), JSON.stringify(results,null,2) + '\n');
    await cdp('Page.setDownloadBehavior', {behavior:'default'}).catch(() => {});
    await b.close();
    fs.rmSync(folder, {recursive:true, force:true});
  }
}
check().catch(error => {console.error(error); process.exitCode = 1;});
