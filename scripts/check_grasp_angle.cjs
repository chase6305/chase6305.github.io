#!/usr/bin/env node
// Usage: node scripts/check_grasp_angle.cjs <loopback-baseURL> <CDP-port> [PDF directory]
// The optional native PDF checks use Poppler pdfimages and pdftotext.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {execFileSync} = require('node:child_process');
const {connect} = require('./lib/browser.cjs');

async function check() {
  const base = process.argv[2].replace(/\/$/, '');
  const url = base + '/posts/ai/robust-regression-loss/';
  const browser = await connect(Number(process.argv[3]));
  const {cdp, evaluate, key, navigate, viewport} = browser;
  const card = 'document.querySelector("[data-grasp-angle]")';
  const part = selector => card + '.querySelector(' + JSON.stringify(selector) + ')';
  const text = selector => evaluate(part(selector) + '.textContent');
  async function checkPdf(name, paper, cost) {
    const output = process.argv[4];
    if (!output) return;
    fs.mkdirSync(output, {recursive:true});
    const pdf = path.join(output, name + '.pdf');
    const sizes = await evaluate("[...document.querySelectorAll('.article-figure img')].map(i=>[i.naturalWidth,i.naturalHeight])");
    assert.equal(sizes.length, 2);
    assert.ok(sizes.every(([w,h]) => w > 0 && h > 0));
    const result = await cdp('Page.printToPDF', {paperWidth:paper[0], paperHeight:paper[1],
      printBackground:true, generateTaggedPDF:true});
    fs.writeFileSync(pdf, Buffer.from(result.data, 'base64'));
    const listing = execFileSync('pdfimages', ['-list', pdf], {encoding:'utf8'});
    const objects = listing.trim().split('\n').slice(2).map(line => line.trim().split(/\s+/));
    const chartPages = objects.filter(fields => fields[2] === 'image' &&
      sizes.some(([w,h]) => Number(fields[3]) === w && Number(fields[4]) === h));
    assert.equal(chartPages.length, 2, 'Both original plots must be embedded');
    const pages = execFileSync('pdftotext', ['-layout', pdf, '-'], {encoding:'utf8'}).split('\f');
    chartPages.forEach((fields, index) => {
      const page = pages[Number(fields[0])-1];
      assert.ok(page.match(new RegExp('图\\s*' + (index+1))), 'The caption must stay with its chart');
    });
    assert.ok(pages.some(page => page.includes(cost)), 'The printed loss must reflect the current settings');
  }
  try {
    await viewport(320, 800);
    await navigate(url);
    assert.equal(await text('[data-error-angle]'), '179°');
    assert.equal(await text('[data-cost]'), '0.268825');
    await checkPdf('initial-a4', [8.27, 11.69], '0.268825');
    const range = part('[name=angle]');
    const select = part('[name=threshold]');
    const box = part('[name=swap]');
    await evaluate(range + '.focus()');
    await key('Tab', 'Tab', 9);
    assert.ok(await evaluate('document.activeElement === ' + select));
    await key('Tab', 'Tab', 9);
    assert.ok(await evaluate('document.activeElement === ' + box));
    await key(' ', 'Space', 32);
    assert.equal(await text('[data-error-angle]'), '1°');
    assert.equal(await text('[data-slope]'), '-0.017453');
    assert.ok(await evaluate('document.activeElement === ' + box));
    await checkPdf('swapped-letter', [8.5, 11], '0.000152');
    await evaluate(range + '.focus()');
    await key('End', 'End', 35);
    assert.equal(await text('[data-slope]'), '0.000000');
    await evaluate(box + '.click()');
    assert.equal(await text('[data-slope]'), '左右导数不同');
    await evaluate(range + '.focus()');
    await key('Home', 'Home', 36);
    await key('ArrowRight', 'ArrowRight', 39);
    assert.equal(await text('[data-slope]'), '-0.087266');
    await evaluate('document.documentElement.style.setProperty("font-size","200%","important")');
    assert.ok(await evaluate(card + '.scrollWidth <= ' + card + '.clientWidth + 1'));
    await cdp('Emulation.setEmulatedMedia', {media:'print'});
    assert.ok(await evaluate('!'+part('fieldset')+'.getClientRects().length'));
    assert.match(await text('[data-settings]'), /预测 -179°/);
    await cdp('Emulation.setEmulatedMedia', {media:'screen'});
    assert.ok(await evaluate(part('fieldset')+'.getClientRects().length > 0'));

    await cdp('Network.setBlockedURLs', {urls:['*grasp-angle*.js']});
    await navigate(url + '?script=blocked');
    assert.ok(await evaluate(part('fieldset')+'.hidden'));
    assert.equal(await text('[data-cost]'), '0.268825');
    await cdp('Network.setBlockedURLs', {urls:[]});
    await cdp('Emulation.setScriptExecutionDisabled', {value:true});
    await navigate(url + '?script=off');
    assert.ok(await evaluate(part('fieldset')+'.hidden'));
    assert.equal(await text('[data-slope]'), '+0.087266');
    await checkPdf('native-a4', [8.27, 11.69], '0.268825');
    assert.equal(browser.exceptions.length, 0);
    console.log('Grasp-angle keyboard, focus, enlarged text, print and static fallback passed.');
  } finally {
    await browser.close();
  }
}

check().catch(error => { console.error(error); process.exitCode = 1; });
