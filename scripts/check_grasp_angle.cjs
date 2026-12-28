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
  const lab = 'document.querySelector("[data-loss-step]")';
  const labPart = selector => lab + '.querySelector(' + JSON.stringify(selector) + ')';
  const labText = selector => evaluate(labPart(selector) + '.textContent');
  async function checkPdf(name, paper, cost) {
    const output = process.argv[4];
    if (!output) return;
    fs.mkdirSync(output, {recursive:true});
    const pdf = path.join(output, name + '.pdf');
    const sizes = await evaluate("[...document.querySelectorAll('.article-figure img')].map(i=>[i.naturalWidth,i.naturalHeight])");
    assert.equal(sizes.length, 4);
    assert.ok(sizes.every(([w,h]) => w > 0 && h > 0));
    const result = await cdp('Page.printToPDF', {paperWidth:paper[0], paperHeight:paper[1],
      printBackground:true, generateTaggedPDF:true});
    fs.writeFileSync(pdf, Buffer.from(result.data, 'base64'));
    const listing = execFileSync('pdfimages', ['-list', pdf], {encoding:'utf8'});
    const objects = listing.trim().split('\n').slice(2).map(line => line.trim().split(/\s+/));
    const chartPages = objects.filter(fields => fields[2] === 'image' &&
      sizes.some(([w,h]) => Number(fields[3]) === w && Number(fields[4]) === h));
    assert.equal(chartPages.length, 4, 'Both illustrations and both plots must be embedded');
    const pages = execFileSync('pdftotext', ['-layout', pdf, '-'], {encoding:'utf8'}).split('\f');
    chartPages.forEach((fields, index) => {
      const page = pages[Number(fields[0])-1];
      assert.ok(page.match(new RegExp('^\\s*图\\s*' + (index+1) + '(?![0-9])', 'm')), 'The caption must stay with its chart');
    });
    assert.ok(pages.some(page => page.includes(cost)), 'The printed loss must reflect the current settings');
    const questions = await evaluate(`[...document.querySelectorAll('details.blog-question')].map(
      question => question.textContent.replace(/\\s/g, ''))`);
    assert.equal(questions.length, 4);
    assert.match(questions[0], /最短角是2°/);
    assert.match(questions[3], /2×\(5−1\)=8.*2×\(3−1\)\+2×\(4−1\)=10/);
    const compactPages = pages.map(page => page.replace(/\s/g, ''));
    for (const question of questions) {
      assert.ok(compactPages.some(page => page.includes(question)),
        name + ': missing or split question, explanation or review link ' + question.slice(0, 28));
    }
  }
  try {
    await viewport(320, 800);
    await navigate(url);
    assert.equal(await text('[data-error-angle]'), '179°');
    assert.equal(await text('[data-cost]'), '0.268825');
    await checkPdf('initial-a4', [8.27, 11.69], '0.268825');
    assert.equal(await evaluate(lab + '.hidden'), false);
    assert.equal(await evaluate(labPart('fieldset') + '.hidden'), false);
    assert.equal(await labText('[data-result]'), '20 mm（不变）');
    assert.equal(await labText('[data-reference]'), '20.1 mm（增加）');
    const reading = labPart('[name=reading]');
    await evaluate(reading + '.focus()');
    for (let i = 0; i < 5; i++) await key('ArrowLeft', 'ArrowLeft', 37);
    assert.equal(await labText('[data-result]'), '20.028125 mm（增加）');
    await key('Home', 'Home', 36);
    assert.equal(await labText('[data-reference]'), '19.9 mm（减少）');
    await key('Tab', 'Tab', 9);
    assert.ok(await evaluate('document.activeElement === ' + labPart('[name=penalty]')));
    await key('ArrowDown', 'ArrowDown', 40);
    assert.match(await labText('[data-result]'), /19.990099/);
    await key('ArrowDown', 'ArrowDown', 40);
    assert.match(await labText('[data-result]'), /减少量小于/);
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
    assert.ok(await evaluate(lab + '.scrollWidth <= ' + lab + '.clientWidth + 1'));
    await cdp('Emulation.setEmulatedMedia', {media:'print'});
    assert.ok(await evaluate('!' + labPart('fieldset') + '.getClientRects().length'));
    assert.ok(await evaluate('!'+part('fieldset')+'.getClientRects().length'));
    assert.match(await text('[data-settings]'), /预测 -179°/);
    // Clear the override so printToPDF can switch to print media itself.
    await cdp('Emulation.setEmulatedMedia', {media:''});
    assert.ok(await evaluate(part('fieldset')+'.getClientRects().length > 0'));

    await cdp('Network.setBlockedURLs', {urls:['*grasp-angle*.js', '*loss-step*.js']});
    await navigate(url + '?script=blocked');
    assert.ok(await evaluate(part('fieldset')+'.hidden'));
    assert.equal(await text('[data-cost]'), '0.268825');
    assert.ok(await evaluate(labPart('fieldset') + '.hidden'));
    assert.equal(await labText('[data-result]'), '20 mm（不变）');
    await cdp('Network.setBlockedURLs', {urls:[]});
    await cdp('Emulation.setScriptExecutionDisabled', {value:true});
    await navigate(url + '?script=off');
    assert.ok(await evaluate(part('fieldset')+'.hidden'));
    assert.equal(await evaluate(lab + '.hidden'), false);
    assert.ok(await evaluate(labPart('fieldset') + '.hidden'));
    assert.equal(await labText('[data-result]'), '20 mm（不变）');
    assert.equal(await labText('[data-reference]'), '20.1 mm（增加）');
    assert.ok(await evaluate('document.body.innerText.includes("20.000037 mm")'));
    assert.equal(await text('[data-slope]'), '+0.087266');
    await checkPdf('native-a4', [8.27, 11.69], '0.268825');
    assert.equal(browser.exceptions.length, 0);
    console.log('Grasp-angle keyboard, focus, enlarged text, print and static fallback passed.');
  } finally {
    await browser.close();
  }
}

check().catch(error => { console.error(error); process.exitCode = 1; });
