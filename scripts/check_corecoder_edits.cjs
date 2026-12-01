// Replay the downloaded CoreCoder edit records with native controls on a loopback preview.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {execFileSync} = require('node:child_process');
const {connect} = require('./lib/browser.cjs');

const [base, port, output] = process.argv.slice(2);
const url = new URL('posts/ai/corecoder/', base.replace(/\/?$/, '/'));
const reference = require('../content/posts/ai/corecoder/assets/edit-cases.json');
const root = 'document.querySelector("[data-corecoder-edit]")';

async function main() {
  fs.mkdirSync(output, {recursive: true});
  const browser = await connect(Number(port));
  const read = expression => browser.evaluate(`(() => { const card = ${root}; return (${expression}); })()`);
  const narrow = () => read('document.documentElement.scrollWidth <= innerWidth && card.scrollWidth <= card.clientWidth + 1');
  const choice = name => read(`card.querySelector('[name="${name}"]').value`);

  async function select(name, index) {
    await read(`card.querySelector('[name="${name}"]').focus()`);
    await browser.key('Home', 'Home', 36);
    for (let i = 0; i < index; i++) await browser.key('ArrowDown', 'ArrowDown', 40);
    assert.equal(await read('document.activeElement.name'), name);
  }

  async function checkRecord(gate, target) {
    const row = reference.cases.find(c => c.gate === gate && c.target === target);
    const view = await read(`Object.fromEntries(['add', 'subtract', 'add-test', 'subtract-test',
      'old', 'new', 'prompts', 'count', 'undo', 'receipt'].map(k => [k, card.querySelector('[data-' + k + ']').textContent]))`);
    assert.deepEqual(view, {
      add: String(row.values[0]), subtract: String(row.values[1]),
      'add-test': row.tests.test_add === 'passed' ? '通过' : '失败',
      'subtract-test': row.tests.test_subtract === 'passed' ? '通过' : '失败',
      old: row.old_string, new: row.new_string, prompts: String(row.prompts),
      count: String(row.checkpoints), undo: row.undo, receipt: row.receipt,
    }, gate + '/' + target);
  }

  try {
    await browser.viewport(320);
    await browser.navigate(url.href + '#edit-lab');
    assert.equal(await read('card.querySelector("[data-controls]").hidden'), false);
    await read('card.querySelector("summary").focus()');
    await browser.key('Enter', 'Enter', 13);
    for (const [g, gate] of ['allow', 'deny', 'plan'].entries()) {
      await select('gate', g);
      assert.equal(await choice('gate'), gate);
      for (const [t, target] of ['line', 'add', 'subtract'].entries()) {
        await select('target', t);
        assert.equal(await choice('target'), target);
        await checkRecord(gate, target);
        assert.equal(await read('card.querySelector("details").open'), true);
        assert(await narrow());
      }
    }

    await select('gate', 0);
    await select('target', 2);
    await browser.cdp('Emulation.setEmulatedMedia', {features: [
      {name: 'prefers-color-scheme', value: 'dark'}, {name: 'forced-colors', value: 'active'},
    ]});
    await browser.evaluate("document.documentElement.style.fontSize = '200%'");
    assert(await narrow(), '320px with 200% text and forced colors');
    await read('card.scrollIntoView({block: "start"})');
    await browser.screenshot(path.join(output, 'corecoder-edit-narrow.png'));

    await browser.viewport(1440);
    await browser.cdp('Emulation.setEmulatedMedia', {features: []});
    await browser.evaluate("document.documentElement.style.fontSize = ''");
    await browser.cdp('Emulation.setEmulatedMedia', {media: 'print'});
    assert.equal(await read('getComputedStyle(card.querySelector("[data-controls]")).display'), 'none');
    assert.equal(await read('card.querySelector("[data-choice]").textContent.includes("subtract")'), true);
    await browser.cdp('Emulation.setEmulatedMedia', {media: ''});
    const pdf = await browser.cdp('Page.printToPDF', {
      paperWidth: 8.27, paperHeight: 11.69, printBackground: true, generateTaggedPDF: true,
    });
    const file = path.join(output, 'corecoder-edit.pdf');
    fs.writeFileSync(file, Buffer.from(pdf.data, 'base64'));
    const pages = execFileSync('pdftotext', ['-layout', file, '-'], {encoding: 'utf8'})
      .split('\f').map(page => page.replace(/\s+/g, ''));
    for (const excerpt of ['要查找的原文old_stringdefsubtract(a,b):returna-b',
                           '请求替换成的文本new_stringdefsubtract(a,b):returna+b']) {
      assert(pages.some(page => page.includes(excerpt)), 'Print split or lost ' + excerpt);
    }
    await checkRecord('allow', 'subtract');

    for (const fallback of ['blocked', 'disabled']) {
      if (fallback === 'blocked') {
        await browser.cdp('Network.setBlockedURLs', {urls: ['*corecoder-edit*.js']});
      } else {
        await browser.cdp('Network.setBlockedURLs', {urls: []});
        await browser.cdp('Emulation.setScriptExecutionDisabled', {value: true});
      }
      await browser.viewport(320);
      await browser.navigate(url.href);
      assert.equal(await read('card.querySelector("[data-controls]").hidden'), true, fallback);
      await checkRecord('allow', 'line');
      await read('card.querySelector("summary").focus()');
      await browser.key('Enter', 'Enter', 13);
      assert.equal(await read('card.querySelector("details").open'), true);
      assert(await narrow());
    }
    assert.equal(browser.exceptions.length, 0, JSON.stringify(browser.exceptions));
    console.log('9 keyboard selections, receipt text, 200% reflow, print, and both native fallbacks passed');
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
