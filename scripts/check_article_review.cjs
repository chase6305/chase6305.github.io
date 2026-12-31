#!/usr/bin/env node
// Exercise a long grouped self-test, history traversal and desktop contents.
// Run serially on a private loopback Chrome instance with scripts enabled.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {connect} = require('./lib/browser.cjs');

async function check() {
  const [base, port, output] = process.argv.slice(2);
  const url = base.replace(/\/$/, '') + '/posts/ai/pyrua-lean/';
  fs.mkdirSync(output, {recursive: true});
  const b = await connect(Number(port));
  const {evaluate, key, cdp} = b;
  const report = {layouts: [], exceptions: b.exceptions};
  const frames = () => evaluate('new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done(true))))');
  async function until(condition) {
    const deadline = Date.now() + 4000;
    while (!await evaluate(condition)) {
      if (Date.now() >= deadline) throw Error('Timed out waiting for ' + condition);
      await b.pause(30);
    }
  }
  async function contents() {
    await until('toc.querySelector("a[aria-current=location]")?.hash === "#self-check"');
    const visible = await evaluate(`(() => {
      const active = toc.querySelectorAll('a[aria-current="location"]');
      const outer = toc.getBoundingClientRect(), inner = active[0].getBoundingClientRect();
      return active.length === 1 && inner.top >= outer.top - 1 && inner.bottom <= outer.bottom + 1
        && document.activeElement === document.querySelector(':target');
    })()`);
    assert.equal(visible, true, 'The active chapter must be visible without taking focus');

    // Changing the article position must not displace an independently
    // focused list item. Activating a list link transfers focus to its heading.
    await evaluate(`toc.scrollTop = 0; toc.querySelector('a').focus({preventScroll:true});
      document.getElementById('worked-case').scrollIntoView()`);
    await until('toc.querySelector("a[aria-current=location]")?.hash === "#worked-case"');
    assert(await evaluate('toc.scrollTop === 0 && document.activeElement === toc.querySelector("a")'));
    await key('Enter', 'Enter', 13);
    await frames();
    assert(await evaluate('document.activeElement === document.querySelector(":target").closest("h2,h3,h4")'));

    // A hovered contents panel may be scrolled separately with the wheel.
    const panel = await evaluate(`(() => {
      toc.scrollTop = 0;
      const box = toc.getBoundingClientRect();
      return {x:box.left + 20, y:box.top + 20};
    })()`);
    await cdp('Input.dispatchMouseEvent', {type:'mouseMoved', ...panel});
    await until('toc.matches(":hover")');
    await evaluate('guide.click()');
    await frames();
    assert.equal(await evaluate('toc.scrollTop'), 0);
    await cdp('Input.dispatchMouseEvent', {type:'mouseMoved', x:1, y:1});
  }
  try {
    for (const width of [320, 768, 1440]) for (const size of [100, 200]) {
      await b.viewport(width, 840);
      await b.navigate(url);
      await evaluate(`document.documentElement.style.fontSize = "${size}%"; document.fonts.ready`);
      await evaluate(`
        window.guide = document.querySelector('.blog-reading-guide a[href="#self-check"]');
        window.toc = document.querySelector('.hextra-toc .hextra-scrollbar');
        window.questions = [...document.querySelectorAll('.blog-question')];
        window.tools = document.querySelector('.blog-review-tools');
        window.allAnswers = tools.querySelector('button');
        window.lastAnswer = questions.at(-1);
        window.review = lastAnswer.querySelector('a[href^="#"]');
        window.count = () => tools.querySelector('span').textContent;
        guide.click()
      `);
      await frames();
      if (width >= 1280) await contents();
      const n = await evaluate('questions.length');
      assert(n > 10);
      const status = value => '已展开 ' + value + ' / ' + n + ' 题';
      assert.equal(await evaluate('count()'), status(0));
      await evaluate('allAnswers.focus()');
      await key('Enter', 'Enter', 13);
      assert.equal(await evaluate('count()'), status(n));
      assert(await evaluate('questions.every(q => q.open) && document.activeElement === allAnswers'));
      await key(' ', 'Space', 32);
      assert.equal(await evaluate('count()'), status(0));
      assert(await evaluate('questions.every(q => !q.open) && document.activeElement === allAnswers'));
      assert(await evaluate('tools.scrollWidth <= tools.clientWidth + 1 && allAnswers.getBoundingClientRect().height >= 44'));
      await evaluate('lastAnswer.querySelector("summary").focus()');
      await key('Enter', 'Enter', 13);
      await key('Tab', 'Tab', 9);
      await until('count() === ' + JSON.stringify(status(1)));
      assert(await evaluate('document.activeElement === review'));
      await evaluate('review.scrollIntoView({block:"center"})');
      await frames();
      const before = await evaluate('({hash:location.hash, top:review.getBoundingClientRect().top, state:history.state})');
      await key('Enter', 'Enter', 13);
      await until('location.hash === review.hash');
      assert(await evaluate('document.activeElement === document.querySelector(":target").closest("h2,h3,h4")'));
      for (let trip = 0; trip < 2; trip++) {
        if (trip) {
          await evaluate('history.forward()');
          await until('location.hash === review.hash');
        }
        await evaluate('history.back()');
        await until('document.activeElement === review');
        await frames();
        const after = await evaluate('({hash:location.hash, top:review.getBoundingClientRect().top, state:history.state})');
        assert.equal(after.hash, before.hash);
        assert.deepEqual(after.state, before.state);
        assert(Math.abs(before.top - after.top) <= 1, JSON.stringify({width,size,before,after}));
      }
      await key('Tab', 'Tab', 9);
      await frames();
      assert(await evaluate('document.activeElement !== review'));
      const saved = await evaluate('questions.map(q => q.open)');
      await cdp('Emulation.setEmulatedMedia', {media:'print'});
      await until('questions.every(q => q.open)');
      assert(await evaluate('!tools.getClientRects().length'));
      await cdp('Emulation.setEmulatedMedia', {media:''});
      await until('questions.filter(q => q.open).length === 1');
      await frames();
      assert.deepEqual(await evaluate('questions.map(q => q.open)'), saved);
      assert.equal(await evaluate('count()'), status(1));
      report.layouts.push({width, size, n, contents:width >= 1280, before});
    }
    // Changing text size and activating a chapter can happen in one task.
    // Cover both adding and removing hints above the destination. Waiting a
    // frame before clicking hides the race with the ResizeObserver callback.
    await b.viewport(1440, 840);
    await b.navigate(url);
    await evaluate('document.fonts.ready');
    await frames();
    report.reflow = [];
    const measure = `(() => {
      const target = document.getElementById('self-check');
      const list = document.querySelector('.hextra-toc .hextra-scrollbar');
      return {top: target.getBoundingClientRect().top,
        margin: parseFloat(getComputedStyle(target).scrollMarginTop),
        focus: document.activeElement === target,
        active: list.querySelector('a[aria-current="location"]')?.hash,
        hints: [...document.querySelectorAll('.blog-table-scroll-hint, .blog-math-scroll-hint')]
          .filter(el => el.getClientRects().length).length};
    })()`;
    for (const size of [200, 100]) {
      const immediate = await evaluate(`(() => {
        const guide = document.querySelector('.blog-reading-guide a[href="#self-check"]');
        guide.focus();
        document.documentElement.style.fontSize = '${size}%';
        guide.click();
        return ${measure};
      })()`);
      await frames(); await frames();
      const settled = await evaluate(measure);
      report.reflow.push({size, immediate, settled});
      assert(immediate.focus && settled.focus);
      assert(Math.abs(immediate.top - immediate.margin) <= 1, JSON.stringify(immediate));
      assert(Math.abs(immediate.top - settled.top) <= 1, JSON.stringify({immediate, settled}));
      assert.equal(settled.active, '#self-check');
    }
    assert(report.reflow[0].settled.hints > report.reflow[1].settled.hints,
      'The selected article must exercise a real change in the number of hints.');
    assert.deepEqual(b.exceptions, []);
    console.log('Passed ' + report.layouts.length + ' answer, history and print layouts with desktop contents checks.');
  } finally {
    fs.writeFileSync(path.join(output,'results.json'), JSON.stringify(report,null,2) + '\n');
    await b.close();
  }
}
check().catch(error => {console.error(error); process.exitCode = 1;});
