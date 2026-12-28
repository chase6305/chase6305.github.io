// node scripts/check_cart_labs.cjs <loopback-site> <CDP port> <output-directory>
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {connect} = require('./lib/browser.cjs');
const {oneStep} = require('../assets/js/cart-lab.js');

async function main() {
  const [base, port, out] = process.argv.slice(2);
  const site = new URL(base.replace(/\/?$/, '/'));
  assert(['127.0.0.1', 'localhost', '[::1]'].includes(site.hostname));
  fs.mkdirSync(out, {recursive:true});
  const b = await connect(+port);
  const {cdp, evaluate} = b;
  const inspect = () => evaluate(`(() => {
    const card = document.querySelector('.cart-lab');
    const value = selector => card.querySelector(selector).textContent;
    return {
      input: card.querySelector('input').checkVisibility(),
      controls: [...card.querySelectorAll('button')].filter(e=>e.checkVisibility()).length,
      feedback: value('[data-cart-advice]'),
      replay: +value('[data-replay-end]'),
      live: +value('[data-live-end]'),
      gap: value('[data-replay-gap]'),
      x: [...card.querySelectorAll('[data-position]')].map(e=>+e.textContent),
      loss: +value('[data-loss]'), slope: +value('[data-slope]').replace('−','-'),
      clipped: [card, ...card.querySelectorAll('*')].filter(e=>e.clientWidth && e.scrollWidth>e.clientWidth+1).map(e=>e.tagName),
      pageWidth: document.documentElement.scrollWidth
    };
  })()`);
  const button = i => "document.querySelectorAll('.cart-lab button')["+i+"]";
  const readStep = () => evaluate(`(() => {
    const el = document.querySelector('.cart-step');
    const read = key => el.querySelector('[data-'+key+']').textContent;
    return {
      rate:+read('rate-label'), next:+read('next'), end:+read('arrival'),
      loss:+read('new-loss'), note:read('conclusion'),
      left:parseFloat(el.querySelector('[data-point]').style.left),
      controls:el.querySelector('input').checkVisibility(),
      clipped:[el,...el.querySelectorAll('*')].filter(x=>x.clientWidth && x.scrollWidth>x.clientWidth+1)
        .map(x=>x.tagName)
    };
  })()`);
  const readStop = () => evaluate(`(() => {
    const el = document.querySelector('.cart-stop');
    const number = key => Number(el.querySelector('[data-'+key+']')?.textContent.replace('−','-'));
    return {
      value:number('setting'), x:number('arrival'), v:number('final'), force:number('force'),
      cost:number('total'), derivative:number('derivative'), note:el.querySelector('[data-verdict]').textContent,
      controls:el.querySelector('input').checkVisibility(),
      clipped:[el,...el.querySelectorAll('*')].filter(e=>e.clientWidth && e.scrollWidth > e.clientWidth+1)
        .map(e=>e.tagName)
    };
  })()`);
  const compare = () => evaluate(`(() => {
    const el = document.querySelector('.cart-compare');
    const values = key => [...el.querySelectorAll('[data-' + key + ']')].map(x =>
      Number(x.textContent.split('，')[0].replace('−','-')));
    return {
      controls: el.querySelector('#compare-input').checkVisibility(),
      clipped: [el,...el.querySelectorAll('*')].filter(x=>x.clientWidth && x.scrollWidth>x.clientWidth+1)
        .map(x=>x.tagName),
      travel: values('distance'), gains: values('extra'),
      votes: ['path','ratio','path-average','ratio-average'].flatMap(values),
      chosen: [...el.querySelectorAll('button[aria-pressed=true]')].map(x=>+x.dataset.choice)
    };
  })()`);
  async function tryComparison(brake, scripts) {
    const initial = await compare();
    assert.equal(initial.controls,scripts);
    if (brake) assert.deepEqual(initial.votes,[-1,1,.5,1]);
    else {
      assert.deepEqual(initial.travel,[10,11,12]);
      assert.deepEqual(initial.gains,[0,.5,1]);
    }
    if (!scripts) return;
    await evaluate("document.getElementById('compare-input').focus()");
    await b.key('Home','Home',36);
    assert.deepEqual((await compare()).chosen,brake?[]:[1]);
    for (const preset of brake?[-1,0,1,2,3]:[1,2,5,10,100]) {
      await b.key('Tab','Tab',9);
      assert.equal(await evaluate('document.activeElement.dataset.choice'),String(preset));
      await b.key('Enter','Enter',13);
      const after = await compare();
      assert.deepEqual(after.chosen,[preset]);
      if (brake) {
        const p = 1-preset, r = (1-.5*p*p)*preset;
        assert.deepEqual(after.votes,[p,r || 0,(p+2)/2,(r+1)/2]);
      } else {
        assert.deepEqual(after.travel,[11-1/preset,11,11+1/preset]);
        assert.deepEqual(after.gains,[.5-.5/preset,.5,.5+.5/preset]);
      }
    }
    if (!brake) {
      await b.key('Tab','Tab',9);
      assert(await evaluate("document.activeElement.hasAttribute('data-balance')"));
      await b.key(' ','Space',32);
      assert.deepEqual((await compare()).travel,[10,10,10]);
    }
    await evaluate("document.getElementById('compare-input').value="+(brake?-.2:2)+
      ";dispatchEvent(new PageTransitionEvent('pageshow',{persisted:true}))");
    const restored = await compare();
    if (brake) assert.deepEqual(restored.votes,[1.2,-.056,1.6,.472]);
    else {
      assert.deepEqual(restored.gains,[.25,.5,.75]);
      assert.deepEqual(restored.travel,[10,10,10]);
    }
  }
  let layouts = 0;
  try {
    for (const [slug, mode, first, end, initialSlope, next] of [
      ['differentiable-simulation', 'speed', 1, 2, -2, 2.4],
      ['analytic-policy-gradient', 'gain', 1.5, 2.25, -2.25, 2.773125]
    ]) {
      const url = new URL('posts/robotics/dynamics/'+slug+'/#try-cart-'+mode, site).href;
      for (const scripts of [false, true]) {
        await cdp('Emulation.setScriptExecutionDisabled', {value: !scripts});
        await b.viewport(320, 844);
        await b.navigate('about:blank');
        await b.navigate(url);
        await evaluate('document.fonts.ready');
        const native = await inspect();
        const initialStop = await readStop();
        const brake = mode==='gain';
        assert.equal(initialStop.controls,scripts);
        assert.equal(initialStop.x,3);
        assert.equal(initialStop.v,2);
        assert.equal(initialStop.force,0);
        if (brake) {
          assert.equal(initialStop.derivative,-4);
          assert.equal(initialStop.cost,2);
        }
        const original = await readStep();
        assert.equal(original.controls,scripts);
        assert.equal(original.rate,.1);
        assert.equal(original.end,next);
        assert.equal(native.input, scripts);
        assert.equal(native.controls, scripts ? 4 : 0);
        assert.deepEqual(native.x, [first,end]);
        assert.equal(native.replay,end);
        assert.equal(native.live,end);
        assert.equal(native.gap,'两车终点重合。');
        assert.equal(native.slope, initialSlope);
        assert.equal(native.loss, .5*(end-3)**2);
        if (scripts) {
          await evaluate("document.querySelector('.cart-lab input').focus()");
          await b.key('ArrowRight','ArrowRight',39);
          assert((await inspect()).x[1]>end);
          await b.key('Tab','Tab',9);
          assert(await evaluate('document.activeElement==='+button(0)));
          await b.key('Enter','Enter',13);
          assert.deepEqual((await inspect()).x, native.x);
          for (const i of [1,2]) {
            await b.key('Tab','Tab',9);
            await b.key('Enter','Enter',13);
            assert(await evaluate('document.activeElement==='+button(i)));
            const current = await inspect();
            if (i===1) {
              assert.equal(current.x[1], next);
              assert(current.loss < native.loss);
            } else {
              assert(current.slope > 0);
              assert(current.feedback.includes(mode==='speed' ? '减速' : '调小'));
            }
          }
          await b.key('Tab','Tab',9);
          await b.key('Enter','Enter',13);
          assert(await evaluate('document.activeElement==='+button(3)));
          await b.key('Tab','Tab',9);
          assert(await evaluate("document.activeElement.matches('.cart-lab summary')"));
          await b.key('Enter','Enter',13);
          assert(await evaluate("document.querySelector('.cart-lab details').open"));
          const trial = await inspect();
          assert.equal(trial.x[1],mode==='gain'?2.2797:2.02);
          assert.equal(trial.live,trial.x[1]);
          assert.equal(trial.replay,mode==='gain'?2.295:2.01);
          assert(trial.gap.includes(mode==='gain'?'右侧 1.53 厘米':'左侧 1 厘米'));
          if (mode==='gain') assert(await evaluate("document.querySelector('[data-cart-travel]').innerText.includes('0.7497')"));
          else {
            assert.equal(await evaluate("document.querySelector('[data-sensor-end]').textContent"),'2.005');
            assert.equal(await evaluate("document.querySelector('[data-sensor-travel]').textContent"),'0.995');
          }
          await evaluate(`const slider=document.querySelector('.cart-lab input');
            slider.value=${mode==='speed'?1.5:1}; slider.dispatchEvent(new Event('input'))`);
          assert.equal((await inspect()).loss,0);
          assert((await inspect()).feedback.includes('无需调整'));
          await evaluate(button(1)+'.click()');
          // The two experiments have independent starting points, even after
          // moving the first slider or returning from the navigation cache.
          await evaluate("document.querySelector('#step-size').focus()");
          await b.key('ArrowRight','ArrowRight',39);
          assert.equal((await readStep()).rate,.11);
          for (const rate of [.1,.25,.5,.6]) {
            await b.key('Tab','Tab',9);
            await b.key('Enter','Enter',13);
            const step = await readStep();
            assert.equal(step.rate, rate);
            assert.equal(await evaluate('+document.activeElement.dataset.rate'), rate);
            const expected = oneStep(rate,mode==='gain');
            assert(Math.abs(step.end-expected.after.end)<1e-10);
            assert(Math.abs(step.left-20*step.end)<.001);
            if (rate===.25 && mode==='speed') assert(step.note.includes('恰好'));
            if (rate===.5 && mode==='speed') assert(step.note.includes('一样远'));
            if (rate===.6) assert(step.note.includes('更远'));
          }
          const rates = await evaluate(`(() => {
            const input = document.querySelector('#step-size');
            return Array.from({length:61}, (_, i) => {
              input.value=i/100;
              input.dispatchEvent(new Event('input'));
              return ['next','arrival','new-loss'].map(key=>
                +document.querySelector('.cart-step [data-'+key+']').textContent);
            });
          })()`);
          for (const [i,[value,end,loss]] of rates.entries()) {
            const r = oneStep(i/100,mode==='gain');
            assert(Math.abs(value-r.next)<1e-10);
            assert(Math.abs(end-r.after.end)<1e-10);
            assert(Math.abs(loss-r.after.loss)<5.01e-9);
            assert.equal(loss===0,r.after.loss===0);
          }
          await evaluate("document.querySelector('#step-size').value=.25;dispatchEvent(new PageTransitionEvent('pageshow',{persisted:true}))");
          assert.equal((await readStep()).rate,.25);
          assert.equal((await inspect()).x[1],next);
        }
        if (scripts) {
          await evaluate("document.querySelector('#stop-input').focus()");
          for (const [key,code,expected] of [['End',35,brake?1:3],['Home',36,brake?0:1.5]]) {
            await b.key(key,key,code);
            assert.equal((await readStop()).value,expected);
          }
          for (const preset of brake?[0,.5,.8,1]:[1.5,2,2.5,3]) {
            await b.key('Tab','Tab',9);
            assert.equal(await evaluate('document.activeElement.dataset.preset'),String(preset));
            await b.key('Enter','Enter',13);
            const stop = await readStop();
            assert.equal(stop.value,preset);
            assert.equal(stop.x,brake?3-preset:3);
            assert(Math.abs(stop.v-(brake ? 2*(1-preset) : 6-2*preset)) < 1e-10);
            assert.equal(stop.note.includes('速度为零'),stop.v===0);
            if (brake) {
              assert.equal(stop.derivative,5*preset-4);
              assert(Math.abs(stop.cost - (preset*preset+stop.v*stop.v)/2) < 1e-10);
            }
          }
          await evaluate("document.querySelector('#stop-input').value="+(brake ? .8 : 2.5)+
            "; dispatchEvent(new PageTransitionEvent('pageshow',{persisted:true}))");
          assert.equal((await readStop()).value,brake ? .8 : 2.5);
        }
        await tryComparison(brake, scripts);
        for (const [width,size] of [[320,100],[320,200],[768,200],[1440,100]]) {
          await b.viewport(width,844);
          await evaluate("document.documentElement.style.fontSize='"+size+"%';document.fonts.ready");
          for (const theme of scripts ? ['light','dark','warm'] : ['native']) {
            if (scripts) await evaluate("document.querySelector('[data-item="+theme+"]').click()");
            await b.pause(100);
            const state = await inspect();
            assert.deepEqual((await compare()).clipped,[]);
            assert.deepEqual((await readStep()).clipped,[]);
            assert.deepEqual((await readStop()).clipped,[]);
            assert.deepEqual(state.clipped,[],JSON.stringify({width,size,theme,state}));
            assert(state.pageWidth <= width+1);
            assert.equal(state.x[1],scripts?next:end);
            layouts++;
          }
        }
        await evaluate("document.documentElement.style.fontSize='100%'; document.querySelector('.cart-lab').scrollIntoView({block:'center'})");
        await b.pause(150);
        await b.screenshot(path.join(out, mode+'-'+(scripts?'selected':'native')+'.png'));
        await cdp('Emulation.setEmulatedMedia',{media:'print'});
        const paper = await inspect();
        const printed = await readStep();
        const stopPaper = await readStop();
        const printedComparison = await compare();
        assert(!printedComparison.controls);
        if (brake) assert.deepEqual(printedComparison.votes,scripts?[1.2,-.056,1.6,.472]:[-1,1,.5,1]);
        else assert.deepEqual(printedComparison.gains,scripts?[.25,.5,.75]:[0,.5,1]);
        assert(!stopPaper.controls);
        assert.equal(stopPaper.v,scripts ? (brake ? .4 : 1) : 2);
        assert(!printed.controls);
        assert.equal(printed.rate,scripts ? .25 : .1);
        assert(!paper.input && !paper.controls);
        assert.equal(paper.x[1],scripts?next:end);
        await cdp('Emulation.setEmulatedMedia',{media:'screen'});
        assert.equal((await inspect()).input,scripts);
      }
    }
    assert.deepEqual(b.exceptions,[]);
    console.log(layouts,'cart layouts, slider, keyboard presets and print states passed');
  } finally {
    await b.close();
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
