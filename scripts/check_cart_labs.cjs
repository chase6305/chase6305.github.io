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
    const clipped = el => {
      if (!el.clientWidth) return false;
      if (!el.matches('.cart-lab__road')) return el.scrollWidth > el.clientWidth + 1;
      // A point centered at the last tick extends half a diameter into
      // the track margin. Check both edges against the containing row.
      const row = el.parentElement.getBoundingClientRect();
      const point = el.querySelector('span').getBoundingClientRect();
      return point.left < row.left - 1 || point.right > row.right + 1 ||
        (el.scrollWidth > el.clientWidth + 1 && getComputedStyle(el).overflowX !== 'visible');
    };
    return {
      input: card.querySelector('input').checkVisibility(),
      controls: [...card.querySelectorAll('button')].filter(e=>e.checkVisibility()).length,
      feedback: value('[data-cart-advice]'),
      pair: ['paired-value','paired-first','paired-end','paired-loss','original-slope','paired-slope']
        .map(key => +value('[data-'+key+']').replace('−','-')),
      note: value('[data-paired-advice]'),
      comparison: card.dataset.cart === 'feedback'
        ? ['half-end','early-cm','late-cm'].map(key=>+value('[data-'+key+']').replace('−','-'))
        : value('[data-speed-slopes]'),
      replay: +value('[data-replay-end]'),
      live: +value('[data-live-end]'),
      gap: value('[data-replay-gap]'),
      estimate: +value('[data-estimate]'),
      actual: +value('[data-actual]'),
      offset: +value('[data-offset]'),
      x: [...card.querySelectorAll('[data-position]')].map(e=>+e.textContent),
      loss: +value('[data-loss]'), slope: +value('[data-slope]').replace('−','-'),
      clipped: [card, ...card.querySelectorAll('*')].filter(clipped).map(e=>e.tagName),
      smallTargets: [...document.querySelectorAll(':is(.cart-lab,.cart-step,.cart-stop) :is(button,summary)')]
        .filter(e=>e.checkVisibility() && (e.offsetWidth<44 || e.offsetHeight<44)).map(e=>e.textContent),
      pageWidth: document.documentElement.scrollWidth
    };
  })()`);
  // Buttons describe the current setting, even after a deep link, a
  // keyboard step between presets, or history restoring the slider.
  const checkPresets = async () => {
    const errors = await evaluate(`(() => {
      const issues = [];
      for (const [selector,attr] of [['.cart-lab','value'],['.cart-stop','preset'],['.cart-step','rate']]) {
        const panel=document.querySelector(selector), input=panel.querySelector('input');
        const buttons=[...panel.querySelectorAll('button[data-'+attr+']')];
        const initial=input.value;
        const verify=()=>{
          const current=buttons.filter(el=>el.getAttribute('aria-current')==='true');
          const expected=buttons.find(el=>+el.dataset[attr]===input.valueAsNumber);
          if (current.length!==Number(!!expected) || current[0]!==expected) issues.push([selector,input.value]);
        };
        verify();
        for(const button of buttons){
          button.click();
          verify();
          const setting=input.valueAsNumber;
          if (setting===+input.max) input.stepDown();
          else input.stepUp();
          input.dispatchEvent(new Event('input',{bubbles:true}));
          verify();
        }
        input.value=initial;
        dispatchEvent(new PageTransitionEvent('pageshow',{persisted:true}));
        verify();
      }
      return issues;
    })()`);
    assert.deepEqual(errors, []);
  };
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
    const axis = el.querySelector('.shot-scale');
    let placement = null;
    if (axis) {
      const track = axis.querySelector('.shot-track');
      const box = track.getBoundingClientRect();
      const marker = axis.querySelector('i').getBoundingClientRect();
      const band = getComputedStyle(track,'::after');
      const x = u => box.width * (u+2) / 5;
      const edges = [...axis.querySelectorAll('span')].map(label => label.getBoundingClientRect());
      const bounds = axis.parentElement.getBoundingClientRect();
      placement = {
        deviation: Math.abs(marker.left + marker.width/2 - box.left - x(values('action')[0])),
        bandStart: Math.abs(parseFloat(band.left)-x(1-Math.SQRT2)),
        bandWidth: Math.abs(parseFloat(band.width)-box.width * 2*Math.SQRT2/5),
        labels: edges.length===4 && edges.every((label,i)=>
          label.width>0 && label.left>=bounds.left-1 && label.right<=bounds.right+1 &&
          (!i || label.left>edges[i-1].right))
      };
    }
    return {
      placement,
      controls: el.querySelector('#compare-input').checkVisibility(),
      clipped: [el,...el.querySelectorAll('*')].filter(x=>x.clientWidth && x.scrollWidth>x.clientWidth+1)
        .map(x=>x.tagName),
      travel: values('distance'), gains: values('extra'),
      steps: [...el.querySelectorAll('.shot-work [role=status] span')].map(node=>node.textContent),
      probe: ['next','gain','weight','change'].flatMap(key=>values('shot-'+key)),
      votes: ['path','ratio','path-average','ratio-average'].flatMap(values),
      chosen: [...el.querySelectorAll('button[aria-pressed=true]')].map(x=>+x.dataset.choice)
    };
  })()`);
  const verifyScale = ({placement}) => {
    assert(placement && placement.labels && placement.deviation < .6 &&
           placement.bandStart < .6 && placement.bandWidth < .6, JSON.stringify(placement));
  };
  async function tryComparison(brake, scripts) {
    const initial = await compare();
    assert.equal(initial.controls,scripts);
    if (brake) {
      assert.deepEqual(initial.probe,[2.01,-.01005,1.02015,.010075]);
      assert.deepEqual(initial.votes,[-1,1,.5,1]);
      assert.deepEqual(initial.steps,['−½ × 1² = −0.5','−0.5 − (−1) = +0.5','1 − 2 = −1','0.5 × (2 − 0) = +1']);
      await evaluate("document.querySelector('.shot-work summary').focus()");
      await b.key('Enter','Enter',13);
      assert(await evaluate("document.querySelector('.shot-work').open"));
    }
    else {
      assert.deepEqual(initial.travel,[10,11,12]);
      assert.deepEqual(initial.gains,[0,.5,1]);
    }
    if (!scripts) return;
    if (brake) {
      // Sweep the two endpoints and both changes of sign around the open score interval.
      for (let i=-20;i<=30;i++) {
        await evaluate("document.getElementById('compare-input').value="+i/10+
          ";document.getElementById('compare-input').dispatchEvent(new Event('input',{bubbles:true}))");
        const state = await compare();
        verifyScale(state);
        const u=i/10;
        const fmt=(x, sign=false)=>(sign && x>0?'+':'')+String(x).replace('-','−');
        const term=u<0?'('+fmt(u)+')':fmt(u);
        const reward=-((i-10)**2)/200, advantage=(200-(i-10)**2)/200;
        assert.deepEqual(state.steps, [
          '−½ × '+fmt(Math.abs(10-i)/10)+'² = '+fmt(reward,true),
          fmt(reward)+' − (−1) = '+fmt(advantage,true),
          '1 − '+term+' = '+fmt((10-i)/10,true),
          fmt(advantage)+' × ('+fmt(u)+' − 0) = '+fmt((200-(i-10)**2)*i/2000,true)
        ]);
        const weight=Math.exp(-.5*(u-.01)**2)/Math.exp(-.5*u**2);
        const expected=[u+.01,.01*(1-u)-.00005,weight,advantage*(weight-1)];
        assert.equal(state.probe.length,expected.length);
        expected.forEach((number,j)=>assert(Math.abs(state.probe[j]-number)<5.01e-7, u+' vs '+number));
        assert.equal(state.votes[0],(10-i)/10);
        assert.equal(state.votes[1],(200-(i-10)**2)*i/2000 || 0);
      }
    }
    await evaluate("document.getElementById('compare-input').focus()");
    await b.key('Home','Home',36);
    assert.deepEqual((await compare()).chosen,brake?[]:[1]);
    for (const preset of brake?[-1,-.2,0,1,2,2.4,2.5,3]:[1,2,5,10,100]) {
      await b.key('Tab','Tab',9);
      assert.equal(await evaluate('document.activeElement.dataset.choice'),String(preset));
      await b.key('Enter','Enter',13);
      const after = await compare();
      assert.deepEqual(after.chosen,[preset]);
      if (brake) {
        const p = 1-preset, r = (1-.5*p*p)*preset;
        assert.deepEqual(after.votes,[p,r || 0,(p+2)/2,(r+1)/2].map(n=>Number(n.toFixed(8))));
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
        const converted = await evaluate(`Array.from(document.querySelectorAll('[data-step-units] b'),
           el => +el.textContent)`);
        assert.deepEqual(converted, brake ? [.1,2250.5,.00001,.725] : [.1,120,240]);
        await evaluate("document.querySelector('[data-step-units] summary').focus()");
        await b.key('Enter','Enter',13);
        assert(await evaluate("document.querySelector('[data-step-units]').open"));
        assert.equal(original.end,next);
        assert.equal(native.input, scripts);
        assert.equal(native.controls, scripts ? 4 : 0);
        assert.deepEqual(native.x, [first,end]);
        assert.deepEqual(native.pair, brake ? [1.5,4.5,2.25,.28125,-2.25,2.25] : [2,2,4,.5,-2,2]);
        assert(native.note.includes(brake ? '调大增益' : '加速'));
        await evaluate("document.querySelector('[data-cart-pair] summary').focus()");
        await b.key('Enter','Enter',13);
        assert(await evaluate("document.querySelector('[data-cart-pair]').open"));
        assert.deepEqual(native.comparison,brake ? [2.25,0,0] : '甲 −2（加速），乙 −1（加速），丙 −0.5（加速）。');
        assert.equal(native.replay,end);
        assert.equal(native.live,end);
        assert.equal(native.estimate,end);
        assert.equal(native.actual,end);
        assert.equal(native.offset,0);
        assert.equal(native.gap,'两车终点重合。');
        assert.equal(native.slope, initialSlope);
        assert.equal(native.loss, .5*(end-3)**2);
        if (scripts) {
          await checkPresets();
          await evaluate("document.querySelector('.cart-lab input').focus()");
          await b.key('ArrowRight','ArrowRight',39);
          assert((await inspect()).x[1]>end);
          // Speed ticks by .01 and hits the fourth preset. Gain ticks by .005.
          assert.equal(await evaluate("document.querySelector('.cart-lab button[aria-current]')?.dataset.value ?? null"),
            brake ? null : '1.01');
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
          assert.equal(trial.estimate,mode==='gain'?2.28:2.02);
          assert.equal(trial.actual,trial.live);
          assert.equal(trial.offset,mode==='gain' ? .03 : 0);
          assert.deepEqual(trial.comparison,mode==='gain'
            ? [2.265,1.5,1.47] : '甲 −1.96（加速），乙 −0.99（加速），丙 −0.4975（加速）。');
          assert.equal(trial.replay,mode==='gain'?2.295:2.01);
          assert(trial.gap.includes(mode==='gain'?'右侧 1.53 厘米':'左侧 1 厘米'));
          if (mode==='gain') assert(await evaluate("document.querySelector('[data-cart-travel]').innerText.includes('0.7497')"));
          else {
            assert.equal(await evaluate("document.querySelector('[data-sensor-end]').textContent"),'2.005');
            assert.equal(await evaluate("document.querySelector('[data-sensor-travel]').textContent"),'0.995');
          }
          await b.key('Tab','Tab',9);
          assert(await evaluate("document.activeElement.matches('[data-cart-estimate] summary')"));
          await b.key('Enter','Enter',13);
          assert(await evaluate("document.querySelector('[data-cart-estimate]').open"));
          if (mode==='gain') {
            for (const [gain,estimate,actual] of [[.6,2.55,2.52],[.4,1.95,1.92]]) {
              await evaluate(`(() => {
                const input = document.querySelector('.cart-lab input');
                input.value = ${gain};
                input.dispatchEvent(new Event('input'));
              })()`);
              const read = await inspect();
              assert.equal(read.estimate,estimate);
              assert.equal(read.actual,actual);
              assert.deepEqual(read.comparison, gain === .6 ? [2.4,15,12] : [2.1,-15,-18]);
              assert.equal(read.offset,3);
              assert.deepEqual(read.clipped,[]);
            }
          }
          await evaluate(`(() => {
            const input = document.querySelector('.cart-lab input');
            input.value = ${mode === 'speed' ? 2 : 1.2};
            input.dispatchEvent(new Event('input'));
          })()`);
          const overshoot = await inspect();
          assert.deepEqual(overshoot.comparison, mode==='speed'
            ? '甲 +2（减速），乙 0（不变），丙 −0.25（加速）。' : [3.3,105,-42]);
          assert.deepEqual(overshoot.clipped,[]);
          await evaluate(`const slider=document.querySelector('.cart-lab input');
            slider.value=${mode==='speed'?1.5:1}; slider.dispatchEvent(new Event('input'))`);
          const optimum = await inspect();
          assert.equal(optimum.loss,0);
          assert.deepEqual(optimum.pair.slice(2), [3,0,0,0]);
          assert(optimum.note.includes('重合'));
          await evaluate("document.querySelector('#cart-input').focus()");
          await b.key('End','End',35);
          const beyond = await inspect();
          assert.equal(beyond.pair[0], brake ? .7 : 1);
          assert.equal(beyond.pair[3], beyond.loss);
          assert.equal(beyond.pair[4], beyond.slope);
          assert.equal(beyond.pair[5], -beyond.slope);
          assert(beyond.note.includes(brake ? '原车应稍微调小增益' : '原车应稍微减速'));
          await evaluate("slider.value=" + (brake ? 1 : 1.5) + "; slider.dispatchEvent(new Event('input'))");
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
              return ['next','arrival','new-loss','unit-rate','unit-next',input.closest('[data-step-mode]').dataset.stepMode==='feedback'?'raw-next':'unit-end'].map(key=>
                +document.querySelector('.cart-step [data-'+key+']').textContent);
            });
          })()`);
          for (const [i,[value,end,loss,cmRate,cmNext,extra]] of rates.entries()) {
            const r = oneStep(i/100,mode==='gain');
            assert(Math.abs(value-r.next)<1e-10);
            assert(Math.abs(end-r.after.end)<1e-10);
            assert(Math.abs(loss-r.after.loss)<5.01e-9);
            assert.equal(loss===0,r.after.loss===0);
            assert.equal(cmRate,brake ? i / 1e6 : i / 100);
            assert.equal(cmNext,brake ? (200 + 9*i) / 400 : 100 + 2*i);
            assert.equal(extra,brake ? .5 + 225*i : 200 + 4*i);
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
            const compared = await compare();
            if (brake) verifyScale(compared);
            assert.deepEqual(compared.clipped,[]);
            assert.deepEqual((await readStep()).clipped,[]);
            assert.deepEqual((await readStop()).clipped,[]);
            assert.deepEqual(state.clipped,[],JSON.stringify({width,size,theme,state}));
            assert.deepEqual(state.smallTargets,[],JSON.stringify({width,size,theme,targets:state.smallTargets}));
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
        if (brake) verifyScale(printedComparison);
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
