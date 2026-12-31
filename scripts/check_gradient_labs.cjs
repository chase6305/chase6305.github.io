// node scripts/check_gradient_labs.cjs <loopback-site> <CDP port> <fresh-directory>
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {execFileSync} = require('node:child_process');
const {connect} = require('./lib/browser.cjs');
const calculators = require('../assets/js/gradient-lab.js');

// A result can be present in the PDF but detached from its inputs by a page break.
function checkPrintedResults(file, text, groups) {
  const compact = s => s.replace(/[\s\u200b\u2060\ufeff]/gu, '');
  const pages = text.split('\f').map(compact);
  for (const {title, inputs, cells} of groups) {
    const hits = pages.filter(page => page.includes(compact(title)));
    assert.equal(hits.length, 1, file + ' expected one heading for ' + title);
    for (const field of [inputs, ...cells]) {
      assert(hits[0].includes(compact(field)), file + ' separated ' + title + ' from ' + field);
    }
  }
}

async function main() {
  const [base, port, output] = process.argv.slice(2);
  const site = new URL(base.replace(/\/?$/, '/'));
  assert(['localhost', '127.0.0.1', '[::1]'].includes(site.hostname));
  fs.mkdirSync(output, {recursive:true});
  const b = await connect(+port);
  const {cdp, evaluate} = b;
  const readings = [];
  try {
    for (const [slug, id, kind] of [
      ['differentiable-simulation','damping','damping'],
      ['analytic-policy-gradient','apg','policy'],
    ]) {
      const url = new URL('posts/robotics/dynamics/'+slug+'/#try-'+id, site).href;
      const other = kind === 'policy' ? 'clipping' : 'impact';
      const presets = other === 'impact'
        ? [[102,5],[102,1],[102,2],[98,2]]
        : [[.3,.2],[0,.2],[.31,.3],[-.3,.2]];
      let reference;
      for (const scripts of [false, true]) {
        await cdp('Emulation.setScriptExecutionDisabled', {value:!scripts});
        await b.viewport(320, 820);
        await b.navigate('about:blank');
        await b.navigate(url);
        const read = () => evaluate(`(() => {
          const root = document.querySelector(':target .gradient-lab');
          return {
            controls: [...root.querySelectorAll('select')].filter(x=>x.checkVisibility()).length,
            inputs: Object.fromEntries([...root.querySelectorAll('select')].map(e=>[e.name,+e.value])),
            values: [...root.querySelectorAll('dd')].map(e=>e.textContent),
            summary: root.querySelector('[role=status]').innerText,
            focus: document.activeElement?.name
          };
        })()`);
        const initial = await read();
        assert.equal(initial.controls,scripts?3:0);
        if (!scripts) reference = initial.summary;
        else assert.equal(initial.summary, reference);
        const expectedPanels = kind === 'policy'
          ? ['same-two-frames','same-finish','brake-equations','brake-engine','force-math','mjx-calls','reach-policy','force-equations','tracking-results','period-equations','noise-terms','critic-values',
             'score-example','score-width-math','period-replay','ppo-clip','paired-settings','segment-comparison','segment-identity','inverse-limits']
          : ['sensor-replay','frame-check','arrival-equations','arrival-engine','damping-equations','damping-run','arm-jacobian','arm-straight','adjoint-identity','continuous-equations','contact-step','bounce-time','step-sweep','cue-math'];
        // Opening all named examples also makes new tables reachable by keyboard.
        // Keep checking the old anchors independently so removals still fail.
        const optional = await evaluate("[...document.querySelectorAll('.content details[id]')].map(d=>d.id)");
        for (const id of expectedPanels) assert(optional.includes(id), 'Missing example '+id);
        const toggle = async (id, open) => {
          const panel = "document.getElementById("+JSON.stringify(id)+")";
          assert.equal(await evaluate(panel+'.open'), !open);
          await evaluate(panel+".querySelector('summary').focus()");
          await b.key('Enter','Enter',13);
          assert.equal(await evaluate(panel+'.open'),open);
        };
        for (const id of optional) await toggle(id,true);
        for (const [width,size] of [[1440,100],[768,100],[390,100],[320,100],[320,200]]) {
          await b.viewport(width,820);
          await evaluate("document.documentElement.style.fontSize='"+size+"%';document.fonts.ready");
          await b.pause(150);
          const row = await evaluate(`(() => {
            const figures=[...document.querySelectorAll('.article-figure figcaption')];
            const fields=[...document.querySelectorAll('.gradient-lab *'), ...figures];
            return {
              width:document.documentElement.scrollWidth,
              errors:document.querySelectorAll('.katex-error').length,
              clipped:fields.filter(e=>e.clientWidth && e.scrollWidth>e.clientWidth+1).map(e=>e.outerHTML.slice(0,90)),
              tables:[...document.querySelectorAll('.content table')].map(e=>e.scrollWidth>e.clientWidth+1),
              formulas:[...document.querySelectorAll('.katex-display')].map(e=>e.scrollWidth>e.clientWidth+1)
            };
          })()`);
          assert(row.width<=width+1,JSON.stringify({slug,width,size,row}));
          assert.equal(row.errors,0);
          assert.deepEqual(row.clipped,[]);
          if (size === 100) {
            assert(!row.tables.some(Boolean), "Numeric table needs scrolling at "+width+" in "+slug);
            const wideMath = row.formulas.flatMap((wide, index) => wide ? [index + 1] : []);
            assert.deepEqual(wideMath, [], "Wide equations (one-based) at "+width+" in "+slug+": "+wideMath);
          }
          readings.push({slug,scripts,width,size,...row});
          for (const [i,overflow] of row.tables.entries()) {
            if (!overflow || width!==320 || size!==200) continue;
            const element="document.querySelectorAll('.content table')["+i+"]";
            await evaluate(element+'.focus()');
            await b.key('ArrowRight','ArrowRight',39);
            await b.pause(200);
            assert(await evaluate(element+'.scrollLeft>0'), slug+' table '+i);
          }
        }
        const overflow = await evaluate("Array.from(document.querySelectorAll('.katex-display')).findIndex(e=>e.scrollWidth>e.clientWidth+20)");
        assert(overflow >= 0, slug+" needs a large-text test equation");
        const display = "document.querySelectorAll('.katex-display')["+overflow+"]";
        await evaluate(display+".focus()");
        await b.key('ArrowRight','ArrowRight',39);
        await b.pause(220);
        assert(await evaluate(display+'.scrollLeft>0'),slug+' formula keyboard scroll');
        // Inline equations must still wrap inside the page when readers widen spacing.
        await evaluate(`{
          const style = document.createElement('style');
          style.id = 'gradient-reading-spacing';
          style.textContent = '*{letter-spacing:.12em!important;word-spacing:.16em!important;line-height:1.5!important}p{margin-bottom:2em!important}';
          document.head.appendChild(style);
          document.fonts.ready;
        }`);
        await b.pause(150);
        const spaced = await evaluate(`({
          width: document.documentElement.scrollWidth,
          active: parseFloat(getComputedStyle(document.querySelector('.content p')).letterSpacing)>0
        })`);
        assert(spaced.active && spaced.width<=321, JSON.stringify({slug,scripts,spaced}));
        await evaluate("document.getElementById('gradient-reading-spacing').remove()");
        if (scripts) {
          const examples = kind === 'policy'
            ? [[-.5, 1, .1], [-.5, 0, .1], [0, 1, .1], [0, 0, 1]]
            : [[1, 2, 1], [1, 24, 1], [1, 24, 16], [2, 2, 1]];
          const buttons = "document.querySelectorAll(':target [data-preset]')";
          assert.equal(await evaluate(buttons+'.length'), examples.length);
          for (const i of [1, 2, 3, 0]) {
            await evaluate(buttons+'['+i+'].focus()');
            await b.key('Enter','Enter',13);
            const result = await read();
            assert.deepEqual(Object.values(result.inputs),examples[i]);
            assert.deepEqual(result.values,calculators[kind](result.inputs).values.map(x=>x.toFixed(6)));
            assert(await evaluate(`document.activeElement === `+buttons+`[`+i+`] &&
              document.activeElement.getAttribute('aria-pressed') === 'true' &&
              document.querySelectorAll(':target [aria-pressed=true]').length === 1`));
          }
          await evaluate("document.querySelector('.gradient-lab select').focus()");
          await b.key('ArrowDown','ArrowDown',40);
          const changed = await read();
          assert.equal(changed.focus,Object.keys(initial.inputs)[0]);
          assert.notDeepEqual(changed.values,initial.values);
          assert.equal(await evaluate("document.querySelectorAll(':target [aria-pressed=true]').length"),0);
          assert.deepEqual(changed.values,calculators[kind](changed.inputs).values.map(x=>x.toFixed(6)));
          await evaluate("document.querySelectorAll('.gradient-lab select')[1].selectedIndex=1;dispatchEvent(new PageTransitionEvent('pageshow',{persisted:true}))");
          const restored = await read();
          assert.deepEqual(restored.values,calculators[kind](restored.inputs).values.map(x=>x.toFixed(6)));
        }
        const secondary = "document.querySelector('#try-"+other+" .gradient-lab')";
        const observe = () => evaluate(`(() => {
          const lab = `+secondary+`;
          return {
            values:[...lab.querySelectorAll('dd')].map(e=>e.textContent),
            note:lab.querySelector('[data-note]').textContent,
            visible:lab.querySelector('[data-controls]').checkVisibility(),
            inputs:Object.fromEntries([...lab.querySelectorAll('select')].map(e=>[e.name,+e.value]))
          };
        })()`);
        const original = await read();
        for (const index of scripts ? [0, 1, 3, 2] : [0]) {
          if (scripts) {
            const button = secondary+".querySelectorAll('button')["+index+"]";
            await evaluate(button+'.focus()');
            await b.key('Enter','Enter',13);
            assert(await evaluate(button+"===document.activeElement && "+button+".getAttribute('aria-pressed')==='true'"));
          }
          const sample = await observe();
          assert.equal(sample.visible, scripts);
          assert.deepEqual(Object.values(sample.inputs),presets[index]);
          const expected = calculators[other](sample.inputs);
          assert.equal(sample.note, expected.note);
          assert.deepEqual(sample.values,expected.values.map((v,i)=>v.toFixed(other==='impact'?(i<2?0:2):6)));
          assert.deepEqual((await read()).values,original.values);
        }
        const selected = await observe();
        await evaluate("document.documentElement.style.fontSize='100%';document.fonts.ready");
        for (const id of optional) await toggle(id,false);
        const current = await read();
        const groups = await evaluate(`[...document.querySelectorAll('.gradient-lab')].map(lab => ({
          title: lab.querySelector('p strong').textContent,
          inputs: lab.querySelector('[data-inputs]').textContent,
          cells: [...lab.querySelectorAll('dl > div')].map(row => row.textContent)
        }))`);
        assert.equal(groups.length, 2);
        const cartGroups = await evaluate(`[
          ['.cart-lab','[data-cart-pair]'], ['.cart-step','[data-step-units]']
        ].map(([selector, section]) => {
          const card = document.querySelector(selector);
          const panel = card.querySelector(section);
          return {
            title: card.querySelector('strong').textContent,
            inputs: panel.querySelector('summary').textContent,
            cells: [...panel.querySelectorAll('p')].map(p=>p.textContent)
          };
        })`);
        const pdf = await cdp('Page.printToPDF',{paperWidth:8.27,paperHeight:11.69,printBackground:true});
        const file = path.join(output,id+(scripts?'-selected':'-native')+'.pdf');
        fs.writeFileSync(file, Buffer.from(pdf.data,'base64'));
        const body = execFileSync('pdftotext',['-layout',file,'-'],{encoding:'utf8'});
        checkPrintedResults(file, body, [...groups, ...cartGroups]);
        for (const value of [...current.values,...selected.values]) assert(body.includes(value),file+' missing '+value);
        const folded = kind === 'policy'
          ? ['2.2197', '0.39894', '0.117251', '0.46422', '0.9120', 'PPO4small', '到 5 有多解', '到 6 无解']
          : ['--sweep', 'K=3 abs error', '--bounce', 'contact_step.py', '1.122'];
        for (const value of folded) assert(body.includes(value),file+' missing folded example '+value);
        for (const id of optional) assert.equal(await evaluate("document.getElementById("+JSON.stringify(id)+").open"),false);
        assert.deepEqual((await read()).values,current.values);
        assert.deepEqual(await observe(),selected);
      }
    }
    assert.deepEqual(b.exceptions,[]);
    fs.writeFileSync(path.join(output,'checks.json'),JSON.stringify(readings,null,2));
    console.log(readings.length,'reading layouts, keyboard input, restored fields and 4 native PDFs passed');
  } finally {
    await b.close();
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
