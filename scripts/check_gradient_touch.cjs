// Run against a private Chrome endpoint. Capture actual paint during touch feedback.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {connect} = require('./lib/browser.cjs');

async function main() {
  const [base, port, output] = process.argv.slice(2);
  const site = new URL(base.replace(/\/?$/, '/'));
  assert(['localhost', '127.0.0.1', '[::1]'].includes(site.hostname));
  fs.mkdirSync(output, {recursive:true});
  const browser = await connect(+port);
  const {cdp, evaluate, pause} = browser;
  const records = [];
  try {
    await cdp('Emulation.setDeviceMetricsOverride', {width:320,height:844,deviceScaleFactor:1,mobile:true});
    await cdp('Emulation.setTouchEmulationEnabled', {enabled:true});
    for (const slug of ['differentiable-simulation','analytic-policy-gradient']) {
      await browser.navigate(new URL('posts/robotics/dynamics/'+slug+'/', site).href);
      await evaluate("document.fonts.ready");
      for (const scheme of ['light','dark']) {
        await cdp('Emulation.setEmulatedMedia', {features:[
          {name:'forced-colors', value:'active'}, {name:'prefers-color-scheme', value:scheme}
        ]});
        await pause(300);
        for (const size of [100,200]) {
          await evaluate("document.documentElement.style.fontSize='"+size+"%'");
          await pause(160);
          for (const slot of [0,1]) {
            const lab = "document.querySelectorAll('.gradient-lab')["+slot+"]";
            const other = "document.querySelectorAll('.gradient-lab')["+(1-slot)+"].querySelector('[role=status]').innerText";
            const initial = await evaluate(other);
            for (const i of [1,2,3,0]) {
              const button = lab+".querySelectorAll('button')["+i+"]";
              await evaluate(button+".scrollIntoView({block:'center',behavior:'instant'})");
              await pause(65);
              const box = await evaluate(`(() => {
                const e=${button}, r=e.getBoundingClientRect();
                return {x:r.x+r.width/2,y:r.y+r.height/2,kind:${lab}.dataset.gradient};
              })()`);
              const {x,y,kind} = box;
              assert(x>0 && x<320 && y>60 && y<844);
              await cdp('Input.dispatchTouchEvent',{type:'touchStart',touchPoints:[{x,y,id:1}]});
              await cdp('Input.dispatchTouchEvent',{type:'touchEnd',touchPoints:[]});
              const shot = await cdp('Page.captureScreenshot',{format:'png'});
              const name = [kind,scheme,size,i].join('-');
              fs.writeFileSync(path.join(output,name+'.png'),Buffer.from(shot.data,'base64'));
              // Read the button interior, excluding border, outline and box shadow.
              const counts = await evaluate(`(async () => {
                const e=${button}, r=e.getBoundingClientRect();
                const img=new Image();
                img.src='data:image/png;base64,${shot.data}';
                await img.decode();
                const c=document.createElement('canvas');
                c.width=img.width; c.height=img.height;
                const ctx=c.getContext('2d');
                ctx.drawImage(img,0,0);
                const data=ctx.getImageData(Math.ceil(r.x)+7,Math.ceil(r.y)+7,
                  Math.floor(r.width)-15,Math.floor(r.height)-15).data;
                let black=0,white=0;
                for (let n=0;n<data.length;n+=4) {
                  const rgb=data[n]+data[n+1]+data[n+2];
                  if (rgb<180) black++;
                  if (rgb>585) white++;
                }
                return {black,white,pressed:e.getAttribute('aria-pressed'),
                  pageWidth:document.documentElement.scrollWidth};
              })()`);
              records.push({name,...counts});
              assert.equal(counts.pressed,'true',name);
              assert(counts.pageWidth<=321 && counts.black>30 && counts.white>30,
                JSON.stringify({name,...counts}));
              assert.equal(await evaluate(other), initial);
            }
          }
        }
      }
    }
    assert.deepEqual(browser.exceptions,[]);
    console.log(records.length,'touch selections with both ink and background visible');
  } finally {
    fs.writeFileSync(path.join(output,'touch.json'),JSON.stringify(records,null,2));
    await browser.close();
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
