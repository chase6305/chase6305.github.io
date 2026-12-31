"""Check expanded equations, Chinese punctuation and the rendered selection on a local build."""
import argparse
from collections import Counter
from urllib.parse import urljoin, urlsplit

from check_mobile_chapters import APG, SIM, size
from playwright.sync_api import sync_playwright

ROUTES = (SIM, APG, 'posts/rl/', 'posts/robotics/control/impedance-control/',
          'posts/trajectory/ruckig/', 'posts/ai/transformer-attention/', 'posts/ai/ppo-dpo-grpo/')

PROBE = r"""()=>{
  const formulas=[...document.querySelectorAll('article .content .katex-display')];
  const wide=formulas.filter(el=>el.scrollWidth>el.clientWidth+1);
  const all=[...document.querySelectorAll('article .content :is(p,li,dd) .katex')];
  const items=[];
  for(const el of all){
    if(!el.offsetHeight||el.closest('table, .katex-display, pre, code'))continue;
    const text=el.nextSibling;
    if(text?.nodeType!==3||!/^[。！？，：；、）”’】]/u.test(text.nodeValue))continue;
    items.push({el,text,render:el.querySelector(':scope>.katex-html')});
  }
  const range=document.createRange();
  function read(){
    let detached=0,wrong=0;
    for(const {el,text,render} of items){
      if(!el.querySelector('math annotation') || render?.getAttribute('aria-hidden')!=='true')wrong++;
      const tail=[...render.getClientRects()].at(-1);
      range.setStart(text,0);range.setEnd(text,1);
      const box=range.getBoundingClientRect();
      if(tail && box.left<tail.right-4 && box.top+box.height/2>tail.bottom-1)detached++;
    }
    // Generated CSS content must not enter the reader's selection.
    let sample='';
    if(items.length){
      const {el,text}=items[0];
      range.setStartBefore(el);range.setEnd(text,1);
      const selection=window.getSelection();
      selection.removeAllRanges();selection.addRange(range);
      sample=selection.toString();
      selection.removeAllRanges();
    }
    return {detached,wrong,sample};
  }
  const protectedText=read();
  const style=document.createElement('style');
  style.textContent='.content .katex-html::after {content:none!important}';
  document.head.append(style);
  const plain=read();
  style.remove();
  return {seen:items.length,detached:protectedText.detached,control:plain.detached,
    mismatches:protectedText.wrong,selectionChanged:Number(plain.sample!==protectedText.sample),
    overflow:Number(document.documentElement.scrollWidth>innerWidth+1),displays:formulas.length,
    hidden:formulas.filter(el=>!el.clientWidth||!el.querySelector('math annotation')).length,
    wide:wide.length,unreachable:wide.filter(el=>el.tabIndex!==0).length};
}"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base')
    parser.add_argument('--chrome', default='/usr/bin/google-chrome')
    args = parser.parse_args()
    assert urlsplit(args.base).hostname in ('127.0.0.1', 'localhost', '::1')
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=args.chrome,
                                         args=['--disable-gpu', '--renderer-process-limit=2'])
        for scripts in (False, True):
            totals = Counter()
            for path in ROUTES:
                page = browser.new_page(java_script_enabled=scripts, reduced_motion='reduce')
                errors = []
                page.on('pageerror', lambda error, target=errors: target.append(str(error)))
                page.goto(urljoin(args.base.rstrip('/') + '/', path), wait_until='load')
                page.evaluate("""()=>document.querySelectorAll('article .content details')
                    .forEach(d=>{d.open=true})""")
                for width, zoom in ((320, 100), (390, 100), (320, 200), (768, 100), (1440, 100)):
                    size(page, width, 844, zoom)
                    if scripts:
                        # ResizeObserver schedules the hints on the next animation frame.
                        # Wait for the actual tab stops, including those removed after zooming out.
                        page.wait_for_function("""()=>
                            [...document.querySelectorAll('article .content .katex-display')]
                              .every(el=>(el.scrollWidth>el.clientWidth+1)===(el.tabIndex===0))""",
                                               timeout=5000)
                    report = page.evaluate(PROBE)
                    assert not errors, errors
                    assert report['displays'] > 0
                    assert zoom > 100 or not report['wide'], (path, width, report)
                    for key in ('hidden', 'overflow', 'mismatches', 'unreachable', 'selectionChanged', 'detached'):
                        assert not report[key], (path, width, zoom, key, report)
                    totals.update(report)
                page.close()
            assert totals['control'] > 0 and totals['seen'] > 0, totals
            print('scripts', scripts, dict(totals), flush=True)
        browser.close()


if __name__ == '__main__':
    main()
