"""Check the cart, bounce and target-width experiments in Chromium, including in-article links."""
import argparse
import re
import subprocess
from statistics import NormalDist
import sys
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from playwright.sync_api import sync_playwright

ROOT = 'posts/robotics/dynamics/'
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'content'/ROOT/'analytic-policy-gradient'))
from target_width import BATCHES, WIDTHS, integrate
from force_loop import replay_commands
from sample_period import factors, read_gains, split_euler

PAGES = (
    ('differentiable-simulation', 'bounce', 'bounce-time'),
    ('analytic-policy-gradient', 'force-loop', 'force-math'),
    ('analytic-policy-gradient', 'control-period', 'period-equations'),
    ('analytic-policy-gradient', 'target-width', 'score-width-math'),
)
SAMPLES = {
    'control-period': {
        '1': ('−1.15416', '−0.77546', '两行都只发一次'),
        '2': ('−0.93874', '−0.77546','+0.00594','+0.00057'),
        '4': ('−0.85204', '+0.04535','+0.05649'),
        '8': ('−0.81261', '+0.08129','+0.08738'),
        '64': ('−0.77999', '+0.11178','+0.11256'),
    },
    'bounce': {
        '0.7': ('60厘米', '正在上升', '低了0.0805毫米', '高了0.3199毫米', '−0.08毫米'),
        '0.8': ('75厘米', '高了0.2794毫米', '高了0.4799毫米', '+0.28毫米'),
        '0.9': ('80厘米', '最高点', '高了0.6394毫米', '高了0.6399毫米', '贡献0毫米'),
        '1.1': ('60厘米', '正在下落', '高了1.3592毫米', '高了0.9598毫米', '+1.36毫米'),
    },
    'target-width': {
        '0.1': ('+0.0601','0.2586','0.0333','PPO 的估计更稳','7.77 倍'),
        '0.5': ('+0.2398','0.1068','0.0481','PPO 的估计更稳','2.22 倍'),
        '1':   ('+0.2753','0.0581','0.0543','PPO 的估计更稳','1.07 倍'),
        '1.1': ('+0.2670','0.0525','0.0551','APG 的估计更稳','1.05 倍'),
        '2':   ('+0.1619','0.0261','0.0454','APG 的估计更稳','1.74 倍'),
    },
    'force-loop': {
        '1': ('越过了目标', '+4.5', '调小到0.455', '75减到47.39', '18.75增到42.53'),
        '5': ('越过了目标', '+0.1656', '调小到0.498344', '3减到2.09', '18.75增到19.62'),
        '6': ('还没到目标', '−0.028537', '调大到0.50028537', '0.52减到0.36', '18.75减到18.6'),
        '10': ('还没到目标', '−0.414548', '调大到0.50414548'),
        '100': ('还没到目标', '−0.928042', '调大到0.50928042'),
    },
}
SELECTED = {'force-loop': '6', 'bounce': '1.1', 'target-width': '0.1', 'control-period':'64'}


def clean(text):
    return re.sub(r'\s+', '', text).replace('−', '-')


def check_words(text, kind, value):
    for fragment in SAMPLES[kind][value]:
        assert clean(fragment) in clean(text), (kind, value, fragment, text[:500])


def settle(page):
    page.evaluate('document.fonts.ready')
    page.wait_for_timeout(140)


def snapshot(page, box, focus=False):
    return box.evaluate("""(root, focus) => {
      const fields = [...root.querySelectorAll('input,button,select')];
      return [
        root.querySelector('input').value,
        root.querySelector('[role=status]').innerText.replace(/\\s+/g, ''),
        fields.map(e=>e.checkVisibility()),
        focus && (document.activeElement.id || document.activeElement.dataset.preset),
        location.href
      ];
    }""", focus)


def samples_for_target(box):
    # A single render pass per pair. Compare every displayed moment with a
    # separate numerical integral, including settings in each share link.
    batches, levels = box.evaluate("""box=>{
      const slider=box.querySelector('#score-width'), select=box.querySelector('#throw-count');
      const sizes=[...select.options].map(o=>+o.value);
      const values=[];
      for (const size of sizes) {
        select.value=String(size);
        select.dispatchEvent(new Event('change',{bubbles:true}));
        for (let k=1;k<=20;k++) {
          slider.value=String(k/10);
          slider.dispatchEvent(new Event('input',{bubbles:true}));
          const get=x=>box.querySelector('[data-'+x+']').textContent;
          const keys=['radius','count','score','mean','apg','ppo','comment',
                      'gate-left','gate-right','gate-enter','gate-leave','gate-count','gate-untouched'];
          const link=box.closest('.blog-experiment').querySelector('[data-replay]');
          values.push([keys.map(get),link.search+link.hash]);
        }
      }
      select.value='32';
      slider.value='2';
      slider.dispatchEvent(new Event('input',{bubbles:true}));
      return [sizes,values];
    }""")
    assert tuple(batches) == BATCHES and len(levels) == 100
    numeric = [integrate(w) for w in WIDTHS]
    for i,(fields,link) in enumerate(levels):
        q,r = divmod(i,len(WIDTHS))
        w, n, result = WIDTHS[r], batches[q], numeric[r]
        path, score = result.standard_errors(n)
        assert fields[:6] == [f'{w:g}',str(n),f'{result.baseline:.4f}',f'{result.mean:+.4f}',
                              f'{path:.4f}',f'{score:.4f}'], (i, fields, result)
        assert fields[6].startswith('APG' if path < score else 'PPO')
        cdf = NormalDist().cdf
        a,b = [cdf(t)-cdf(t-.01) for t in (1-w,1+w)]
        assert fields[7:] == [f'{1-w:g}'.replace('-', '−'), f'{1+w:g}', f'{1e4*a:.2f}',
                             f'{1e4*b:.2f}', str(n), f'{(1-a-b)**n:.2%}'], (i, fields)
        assert link == f'?lab=target-width&width={w:g}&batch={n}#try-target-width'


def samples_for_force(box):
    # Compare the visible intermediate readings to substep integration.
    values = box.evaluate("""box=>{
      const control=box.querySelector('#force-input');
      const rows=[];
      for (let i=1; i<=100; i++) {
        control.value=String(i);
        control.dispatchEvent(new Event('input',{bubbles:true}));
        rows.push(['first-x','second-force','fixed-x','excess','offset','net']
          .map(key=>Number(box.querySelector('[data-'+key+']').innerText)));
      }
      return rows;
    }""")
    for n, row in enumerate(values, 1):
        x, force, fixed, feedback = replay_commands(n)
        expected = (x, force, fixed, 100*(fixed-2.8125), 100*(fixed-feedback), 100*(feedback-2.8125))
        for i, (value, target) in enumerate(zip(row, expected)):
            assert abs(value-target) <= (0.0000051 if i<3 else 0.000501), (n, i, value, target)


def samples_for_period(box):
    gain = read_gains(Path(__file__).resolve().parents[3]/'content'/ROOT/
                      'analytic-policy-gradient'/'velocity.csv')['full'][0]
    rows = box.evaluate("""box=>{
      const slider=box.querySelector('input'), select=box.querySelector('select');
      const result=[];
      for (const option of select.options) {
        select.value=option.value;
        select.dispatchEvent(new Event('change',{bubbles:true}));
        for(let n=1;n<=64;n++) {
          slider.value=String(n);
          slider.dispatchEvent(new Event('input',{bubbles:true}));
          const fields=['duration','count','held','refreshed','held-exact','refreshed-exact'];
          result.push(fields.map(key=>box.querySelector('[data-'+key+']').innerText));
        }
      }
      return result;
    }""")
    assert len(rows)==128
    for i, row in enumerate(rows):
        h, n = (.4 if i<64 else .5), i%64+1
        numeric = (*split_euler(gain,h,n), factors(gain,h)[0], factors(gain,h/n)[0]**n)
        assert [clean(field) for field in row]==[str(h),str(n),*(f'{v:+.5f}' for v in numeric)], (i,row)
    box.locator('select').select_option('0.4')


def keypad(page, box, kind):
    slider = box.locator('input')
    page.keyboard.press('Tab')
    assert slider.evaluate('el=>el===document.activeElement')
    page.keyboard.press('End')
    page.keyboard.press('ArrowLeft')
    assert slider.input_value() == {'bounce':'1.249', 'force-loop':'99', 'target-width':'1.9','control-period':'63'}[kind]
    assert not box.locator('button[aria-pressed=true]').count()
    page.keyboard.press('Home')
    page.keyboard.press('ArrowRight')
    assert slider.input_value() == {'bounce':'0.551', 'force-loop':'2', 'target-width':'0.2','control-period':'2'}[kind]
    for i, value in enumerate(SAMPLES[kind]):
        page.keyboard.press('Tab')
        button = box.locator('button[data-preset="' + value + '"]')
        assert button.evaluate('e=>e===document.activeElement')
        page.keyboard.press('Enter' if i % 2 else 'Space')
        assert slider.input_value() == value
        assert button.get_attribute('aria-pressed') == 'true'
        assert box.locator('button[aria-pressed=true]').count() == 1
        check_words(box.locator('[role=status]').inner_text(), kind, value)
    if kind == 'control-period':
        page.keyboard.press('Tab')
        duration = box.locator('select')
        assert duration.evaluate('e=>e===document.activeElement')
        page.keyboard.press('End')
        assert duration.input_value() == '0.5'
        assert box.locator('[data-held-exact]').inner_text() == '−1.11899'
        assert box.locator('[data-refreshed-exact]').inner_text() == '+0.06457'
        page.keyboard.press('Home')
        assert duration.input_value() == '0.4'
    if kind == 'target-width':
        page.keyboard.press('Tab')
        count=box.locator('#throw-count')
        assert count.evaluate('el=>el===document.activeElement') and count.input_value()=='32'
        for batch,se in [('128','0.0130'),('512','0.0065'),('1','0.1476'),('8','0.0522'),('32','0.0261')]:
            count.select_option(batch)
            assert box.locator('[data-apg]').inner_text()==se
            assert box.locator('[data-count]').inner_text()==batch


def geometry(page, box, active, kind):
    dims = [(320, 100), (320, 200), (390, 100), (768, 200), (1440, 100)]
    for width, size in dims:
        page.set_viewport_size({'width': width, 'height': 844})
        page.evaluate("n=>document.documentElement.style.fontSize=n+'%'", size)
        settle(page)
        if active:
            for value in SAMPLES[kind]:
                button = box.locator('button[data-preset="' + value + '"]')
                button.tap()
                assert button.get_attribute('aria-pressed') == 'true'
                check_words(box.locator('[role=status]').inner_text(), kind, value)
        state = box.evaluate("""root => {
          const elements=[root,...root.querySelectorAll('*')].filter(e=>e.checkVisibility());
          const clip=elements.filter(e=>e.clientWidth && e.scrollWidth > e.clientWidth+1);
          const bounds=elements.map(e=> e.getBoundingClientRect());
          const controls=elements.filter(e=>e.matches('button,input,select'));
          return {
            outside:bounds.some(r=>r.right>innerWidth+1 || r.left< -1),
            clipped:clip.map(e=>e.outerHTML.slice(0,100)),
            tooSmall:controls.filter(e=>e.offsetWidth<44 || e.offsetHeight<44).length,
            visible:controls.length,
            page:document.documentElement.scrollWidth,
          };
        }""")
        assert not state['clipped'] and not state['outside'] and not state['tooSmall'], (kind,width,size,state)
        assert state['page'] <= width+1, (kind,width,size,state)
        assert state['visible'] == (len(SAMPLES[kind])+1+(kind in ('target-width','control-period')) if active else 0), (kind,width,size,state)
    return len(dims)


def print_test(page, box, kind, mode, value, fmt):
    before = snapshot(page, box, True)
    pdf = page.pdf(format=fmt, tagged=True, print_background=True)
    raw = subprocess.check_output(['pdftotext', '-layout', '-', '-'], input=pdf).decode()
    title = clean(box.locator('strong').first.inner_text())
    pages = [p for p in raw.split('\f') if title in clean(p)]
    assert len(pages) == 1, (kind, fmt, mode, title)
    check_words(pages[0], kind, value)
    if kind == 'force-loop':
        summary = clean(box.locator('summary').inner_text())
        detail = [clean(p) for p in raw.split('\f') if summary in clean(p)]
        assert len(detail) == 1, (fmt, mode, summary)
        assert '有没有越线' in detail[0], (fmt, mode, detail)
        for field in ('first-x','second-force','fixed-x','excess','offset','net'):
            assert box.locator(f'[data-{field}]').inner_text() in detail[0], (fmt, mode, field)
    if kind == 'target-width':
        # The two scoring rules can occupy separate pages at 200% type.
        # A question, its counts and the qualification must stay together.
        prompt = clean(box.locator('.target-gate summary').text_content())
        gate = [clean(p) for p in raw.split('\f') if prompt in clean(p)]
        assert len(gate) == 1, (fmt, mode, prompt)
        for key in ('enter','leave','untouched'):
            number = box.locator(f'[data-gate-{key}]').inner_text()
            assert number in gate[0], (fmt, mode, key, number, gate)
        assert '没有球跨过门柱' in gate[0]
    assert all(label not in clean(pages[0]) for label in ['引擎每秒算几步', '第一次松手后，过几秒拍照'])
    settle(page)
    after = snapshot(page, box, True)
    assert before == after, (before, after)


def exercise(browser, base, mode, palette, folder, slug, kind, derivation):
    active = mode == 'enabled'
    page = browser.new_page(java_script_enabled=mode != 'native', is_mobile=True,
                            viewport={'width': 320,'height': 844}, has_touch=True,
                            color_scheme='dark' if palette == 'dark' else 'light',
                            forced_colors='active' if palette == 'forced' else 'none')
    page.set_default_timeout(7500)
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.on('response', lambda r: errors.append((r.status, r.url)) if r.status >= 400 else None)
    if mode == 'blocked':
        page.route('**/cart-lab*.js', lambda r: r.abort())
    url = urljoin(base, ROOT + slug + '/')
    fragment = '#try-' + kind
    page.goto(url)
    settle(page)
    if palette == 'warm':
        page.evaluate("document.querySelector('[data-item=warm]').click()")
    page.locator('.blog-experiment-list summary').press('Enter')
    entry = page.locator('#article-experiments a[href="' + fragment + '"]')
    assert entry.is_visible()
    entry.press('Enter')
    page.wait_for_url(url + fragment)
    box = page.locator(fragment + ' .cart-physics')
    settle(page)
    first = {'target-width':'2', 'control-period':'2', 'force-loop':'5', 'bounce':'0.7'}[kind]
    init = snapshot(page, box)
    check_words(init[1], kind, first)
    assert init[0] == first and all(x==active for x in init[2]), init
    assert box.locator('[role=status][aria-atomic=true]').count() == 1
    if mode != 'native':
        assert page.evaluate('document.activeElement===document.querySelector(":target")')
    if active:
        if kind == 'target-width' and palette == 'light':
            samples_for_target(box)
        if kind == 'control-period' and palette == 'light':
            samples_for_period(box)
        keypad(page, box, kind)
    if kind == 'force-loop':
        box.locator('summary').press('Enter')
        assert box.locator('details[open]').count() == 1
        if active and palette == 'light':
            samples_for_force(box)
        elif not active:
            assert box.locator('[data-net]').inner_text() == '21.75'
    if kind == 'target-width':
        box.locator('.target-gate summary').press('Enter')
        assert box.locator('.target-gate[open]').count() == 1
        if not active:
            assert box.locator('[data-gate-untouched]').inner_text() == '92.44%'
    count = geometry(page, box, active, kind)
    value = SELECTED[kind] if active else first
    if active:
        box.locator('button[data-preset="' + value + '"]').press('Space')
    if folder:
        for width in (320, 1280):
            page.set_viewport_size({'width':width,'height':844})
            settle(page)
            box.screenshot(path=folder/f'{kind}-{mode}-{palette}-{width}.png')
    page.locator('#' + derivation + ' summary').press('Enter')
    assert page.locator('#' + derivation + '[open]').count() == 1
    prints = 0
    if palette in ('light','forced'):
        for fmt, width, size in (('A4', 1440, 100), ('Letter', 320, 200)):
            page.set_viewport_size({'width':width,'height':844})
            page.evaluate("n=>document.documentElement.style.fontSize=n+'%'", size)
            settle(page)
            if active:
                box.locator('input').focus()
            print_test(page, box, kind, mode, value, fmt)
            prints += 1
    assert page.locator('#' + derivation + '[open]').count() == 1
    assert not errors, errors
    page.close()
    return count, prints, init[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base')
    parser.add_argument('--chrome', default='/usr/bin/google-chrome')
    parser.add_argument('--screens', type=Path)
    parser.add_argument('--only', choices=list(SAMPLES))
    args = parser.parse_args()
    base = args.base.rstrip('/') + '/'
    assert urlsplit(base).hostname in ('127.0.0.1','localhost','::1')
    if args.screens:
        args.screens.mkdir(parents=True, exist_ok=True)
    modes = [('native','light'), ('blocked','light'), ('enabled','light'),
             ('enabled','dark'), ('enabled','warm'), ('enabled','forced')]
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=args.chrome,
              args=['--disable-gpu', '--renderer-process-limit=2'])
        layouts = prints = 0
        reference = {}
        for mode, palette in modes:
            for info in PAGES:
                if args.only and info[1] != args.only:
                    continue
                n, p, text = exercise(browser,base,mode,palette,args.screens,*info)
                assert reference.setdefault(info[1], text) == text
                layouts += n
                prints += p
                print(info[1], mode, palette, 'passed', flush=True)
        browser.close()
    print(layouts, 'layouts and', prints, 'native PDF exports passed')


if __name__ == '__main__':
    main()
