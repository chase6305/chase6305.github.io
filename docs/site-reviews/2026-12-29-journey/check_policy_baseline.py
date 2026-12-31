"""Check all three policy exercises using the same Hugo HTML in all input modes."""
import hashlib
import subprocess
import sys
from argparse import ArgumentParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from check_carry import clipboard, expected, sample, visit
from check_mobile_chapters import AXE, size
from playwright.sync_api import sync_playwright

ARTICLE = 'posts/rl/'
LAB = 'policy-baseline'
RATIO = 'ppo-ratio'
ROUTE = 'route-change'
SELECTOR = '#try-' + LAB
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'content' / ARTICLE))
from policy_baseline import compare
from ppo_clip import HIGH, LOW
from ppo_clip import compare as compare_ratio
from route_change import compare as compare_route


def states(page, box, base):
    # Compare the actual eight displayed contributions/moments for each slider
    # stop with an exact fractional calculation. Include the shared URL.
    result = box.evaluate("""box=>{
      const slider=box.querySelector('input');
      return Array.from({length:99},(_,id)=>{
        slider.value=id+1;
        slider.dispatchEvent(new Event('input',{bubbles:true}));
        return [[...box.querySelectorAll('tbody td')].map(t=>Number(t.textContent.replace('−','-'))),
                box.querySelector('[data-replay]').href,box.querySelector('[data-verdict]').innerText,
                slider.getAttribute('aria-valuetext'),
                ['base','left','right'].map(key=>Number(box.querySelector('[data-equal-'+key+']').textContent))];
      });
    }""")
    for rate, (cells, link, note, label, equal) in enumerate(result, 1):
        _, one, two, baseline, matched = compare(rate)
        assert cells == [float(x) for pair in zip(one, two) for x in pair], (rate, cells)
        assert equal == [float(x) for x in (baseline, *matched[:2])], (rate, equal)
        assert str(float(one[3])).removesuffix('.0') in note
        assert not two[3] or str(float(two[3])) in note
        assert link == expected(base, ARTICLE, LAB, {'right': str(rate)})
        assert ('变为零' if rate == 50 else '减小' if rate < 84 else '增大') in note
        assert label == f'{rate}%'


def ratio_states(box, base):
    result = box.evaluate("""box=>{
      const slider=box.querySelector('input');
      return Array.from({length:99},(_,id)=>{
        slider.value=id+1;
        slider.dispatchEvent(new Event('input',{bubbles:true}));
        const numbers=selector=>[...box.querySelectorAll(selector)].map(
          t=>Number(t.textContent.replace('−','-').replace('%','')));
        return [numbers('tbody td'),box.querySelector('[data-replay]').href,
                box.querySelector('[data-verdict]').innerText,slider.getAttribute('aria-valuetext'),
                numbers('[data-left-rate],[data-right-rate]')];
      });
    }""")
    for rate, (cells, link, note, label, rates) in enumerate(result, 1):
        left, right, outside, reduced, value, lo, hi = compare_ratio(rate)
        clamp = lambda x: max(LOW, min(HIGH, x))
        rows = [list(v[:2]) + [sign * clamp(v[0]), v[-1]] for sign,v in [(-1,left),(1,right)]]
        assert cells == [float(x) for pair in zip(*rows) for x in pair], (rate, cells)
        assert rates == [100-rate, rate] and label == f'{rate}%'
        assert link == expected(base, ARTICLE, RATIO, {'right': str(rate)})
        assert ('都越界' in note) == bool(outside)
        assert ('改变了两项' in note) == bool(reduced)
        assert ('没有改变' in note) != bool(reduced)
        assert ('平均目标是 ' + f'{float(value):g}'.replace('-', '−') + '。') in note
        assert ('往下调' if lo != hi else '会上升' if lo else '都不变') in note


def keyboard(page, box, slider, presets, minimum=1, maximum=99):
    page.keyboard.press('Tab')
    control = box.locator(slider)
    assert control.evaluate("e=>e===document.activeElement")
    page.keyboard.press('End')
    assert control.input_value() == str(maximum)
    page.keyboard.press('Home')
    page.keyboard.press('ArrowRight')
    assert control.input_value() == str(minimum + 1)
    for rate in presets:
        page.keyboard.press('Tab')
        button = box.locator(f'button[data-choice="{rate}"]')
        assert button.evaluate("e=>e===document.activeElement")
        page.keyboard.press('Enter')
        assert button.get_attribute('aria-pressed') == 'true'
        assert box.locator('[aria-pressed=true]').count() == 1
        assert control.input_value() == str(rate)


def stable_columns(box, slider, scale):
    # The variance row may go from a single digit to eight decimal places.
    # Check every stop, including the transitions between the preset buttons.
    result = box.evaluate("""(box, selector)=>{
      const input=box.querySelector(selector), initial=input.value, t=box.querySelector('table');
      const geometry=new Set(), clipped=[], overflow=[];
      function change(i) {
        input.value=i;
        input.dispatchEvent(new Event('input',{bubbles:true}));
      }
      for (let n=Number(input.min); n<=Number(input.max); n+=Number(input.step)) {
        change(n);
        const widths=[...t.rows[0].cells].map(c=>c.getBoundingClientRect().width);
        geometry.add([t.offsetHeight,t.scrollWidth,...widths].join(','));
        if ([...t.querySelectorAll('td,th')].some(c=>c.scrollWidth>c.clientWidth+1)) clipped.push(n);
        if (t.scrollWidth>t.clientWidth+1) overflow.push(n);
      }
      change(initial);
      return {sizes:[...geometry],clipped,overflow};
    }""", slider)
    assert len(result['sizes']) == 1 and not result['clipped'], (slider, scale, result)
    if scale == 100:
        assert not result['overflow'], (slider, scale, result)


def layout(page, box, args, mode, lab, slider, presets):
    active = mode == 'enabled'
    if active and args.axe:
        assert hashlib.sha256(args.axe.read_bytes()).hexdigest() == AXE
        page.add_script_tag(path=str(args.axe))
        audit = box.evaluate("""async e=>{
              const report=await axe.run(e);
              return [report.violations.map(x=>x.id),report.incomplete.map(x=>x.id)];
            }""")
        assert not audit[0], audit
        print('Axe checks requiring review:', audit[1])
    geometry = []
    for w, scale, theme in [(320,100,'light'),(320,200,'dark'),(390,100,'warm'),
                            (768,200,'forced'),(1440,100,'light')]:
        size(page, w, 844, scale, theme)
        if active:
            stable_columns(box, slider, scale)
            for rate in presets:
                box.locator(f'button[data-choice="{rate}"]').tap()
                assert box.locator(slider).input_value() == str(rate)
        row = box.evaluate("""e=>{
          const table=e.querySelector('table'), wide=table.scrollWidth>table.clientWidth;
          const clip=[...e.querySelectorAll('th,td,p,button,a,label')].filter(x=>x.clientWidth && x.scrollWidth>x.clientWidth+1);
          const hits=[...e.querySelectorAll('button,input')].filter(x=>x.checkVisibility());
          return [innerWidth,table.clientWidth,table.scrollWidth,document.documentElement.scrollWidth,
            clip.map(x=>x.innerText), hits.some(x=>x.offsetWidth<44||x.offsetHeight<44),wide && table.tabIndex!==0];
        }""")
        assert row[0] == w and row[3] <= w+1 and not any(row[4:]), (mode,scale,row)
        if row[1] < row[2]:
            for side in ('start', 'end'):
                caption = box.evaluate("""(e,side)=>{
                  const t=e.querySelector('table');
                  t.scrollLeft=side==='end'? t.scrollWidth : 0;
                  const r=t.getBoundingClientRect(), c=t.caption.getBoundingClientRect();
                  const h=t.previousElementSibling;
                  return [c.left>=r.left-1 && c.right<=r.right+1,
                    t.caption.scrollWidth<=t.caption.clientWidth+1,
                    h.matches('.blog-table-scroll-hint') && h.checkVisibility()];
                }""", side)
                assert caption == [True, True, mode!='native'], (mode,side,caption)
            box.evaluate("e=>{e.querySelector('table').scrollLeft=0}")
            table = box.locator('table')
            table.focus()
            page.keyboard.press('ArrowRight')
            page.wait_for_timeout(210)
            assert table.evaluate('e=>e.scrollLeft>0')
            table.evaluate('e=>e.scrollLeft=0')
        geometry.append(row[:3])
        if args.screens:
            box.screenshot(path=args.screens/f'{lab}-{mode}-{w}-{scale}.png')
    print(lab, mode, geometry, flush=True)
    return geometry


def make_page(browser, base, mode, args):
    active = mode == 'enabled'
    page = browser.new_page(viewport={'width': 320, 'height': 804},
                            java_script_enabled=mode != 'native', has_touch=True,
                            is_mobile=True, reduced_motion='reduce')
    page.set_default_timeout(15000)
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    if mode == 'blocked':
        page.route('**/policy-baseline*.js', lambda route: route.abort())
    return page, active, errors


def check(browser, base, mode, args):
    page, active, errors = make_page(browser, base, mode, args)
    address = expected(base, ARTICLE, LAB, {'right': '90'})
    visit(page, address)
    box = page.locator(SELECTOR)
    initial = sample(box)
    assert initial['controls'] == initial['tools'] == active, initial
    assert initial['fallback'] != active and initial['values']['right'] == ('90' if active else '50')
    if active:
        assert page.locator('script[src*="policy-baseline"]').count() == 1
        states(page, box, base)
        keyboard(page, box, '#right-turn', (50,83,84,90))
        assert page.url == address
        box.locator('details summary').click()
        assert box.locator('details[open] [data-equal-base]').is_visible()
    other = page.locator('#try-' + RATIO)
    assert sample(other)['values'] == {'right':'70'}
    layout(page, box, args, mode, LAB, '#right-turn', (50,83,84,90))
    printed = 0
    if mode != 'blocked':
        before = sample(box)
        pdf = page.pdf(format='A4', tagged=True, print_background=True)
        reader = subprocess.run(['pdftotext', '-layout', '-', '-'], input=pdf, capture_output=True, check=True)
        assert not reader.stderr, reader.stderr.decode()
        text = reader.stdout.decode()
        assert '左右滚动看全表' not in ''.join(text.split())
        matches = [s for s in text.split('\f') if '右转参数的梯度估计' in ''.join(s.split())]
        assert len(matches) == 1, len(matches)
        page_text = ''.join(matches[0].split())
        for item in (['0.1296','0.2304','方差增大'] if active else ['方差变为零','抽到左转']):
            assert item in page_text, (mode,item,page_text[-500:])
        assert sample(box) == before
        assert sample(other)['values'] == {'right':'70'}
        sections = [''.join(p.split()) for p in text.split('\f') if '两条旧记录对策略目标的贡献' in ''.join(p.split())]
        assert len(sections) == 1
        for item in ('新旧概率比0.61.4','取较小值−0.81.2','平均目标是0.2'):
            assert item in sections[0], (mode,item,sections[0])
        route_pages = [''.join(p.split()) for p in text.split('\f') if '每次从路口出发' in ''.join(p.split())]
        assert len(route_pages) == 1
        for item in ('选路+3.5+3.5', '到站−1.5−4.5', '合计+2−1', '少得1分'):
            assert item in route_pages[0], (mode, item, route_pages[0])
        printed = 1
        if args.screens:
            (args.screens/f'{mode}.pdf').write_bytes(pdf)
    if active:
        visit(page, urljoin(base, ARTICLE) + '?lab=policy-baseline&right=90&right=50' + SELECTOR)
        bad = sample(box)
        assert '无效' in bad['status'] and bad['values']['right'] == '50'
    page.close()
    assert not errors, errors
    print(mode, 'A4', printed, flush=True)


def check_ratio(browser, base, mode, args):
    page, active, errors = make_page(browser, base, mode, args)
    address = expected(base, ARTICLE, RATIO, {'right': '30'})
    visit(page, address)
    box = page.locator('#try-' + RATIO)
    baseline = page.locator(SELECTOR)
    initial = sample(box)
    assert initial['controls'] == initial['tools'] == active, initial
    assert initial['fallback'] != active
    assert initial['values'] == {'right':'30' if active else '70'}
    assert sample(baseline)['values'] == {'right':'50'}
    if active:
        assert '没有改变任何一项' in initial['readings'][0]
        ratio_states(box, base)
        keyboard(page, box, '#candidate-right', (30,40,50,60,70))
        assert page.url == address
    else:
        assert '平均目标是0.2' in initial['readings'][0]
        assert box.locator('tbody td').all_text_contents() == [
            '0.6','1.4','−0.6','1.4','−0.8','1.2','−0.8','1.2']
    layout(page, box, args, mode, RATIO, '#candidate-right', (30,40,50,60,70))
    if active:
        # Both demonstrations have a field named right. Selecting one URL must
        # never overwrite the other's defaults or update the address bar.
        clipboard(page, box, RATIO)
        assert page.url == address
        assert sample(box)['values'] == {'right':'30'}
        assert sample(baseline)['values'] == {'right':'50'}
        page.reload(wait_until='load')
        page.wait_for_timeout(200)
        assert sample(box)['values'] == {'right':'30'}
        assert sample(baseline)['values'] == {'right':'50'}
        visit(page, urljoin(base,ARTICLE) + '?lab=ppo-ratio&right=100#try-ppo-ratio')
        bad = sample(box)
        assert '无效' in bad['status'] and bad['values']['right'] == '70'
        assert '无效' not in sample(baseline)['status']
    page.close()
    assert not errors, errors


def check_route(browser, base, mode, args):
    page, active, errors = make_page(browser, base, mode, args)
    address = expected(base, ARTICLE, ROUTE, {'shift':'34'})
    visit(page, address)
    box = page.locator('#try-' + ROUTE)
    initial = sample(box)
    assert initial['controls'] == initial['tools'] == active, initial
    assert initial['fallback'] != active
    assert initial['values'] == {'shift':'34' if active else '50'}, initial
    assert sample(page.locator(SELECTOR))['values'] == {'right':'50'}
    assert sample(page.locator('#try-' + RATIO))['values'] == {'right':'70'}
    presets = (0, 5, 33, 34, 50)
    if active:
        rows = box.evaluate("""box=>{
          const slider=box.querySelector('#route-shift');
          return Array.from({length:76}, (_,shift)=>{
            slider.value=String(shift);
            slider.dispatchEvent(new Event('input',{bubbles:true}));
            const text=key=>box.querySelector('[data-'+key+']').textContent;
            const scores=[...box.querySelectorAll('tbody td')].map(
              cell=>Number(cell.textContent.replace('−','-')));
            return [scores,text('shift'),text('lower'),text('scan'),text('verdict'),
                    slider.getAttribute('aria-valuetext'),box.querySelector('[data-replay]').href];
          });
        }""")
        for i, (scores, shift, lower, scan, note, label, link) in enumerate(rows):
            r = compare_route(i)
            assert scores == list(map(float, (r.fork, r.fork, r.old_station,
                                              r.new_station, r.predicted, r.actual))), (i, scores)
            assert (shift, lower, scan) == (str(i), f'{25+i}%', f'{75-i}%')
            assert label == f'{i} 个百分点'
            assert link == expected(base, ARTICLE, ROUTE, {'shift':str(i)})
            assert ('多得' if r.actual>0 else '少得' if r.actual<0 else '没变') in note
            value = str(float(r.new_return)).removesuffix('.0').replace('-', '−')
            assert value in note, (i, value, note)
        keyboard(page, box, '#route-shift', presets, 0, 75)
        assert page.url == address
    else:
        assert box.locator('tbody td').all_text_contents() == [
            '+3.5','+3.5','−1.5','−4.5','+2','−1']
        assert '少得1分' in initial['readings'][0]
    layout(page, box, args, mode, ROUTE, '#route-shift', presets)
    if active:
        clipboard(page, box, ROUTE)
        assert page.url == address and sample(box)['values'] == {'shift':'0'}
        assert sample(page.locator('#try-' + RATIO))['values'] == {'right':'70'}
        visit(page, urljoin(base, ARTICLE) + '?lab=route-change&shift=76#try-route-change')
        assert '无效' in sample(box)['status'] and sample(box)['values']=={'shift':'50'}
        assert '无效' not in sample(page.locator(SELECTOR))['status']
    page.close()
    assert not errors, errors


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('base')
    parser.add_argument('--chrome', default='/usr/bin/google-chrome')
    parser.add_argument('--axe', type=Path)
    parser.add_argument('--screens', type=Path)
    parser.add_argument('--mode', choices=('enabled','native','blocked','all'), default='all')
    args = parser.parse_args()
    base = args.base.rstrip('/') + '/'
    assert urlsplit(base).hostname in ('localhost', '127.0.0.1', '::1')
    if args.screens:
        args.screens.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as driver:
        modes = ('enabled', 'native', 'blocked') if args.mode == 'all' else (args.mode,)
        for mode in modes:
            browser = driver.chromium.launch(executable_path=args.chrome,
                      args=['--disable-gpu','--renderer-process-limit=2'])
            check_route(browser, base, mode, args)
            check_ratio(browser, base, mode, args)
            check(browser, base, mode, args)
            browser.close()


if __name__ == '__main__':
    main()
