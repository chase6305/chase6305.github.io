"""Follow cart settings from the primer and verify a single exercise per URL.

The page's clipboard is stubbed. No desktop clipboard access or writes.
"""
from argparse import ArgumentParser
from pathlib import Path
from urllib.parse import urlencode, urljoin, urlsplit

from playwright.sync_api import sync_playwright

PRIMER = 'experiments/two-second-cart/'
SIM = 'posts/robotics/dynamics/differentiable-simulation/'
APG = 'posts/robotics/dynamics/analytic-policy-gradient/'
CASES = {
    SIM: {
        'cart-speed': {'speed': '1.13'},
        'speed-step': {'rate': '0.36'},
        'cart-frame': {'steps': '7', 'balanced': '1'},
        'cart-arrival': {'thrust': '2.35'},
        'damping': {'b': '1.9', 'k': '6', 'n': '4'},
        'bounce': {'time': '0.722'},
        'impact': {'distance': '98', 'radius': '2'},
    },
    APG: {
        'cart-gain': {'gain': '0.995'},
        'gain-step': {'rate': '0.55'},
        'cart-brake': {'brake': '0.81'},
        'force-loop': {'steps': '6'},
        'apg': {'theta': '-0.3', 'target': '1.5', 'rate': '0.01'},
        'control-period': {'steps': '4', 'duration': '0.5'},
        'cart-vote': {'action': '-1.2'},
        'target-width': {'width': '0.5', 'batch': '128'},
        'clipping': {'mu': '0.31', 'width': '0.3'},
    },
}


def visit(page, url):
    page.goto(url, wait_until='load')
    page.evaluate('document.fonts.ready')
    page.wait_for_timeout(180)


def sample(box):
    return box.evaluate("""e=>({
      values:Object.fromEntries([...e.querySelectorAll('[data-lab-fields] :is(select,input)')]
        .map(c=>[c.name,c.type==='checkbox'?String(+c.checked):c.value])),
      readings:[...e.querySelectorAll('section [role=status]')].map(p=>p.textContent.replace(/\\s+/g,'')),
      presets:[...e.querySelectorAll('button[aria-current=true]')].map(btn=>btn.textContent.trim()),
      url:e.querySelector('[data-replay]').href,
      status:e.querySelector('.lab-share [role=status]').textContent,
      tools:e.querySelector('[data-share-tools]').checkVisibility(),
      controls:e.querySelector('[data-lab-fields]').checkVisibility(),
      fallback:e.querySelector('[data-share-static]').checkVisibility()
    })""")


def expected(base, slug, lab, values):
    return urljoin(base, slug + '?' + urlencode(dict(lab=lab, **values)) + '#try-' + lab)


def update(box, values):
    for name, value in values.items():
        control = box.locator('[data-lab-fields] [name="' + name + '"]')
        kind = control.evaluate('c=>c.type')
        if kind == 'checkbox':
            control.set_checked(value == '1')
        elif kind == 'range':
            control.fill(value)
        else:
            control.select_option(value)
    assert sample(box)['values'] == values


def primer(page, base):
    for key, slug, value in [('speed', SIM, '1.13'), ('gain', APG, '0.995')]:
        url = urljoin(base, PRIMER) + '?other=ignore#' + ('simulation' if key == 'speed' else 'policy')
        visit(page, url)
        link = page.locator('aside:has(#' + key + ') .primer-resume')
        expected_url = expected(base, slug, 'cart-' + key, {key: value})
        slider = page.locator('#' + key)
        slider.fill(value)
        assert link.evaluate('a=>a.href') == expected_url
        assert value in link.inner_text()
        short = page.locator('[data-hold]' if key == 'speed' else '[data-end]').inner_text()
        if key == 'gain':
            assert page.locator('[data-loss]').inner_text() == '0.0000000028125'
        link.press('Enter')
        page.wait_for_url(expected_url)
        page.wait_for_timeout(200)
        box = page.locator(':target')
        assert sample(box)['values'] == {key:value}
        assert box.locator('[data-position]').last.inner_text() == short
        if key == 'gain':
            assert box.locator('[data-loss]').inner_text() == '0.0000000028125'
        page.go_back()
        page.wait_for_url(url)
        page.wait_for_timeout(180)
        assert link.evaluate('a=>a.href') == expected(base,slug,'cart-'+key,{key:slider.input_value()})


def clipboard(page, box, lab):
    page.evaluate("""() => {
      window.calls=[];
      Object.defineProperty(navigator, 'clipboard', {configurable:true,
        value:{writeText:value=>new Promise((resolve,reject)=>{
          window.calls.push(value);window.done=resolve;window.refuse=reject;
        })}});
    }""")
    button = box.locator('[data-copy-settings]')
    replay = box.locator('[data-replay]')
    status = box.locator('.lab-share [role=status]')
    old = sample(box)['url']
    button.press('Enter')
    button.press('Space')
    assert button.get_attribute('aria-disabled') == 'true'
    assert page.evaluate('window.calls') == [old]
    box.locator('[data-lab-fields] button').first.press('Space')
    assert sample(box)['url'] != old, lab
    page.evaluate('window.done()')
    assert '先前' in status.inner_text()
    assert box.locator('[data-lab-fields] button').first.evaluate('b=>b===document.activeElement')
    button.press('Enter')
    replay.focus()
    page.evaluate('window.refuse(new Error("denied"))')
    assert replay.evaluate('e=>document.activeElement===e')
    field = box.locator('.lab-share input')
    assert field.is_visible() and field.input_value() == sample(box)['url']
    page.keyboard.press('Tab')
    assert field.evaluate('e=>document.activeElement===e && e.selectionStart===0 && e.selectionEnd===e.value.length')
    button.press('Enter')
    page.evaluate('window.done()')
    assert '已复制链接' in status.inner_text() and not field.is_visible()


def geometry(page, folder, slug):
    for width, size in [(320,100), (320,200), (390,100), (768,200), (1440,100)]:
        page.set_viewport_size({'width':width, 'height':844})
        page.evaluate("n=>document.documentElement.style.fontSize=n+'%'", size)
        page.evaluate('document.fonts.ready')
        page.wait_for_timeout(100)
        problems = page.evaluate("""() => {
          const bad = [...document.querySelectorAll('.lab-share :is(a,button)')].filter(e=>{
            const b=e.getBoundingClientRect();
            return b.left < -1 || b.right>innerWidth+1 || b.height<44 || e.scrollWidth>e.clientWidth+1
             || !e.getAttribute('aria-label');
          });
          return [document.documentElement.scrollWidth-innerWidth,bad.map(e=>e.outerHTML)];
        }""")
        assert problems[0] <= 1 and not problems[1], (slug,width,size,problems)
        if folder and width in (320,1440):
            key = 'bounce' if slug == SIM else 'force-loop'
            area = page.locator('#try-' + key)
            area.evaluate("e=>e.scrollIntoView({block:'start',behavior:'instant'})")
            page.wait_for_timeout(150)
            page.screenshot(path=folder/f'{key}-{width}-{size}.png')
    page.set_viewport_size({'width':390,'height':844})


def all_links(page, base, slug, folder):
    original = urljoin(base, slug) + '?ignored=1#try-' + next(iter(CASES[slug]))
    visit(page, original)
    assert page.locator('script[src*="lab-share"]').count() == 1
    assert page.locator('.lab-share--inline').count() == len(CASES[slug])
    history = page.evaluate('history.length')
    initial, changed = {}, {}
    for lab, values in CASES[slug].items():
        box = page.locator('#try-' + lab)
        initial[lab] = sample(box)
        assert initial[lab]['tools'] and not initial[lab]['status']
        update(box, values)
        changed[lab] = sample(box)
        if lab in {'cart-speed','cart-gain','speed-step','gain-step','cart-arrival','cart-brake'}:
            assert len(initial[lab]['presets']) == 1, lab
            assert not changed[lab]['presets'], lab
        assert changed[lab]['readings'] != initial[lab]['readings']
        assert changed[lab]['url'] == expected(base, slug, lab, values), changed[lab]
    assert page.url == original and page.evaluate('history.length') == history
    geometry(page, folder, slug)
    for lab, values in CASES[slug].items():
        url = changed[lab]['url']
        visit(page, url)
        target = page.locator('#try-' + lab)
        restored = sample(target)
        assert restored == dict(changed[lab], status='已载入链接中的参数。'), (lab,restored)
        assert target.evaluate('e=>document.activeElement===e && document.querySelector(":target")===e')
        for other in CASES[slug]:
            if other != lab:
                assert sample(page.locator('#try-' + other)) == initial[other], (lab,other)
        clipboard(page, target, lab)
        # Other fields may be valid. The whole snapshot must be rejected.
        corrupt = url.replace('#try-', '&'+next(iter(values))+'=99#try-')
        visit(page,corrupt)
        assert sample(target) == dict(initial[lab],status='链接参数无效，已恢复默认示例。')
        print(lab, 'passed', flush=True)
    return initial


def review_links(browser, base, enabled):
    """Two links share the final paragraph in answer eight."""
    page = browser.new_page(java_script_enabled=enabled, reduced_motion='reduce',
                            viewport={'width': 320, 'height': 844}, has_touch=True)
    page.set_default_timeout(7000)
    visit(page, urljoin(base, APG))
    answer = page.locator('details.blog-question:has(a[href="#score-width-example"])')
    answer.locator('summary').press('Enter')
    links = answer.locator('p:last-child a')
    assert links.count() == 2
    for width, size in ((320, 100), (320, 200), (768, 200), (1440, 100), (390, 100)):
        page.set_viewport_size({'width': width, 'height': 844})
        page.evaluate("n=>document.documentElement.style.fontSize=n+'%'", size)
        page.wait_for_timeout(100)
        rects = links.evaluate_all('els=>els.map(a=>a.getBoundingClientRect().toJSON())')
        a, b = rects
        assert all(r['height'] >= 44 and r['left'] >= 0 and r['right'] <= width + 1 for r in rects), rects
        assert a['right'] + 3 <= b['left'] or a['bottom'] + 3 <= b['top'], rects
    answer.locator('summary').focus()
    for i in range(2):
        page.keyboard.press('Tab')
        assert links.nth(i).evaluate('a=>a===document.activeElement')
    dest = expected(base, APG, 'target-width', {'width': '0.1', 'batch': '32'})
    if enabled:
        links.nth(1).tap()
    else:
        page.keyboard.press('Enter')
    page.wait_for_url(dest, wait_until='load')
    page.wait_for_timeout(160)
    state = sample(page.locator('#try-target-width'))
    assert state['controls'] == enabled and state['fallback'] != enabled, state
    if enabled:
        assert state['values'] == {'width': '0.1', 'batch': '32'}, state
    assert page.locator('#try-target-width [data-apg]').inner_text() == ('0.2586' if enabled else '0.0261')
    page.context.close()



def force_route(browser, base, enabled):
    page = browser.new_page(java_script_enabled=enabled, reduced_motion='reduce', has_touch=True,
                            viewport={'width': 320, 'height': 844})
    page.set_default_timeout(7500)
    visit(page, expected(base, SIM, 'cart-frame', {'steps':'5','balanced':'1','extra':'ignore'}))
    link = page.locator('[data-force-link]')
    assert link.locator('[data-substeps]').inner_text() == '5'
    if enabled:
        control = page.locator('#compare-input')
        control.press('ArrowRight')
        assert link.locator('[data-substeps]').inner_text() == '6'
        assert page.locator('[data-balance]').is_checked()
        link.tap()
    else:
        link.press('Enter')
    page.wait_for_url(expected(base, APG, 'force-loop', {'steps':'6' if enabled else '5'}))
    box = page.locator('#try-force-loop')
    assert box.locator('#force-input').input_value() == ('6' if enabled else '5')
    box.locator('summary').press('Enter')
    assert box.locator('[data-net]').inner_text() == ('18.229' if enabled else '21.75')
    page.context.close()


def gate_route(browser, base, enabled):
    page = browser.new_page(java_script_enabled=enabled, reduced_motion='reduce',
                            viewport={'width': 320, 'height': 844})
    page.set_default_timeout(7500)
    visit(page, urljoin(base, SIM))
    page.locator('.content a[href$="/analytic-policy-gradient/#gate-count"]').first.press('Enter')
    page.wait_for_url(urljoin(base, APG) + '#gate-count')
    gate = page.locator('#gate-count')
    if not gate.evaluate('el=>el.open'):
        gate.locator('summary').press('Enter')
    assert gate.locator('tbody tr').count() == 3
    gate.locator('a[href*="lab=target-width"]').press('Enter')
    dest = expected(base, APG, 'target-width', {'width': '0.5', 'batch': '32'})
    page.wait_for_url(dest, wait_until='load')
    box = page.locator('#try-target-width')
    box.locator('.target-gate summary').press('Enter')
    reading = box.locator('[data-gate-untouched]')
    assert reading.inner_text() == ('85.64%' if enabled else '92.44%')
    if enabled:
        assert box.locator('[data-gate-enter]').inner_text() == '35.29'
        assert box.locator('[data-gate-leave]').inner_text() == '13.05'
        box.locator('select').select_option('512')
        assert reading.inner_text() == '8.36%'
    else:
        assert box.locator('[data-share-static]').is_visible()
    page.context.close()


def fallbacks(browser, base, baseline):
    count = 0
    for slug, lab in ((APG,'cart-gain'),(APG,'apg'),(SIM,'cart-frame'),(SIM,'impact')):
        for mode in ('native','calculator','sharing'):
            page = browser.new_page(java_script_enabled=mode!='native', viewport={'width':320,'height':844})
            if mode != 'native':
                script = 'lab-share' if mode=='sharing' else ('cart-lab' if lab.startswith('cart') else 'gradient-lab')
                page.route('**/'+script+'*.js',lambda r:r.abort())
            visit(page,expected(base,slug,lab,CASES[slug][lab]))
            state = sample(page.locator('#try-'+lab))
            assert not state['tools'] and state['fallback'] and not state['url'], (lab,mode,state)
            assert state['controls'] == (mode=='sharing')
            assert state['values'] == baseline[lab]['values']
            assert state['readings'] == baseline[lab]['readings'], (mode,lab)
            assert page.locator('[data-share-static]:visible').count() == 1
            page.close()
            count += 1
    return count


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('base')
    parser.add_argument('--chrome',default='/usr/bin/google-chrome')
    parser.add_argument('--screens',type=Path)
    args = parser.parse_args()
    if args.screens:
        args.screens.mkdir(parents=True,exist_ok=True)
    base = args.base.rstrip('/') + '/'
    assert urlsplit(base).hostname in ('127.0.0.1','localhost','::1')
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=args.chrome,
                  args=['--disable-gpu','--renderer-process-limit=2'])
        page = browser.new_page(viewport={'width':390,'height':844},is_mobile=True,has_touch=True)
        page.set_default_timeout(7500)
        errors = []
        page.on('pageerror', lambda e:errors.append(str(e)))
        primer(page,base)
        print('Both primer transitions passed', flush=True)
        baseline = {}
        for slug in CASES:
            baseline.update(all_links(page,base,slug,args.screens))
        assert not errors, errors
        page.close()
        count = fallbacks(browser,base,baseline)
        for enabled in (True, False):
            review_links(browser, base, enabled)
            gate_route(browser, base, enabled)
            force_route(browser, base, enabled)
        browser.close()
    print(len(baseline),'experiment links and',count,'fallback cases passed')


if __name__ == '__main__':
    main()
