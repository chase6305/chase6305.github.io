"""Check the route into the web primer, native results and printing in Chromium.

Run against a loopback Hugo build, including a project-site base path if needed.
The offline file has a separate extraction test in 2026-12-28-stopping.
"""
import re
import subprocess
from argparse import ArgumentParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from playwright.sync_api import sync_playwright

PRIMER = 'experiments/two-second-cart/'
SIM = 'posts/robotics/dynamics/differentiable-simulation/'
APG = 'posts/robotics/dynamics/analytic-policy-gradient/'


def settle(page):
    # Driving a requestAnimationFrame callback from the document would hang
    # in the script-disabled case. Font loading and image decoding are native.
    page.evaluate('document.fonts.ready')
    page.evaluate("Promise.all([...document.querySelectorAll('.cart-primer img')].map(i=>i.decode()))")
    page.wait_for_timeout(90)


def paper(page, paper_size, active):
    before = page.evaluate("""() => [
      [...document.querySelectorAll('.cart-primer details')].map(e=>e.open),
      ...[...document.querySelectorAll('.cart-primer input')].map(e=>e.value),
      document.activeElement.id, location.href
    ]""")
    pdf = page.pdf(format=paper_size, tagged=True, print_background=True)
    text = subprocess.check_output(['pdftotext', '-layout', '-', '-'], input=pdf).decode()
    parts = [re.sub(r'\s+', '', part) for part in text.strip().split('\f')]
    assert len(parts) == 2, (paper_size, [len(t) for t in parts])
    first, second = parts
    for fragment in ['三辆车会一起到吗', '甲车刚好到线', '记住这两个数',
                     '起步速度为每秒1.5米' if active else '起步速度为每秒1.1米']:
        assert fragment in first, (fragment, first)
    for fragment in ['同一条规则用两次', '0.226875', '车能不能停住',
                     '比例为1.2' if active else '比例为0.51']:
        assert fragment in second, (fragment, second)
    assert ('甲跑得最远，也正好到线' if active else '甲跑得最远，也离目标最近') in first
    assert ('后移42厘米' if active else '再前移1.47厘米') in second
    assert '再试APG与PPO' not in second
    settle(page)
    after = page.evaluate("""() => [
      [...document.querySelectorAll('.cart-primer details')].map(e=>e.open),
      ...[...document.querySelectorAll('.cart-primer input')].map(e=>e.value),
      document.activeElement.id, location.href
    ]""")
    assert before == after, (before, after)


def check_arrivals(page, base, enabled):
    # Use the guide link, not the repeated reference in the main text.
    visits = 0
    for slug, fragment in ((SIM, 'simulation'), (APG, 'policy')):
        page.goto(urljoin(base, slug))
        settle(page)
        link = page.locator('.blog-primer-link a')
        dest = urljoin(base, PRIMER + '#' + fragment)
        assert link.evaluate('a=>a.href') == dest
        box = link.bounding_box()
        assert box['y'] > 0 and box['y'] + box['height'] < 844
        assert box['height'] >= 44, box
        link.press('Enter')
        page.wait_for_url(dest)
        settle(page)
        visible = """() => {
          const heading = document.querySelector(':target');
          const bar = document.querySelector('.hextra-nav-container nav');
          if (!bar || !heading) return false;
          const r = heading.getBoundingClientRect();
          return r.top > bar.getBoundingClientRect().bottom && r.bottom < innerHeight
            && document.elementFromPoint(r.left+4, r.top+7)===heading;
        }"""
        for _ in range(40):
            if page.evaluate(visible):
                break
            page.wait_for_timeout(80)
        else:
            raise AssertionError('Heading obscured at ' + page.url)
        if enabled:
            assert page.evaluate("document.activeElement === document.querySelector(':target')")
            page.keyboard.press('Tab')
            assert page.evaluate('document.activeElement.id') == ('speed' if slug == SIM else 'gain')
        visits += 1
    page.goto(urljoin(base, 'experiments/'))
    intro = page.locator('.content a[href$="/experiments/two-second-cart/"]').first
    intro.tap()
    page.wait_for_url(urljoin(base, PRIMER))
    settle(page)
    return visits + 1


def check_sizing(page, active, width, size):
    page.set_viewport_size({'width': width, 'height': 844})
    page.evaluate("n => document.documentElement.style.fontSize = n + '%'", size)
    settle(page)
    state = page.evaluate("""() => {
      const root = document.querySelector('.cart-primer');
      const checks = [...root.querySelectorAll('input,button,summary,a'),
        ...document.querySelectorAll('.primer-more a')].filter(a=>a.checkVisibility());
      return {
        shown:root.querySelector('input').checkVisibility(),
        images:[...root.querySelectorAll('img')].map(i=>[i.naturalWidth,i.naturalHeight]),
        page:document.documentElement.scrollWidth,
        tooSmall:checks.filter(a=>a.getBoundingClientRect().height<44).map(a=>a.outerHTML),
        wide:[...root.querySelectorAll('*')].filter(e=>e.clientWidth&&e.scrollWidth>e.clientWidth+1)
          .map(a=>a.outerHTML.slice(0,140))
      };
    }""")
    assert state['page'] <= width+1 and not state['tooSmall'] and not state['wide'], (width, size, state)
    assert state['shown'] == active, state
    assert len(state['images']) == 2 and all(min(row) > 0 for row in state['images']), state
    if active:
        for values, name in ((['1','1.1','1.5'], 'speed'), (['0.5','0.51','0.725','1.2'], 'gain')):
            box = page.locator('aside:has(#' + name + ')')
            for value in values:
                button = box.locator('button[value="' + value + '"]')
                button.tap()
                assert button.get_attribute('aria-pressed') == 'true'
                assert box.locator('button[aria-pressed=true]').count() == 1
                assert box.locator('input').input_value() == value
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
        assert page.locator('[data-sensor]').inner_text() == '2.25'
        assert page.locator('[data-second]').inner_text() == '往回走 0.72 米'
        assert page.locator('[data-gain-change]').inner_text().endswith('前移了 63 厘米。')
    else:
        assert page.locator('[data-sensor]').inner_text() == '2.05'
        assert page.locator('[data-second]').inner_text() == '向前走 0.7497 米'


def exercise(browser, base, mode, color, full, screens=None):
    enabled = mode != 'native'
    active = mode == 'enhanced'
    page = browser.new_page(java_script_enabled=enabled, has_touch=True,
                            is_mobile=True, viewport={'width': 320, 'height': 844},
                            color_scheme='dark' if color == 'dark' else 'light',
                            forced_colors='active' if color == 'forced' else 'none')
    page.set_default_timeout(8000)
    errors = []
    page.on('pageerror', lambda err: errors.append(str(err)))
    page.on('response', lambda r: errors.append((r.status, r.url)) if r.status >= 400 else None)
    if mode == 'blocked':
        page.route('**/cart-primer*.js', lambda route: route.abort())
    if full:
        visits = check_arrivals(page, base, enabled)
    else:
        visits = 0
        page.goto(urljoin(base, PRIMER))
    settle(page)
    if color == 'warm':
        page.evaluate("document.documentElement.classList.remove('dark');document.documentElement.classList.add('warm')")
    assert page.locator('[data-hold]').inner_text() == '2.2'
    assert page.locator('[data-finish]').inner_text() == '甲跑得最远，也离目标最近。'
    split = page.locator('.primer-split')
    split.locator('summary').press('Enter')
    assert split.locator('[data-intermediate]').inner_text() == '2.265'
    assert split.locator('[data-early]').inner_text() == '前移 1.5 厘米'
    assert split.locator('[data-late]').inner_text() == '再前移 1.47 厘米'
    if active:
        page.locator('#speed').press('End')
        assert page.locator('[data-finish]').inner_text() == '甲跑得最远，乙正好到线。'
        page.locator('#gain').press('End')
        assert split.locator('[data-early]').inner_text() == '前移 105 厘米'
        assert split.locator('[data-late]').inner_text() == '后移 42 厘米'
        page.locator('button[value="1.1"]').click()
        page.locator('button[value="0.51"]').click()
    split.locator('summary').press('Enter')
    assert page.locator('[data-end]').inner_text() == '2.2797'
    if screens:
        for width in (320, 1440):
            page.set_viewport_size({'width': width, 'height': 844})
            settle(page)
            page.screenshot(path=screens / f'{mode}-{color}-{width}.png', full_page=True)
        page.set_viewport_size({'width': 320, 'height': 844})
        settle(page)
    if active:
        page.locator('#gain').press('End')
        page.keyboard.press('ArrowLeft')
        assert page.locator('#gain').input_value() == '1.195'
        page.locator('#gain').press('Home')
        assert page.locator('[data-end]').inner_text() == '0'
    layouts = 0
    for width in (320, 390, 768, 1440):
        for size in (100, 200):
            check_sizing(page, active, width, size)
            layouts += 1
    page.locator('.cart-primer summary').first.press('Enter')
    assert page.locator('.cart-primer details[open]').count() == 1
    for fmt, width, size in [('A4', 1440, 100), ('Letter', 320, 200)]:
        page.set_viewport_size({'width': width, 'height': 844})
        page.evaluate("n => document.documentElement.style.fontSize = n + '%'", size)
        settle(page)
        paper(page, fmt, active)
    links = page.locator('.primer-more a,.cart-primer footer a[href*="/posts/"]')
    expected = [APG+'#try-cart-vote', PRIMER+'practice/', SIM+'#same-replay',
                APG+'#backward', APG+'#braking', SIM+'gradient-lab.zip']
    urls = links.evaluate_all('as=>as.map(a=>a.href)')
    assert urls == [urljoin(base, u) for u in expected], urls
    assert not errors, errors
    page.close()
    return visits, layouts


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('base')
    parser.add_argument('--chrome', default='/usr/bin/google-chrome')
    parser.add_argument('--screens', type=Path, help='Save the initial mobile and desktop layouts')
    args = parser.parse_args()
    base = args.base.rstrip('/') + '/'
    assert urlsplit(base).hostname in ('127.0.0.1', 'localhost', '::1')
    if args.screens:
        args.screens.mkdir(parents=True, exist_ok=False)
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=args.chrome,
            args=['--disable-gpu', '--renderer-process-limit=2'])
        cases = [('enhanced', 'light'), ('native', 'light'), ('blocked', 'light'),
                 ('enhanced', 'dark'), ('enhanced', 'warm'), ('enhanced', 'forced')]
        visits = layouts = 0
        for mode, color in cases:
            added, tested = exercise(browser, base, mode, color, mode != 'blocked' and color == 'light',
                                     args.screens)
            visits += added
            layouts += tested
            print(mode, color, 'passed', flush=True)
        browser.close()
    print(f'{visits} site entrances, {layouts} layouts and {2*len(cases)} two-page PDFs passed')


if __name__ == '__main__':
    main()
