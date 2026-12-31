"""Follow the local reader's lesson-to-article links by keyboard and touch."""
from argparse import ArgumentParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

from playwright.sync_api import sync_playwright

from check_reader import check_settings

SIM = 'differentiable-simulation.html'
APG = 'analytic-policy-gradient.html'


def follow(page, link, book, fragment, touch):
    if touch:
        link.tap()
    else:
        link.press('Enter')
    page.wait_for_url(lambda url: urlsplit(url).path.endswith('/'+book)
                      and urlsplit(url).fragment == fragment, wait_until='load')
    page.evaluate('document.fonts.ready')
    page.evaluate('Promise.all([...document.images].map(i=>i.decode()))')
    page.wait_for_timeout(150)
    region = page.locator('#'+fragment)
    state = region.evaluate("""el => {
      const y = el.getBoundingClientRect().top;
      const nav = document.querySelector('.offline-head').getBoundingClientRect().bottom;
      return {y,nav,ok:y>=nav-1 && y<innerHeight-35 &&
        document.documentElement.scrollWidth<=innerWidth+1};
    }""")
    if not state['ok']:
        raise ValueError((page.url, state))
    return region


def verify(browser, folder, width, height, touch):
    page = browser.new_page(offline=True, reduced_motion='reduce', has_touch=True,
                            viewport=dict(width=width,height=height))
    page.set_default_timeout(8000)
    page.set_default_navigation_timeout(10000)
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.on('request', lambda r: errors.append(r.url[:175]) if r.url.startswith('http') else None)

    for field, value, book in [('speed','2',SIM), ('gain','0.995',APG)]:
        page.goto((folder/'first-steps.html').as_uri())
        page.locator('#'+field).fill(value)
        link = page.locator(f'aside:has(#{field}) .primer-resume')
        box = follow(page, link, book, 'try-cart-'+field, touch)
        check_settings(box, page.url)
        assert box.locator('input[type=range]').input_value()==value
        if field=='gain':
            assert box.locator('[data-loss]').inner_text()=='0.0000000028125'

    for value, left, right in [('2.5','+0.25','+0.34375'), ('3','0','−1'), ('-1','+2','+1')]:
        page.goto((folder/'comparison.html').as_uri())
        button = page.locator(f'button[value="{value}"]')
        if touch:
            button.tap()
        else:
            button.press('Enter')
        box = follow(page, page.locator('#shot-resume'), APG, 'try-cart-vote', touch)
        check_settings(box, page.url)
        assert box.locator('input[type=range]').input_value()==value
        assert box.locator('[data-path-average]').inner_text()==left
        assert box.locator('[data-ratio-average]').inner_text()==right

    page.goto((folder/SIM).as_uri()+'?lab=cart-frame&steps=5&balanced=1#try-cart-frame')
    if touch:
        page.locator('#compare-input').press('ArrowRight')
    box = follow(page, page.locator('[data-force-link]'), APG, 'try-force-loop', touch)
    check_settings(box, page.url)
    assert urlsplit(page.url).query == 'lab=force-loop&steps='+('6' if touch else '5')
    box.locator('summary').press('Enter')
    assert box.locator('[data-net]').inner_text()==('18.229' if touch else '21.75')

    page.goto((folder/SIM).as_uri())
    gate = follow(page, page.locator('.content a[href$="#gate-count"]').first, APG, 'gate-count', touch)
    assert gate.evaluate('el=>el.open')
    box = follow(page, gate.locator('a[href*="lab=target-width"]'), APG, 'try-target-width', touch)
    check_settings(box, page.url)
    box.locator('.target-gate summary').press('Enter')
    assert box.locator('[data-gate-untouched]').inner_text()=='85.64%'
    box.locator('select').select_option('512')
    assert box.locator('[data-gate-untouched]').inner_text()=='8.36%'
    page.context.close()
    assert not errors, errors
    print(width, height, 'touch' if touch else 'keyboard', '8 jumps passed',flush=True)


def verify_guide(browser, folder, width, enabled):
    """Navigate from each question, then use browser Back to resume the guide."""
    index = (folder / 'index.html').as_uri()
    touch = enabled and width == 320
    page = browser.new_page(viewport={'width': width, 'height': 790}, offline=True,
                            java_script_enabled=enabled, has_touch=touch, reduced_motion='reduce')
    page.set_default_timeout(8000)
    errors = []
    page.on('pageerror', lambda exc: errors.append(str(exc)))
    page.goto(index)
    links = page.locator('ol.rows li a')
    count = links.count()
    if page.locator('ol.rows li h3 a').count() != 9 or count != 20:
        raise ValueError('Review the nine question routes and eleven follow-up links')
    for i in range(count):
        link = links.nth(i)
        expected = urljoin(index, link.get_attribute('href'))
        fragment = unquote(urlsplit(expected).fragment)
        link.evaluate("a => a.scrollIntoView({block:'center'})")
        if touch:
            link.tap()
        else:
            link.press('Enter')
        page.wait_for_url(lambda url: unquote(url) == unquote(expected))
        page.evaluate('document.fonts.ready')
        page.wait_for_timeout(150)
        if fragment:
            target = page.locator('[id="' + fragment + '"]')
            if enabled and '?lab=' in expected:
                check_settings(target, expected)
            visible = target.evaluate("""el => {
              const top = el.getBoundingClientRect().top;
              const header = document.querySelector('.offline-head')?.getBoundingClientRect().bottom || 0;
              return top >= header - 2 && top < innerHeight - 35;
            }""")
            if not visible:
                raise ValueError(f'Guide destination obscured: {expected}')
        page.go_back()
        page.wait_for_url(index)
        page.evaluate('document.fonts.ready')
        page.wait_for_timeout(80)
        if not link.evaluate("""a => {
            const box = a.getBoundingClientRect();
            return box.bottom > 0 && box.top < innerHeight;
        }"""):
            raise ValueError(f'Lost reading position after returning from {expected}')
    page.context.close()
    if errors:
        raise ValueError(errors)
    print(f'{width}px scripts={enabled}: {count} guide round trips passed', flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--chrome',default='/usr/bin/google-chrome')
    parser.add_argument('--guide-only', action='store_true', help='check question links and browser Back only')
    args=parser.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=args.chrome,
                                    args=['--disable-gpu','--renderer-process-limit=2'])
        if args.guide_only:
            for width in (320, 1440):
                for enabled in (True, False):
                    verify_guide(browser, args.directory.resolve(), width, enabled)
        else:
            for dims in ((320,844),(740,318),(1440,920)):
                for use_touch in (False,True):
                    verify(browser,args.directory.resolve(),*dims,use_touch)
        browser.close()
