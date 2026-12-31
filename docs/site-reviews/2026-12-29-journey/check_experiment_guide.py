"""Check question links, touch targets and native list fragments in all articles with grouped experiments."""
import argparse
import json
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve()
GUIDES = json.loads((HERE.parents[3] / 'data/blog_experiments.json').read_text())
EXERCISES = {}
for group in GUIDES:
    for item in group['items']:
        EXERCISES.setdefault(item['post'].removesuffix('index.md'), []).append(item)
GROUP = '.blog-experiment-list'
LIST = '#article-experiments'


def position(page, selector):
    return page.locator(selector).evaluate("""e=>{
      const rect=e.getBoundingClientRect();
      const bar=document.querySelector('.hextra-nav-container nav').getBoundingClientRect();
      return [Math.round(rect.top),Math.round(bar.bottom),innerHeight];
    }""")


def check(browser, url, entries, js, screens):
    slug = url.split('/')[-2]
    page = browser.new_page(viewport={'width': 320, 'height': 844},
                            has_touch=True, is_mobile=True, java_script_enabled=js)
    page.set_default_timeout(10000)
    errors = []
    page.on('pageerror', lambda exc: errors.append(str(exc)))
    page.goto(url)
    page.evaluate('document.fonts.ready')
    tip = page.locator(GROUP + ' summary')
    tests = page.locator(LIST + ' a')
    assert not page.locator(LIST).is_visible() and tests.count() == len(entries)
    assert str(len(entries)) in tip.inner_text()
    first = page.locator('.blog-mobile-toc + *')
    start = first.evaluate("e=>Math.round(e.getBoundingClientRect().top)")
    if screens:
        page.screenshot(path=screens / f'{slug}-{int(js)}-opening.png')
    for width, scale in [(320, 100), (320, 200), (390, 100), (768, 200), (1440, 100)]:
        page.set_viewport_size({'width':width,'height':844})
        page.evaluate("s=>document.documentElement.style.fontSize=s+'%'", scale)
        page.evaluate('document.fonts.ready')
        tip.press('Enter')
        assert page.locator(LIST).is_visible()
        assert tip.bounding_box()['height'] >= 44
        bad = page.evaluate("""()=>{
          const bad=[...document.querySelectorAll('.blog-experiment-list, #article-experiments a')].filter(
            e=>e.scrollWidth>e.clientWidth+1 || e.getBoundingClientRect().height<44);
          return [document.documentElement.scrollWidth-innerWidth,bad.map(el=>el.getAttribute('href')||el.tagName)];
        }""")
        assert bad[0] <= 1 and not bad[1], (url, js, width, scale, bad)
        for i, item in enumerate(entries):
            page.keyboard.press('Tab')
            a = tests.nth(i)
            assert a.evaluate('e=>document.activeElement===e')
            assert a.get_attribute('href') == '#try-' + item['id']
            assert a.locator('strong').inner_text() == item['label']
            assert a.locator('span').inner_text() == item['question']
        tip.press('Space')
        assert not page.locator(LIST).is_visible()
    page.set_viewport_size({'width':320, 'height':844})
    page.goto(url + '#article-experiments')
    page.evaluate('document.fonts.ready')
    page.wait_for_timeout(200)
    assert page.locator(GROUP).evaluate('d=>d.open')
    y, top, height = position(page, LIST)
    assert top-1 <= y < height-60, (url, y, top)
    if screens:
        page.screenshot(path=screens / f'{slug}-{int(js)}-questions.png')
    for i, item in enumerate(entries):
        before = page.url
        link = tests.nth(i)
        if i % 2 == 0:
            link.tap()
        else:
            link.press('Enter')
        anchor = '#try-' + item['id']
        page.wait_for_url(url + anchor)
        page.wait_for_timeout(145)
        y, top, height = position(page, anchor)
        assert top-1 <= y < height-60, (url, js, anchor, y, top)
        if js:
            assert page.locator(anchor).evaluate('e=>e===document.activeElement')
        page.go_back()
        page.wait_for_url(before)
        page.wait_for_timeout(130)
        assert page.locator(LIST).is_visible()
    page.close()
    assert not errors, errors
    print(slug, 'scripts', js, 'first body y', start, '5 layouts and', len(entries), 'returns passed', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base')
    parser.add_argument('--chrome', default='/usr/bin/google-chrome')
    parser.add_argument('--screens', type=Path)
    args = parser.parse_args()
    base = args.base.rstrip('/') + '/'
    assert urlsplit(base).hostname in ('127.0.0.1','localhost','::1')
    if args.screens:
        args.screens.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=args.chrome,
                  args=['--disable-gpu', '--renderer-process-limit=2'])
        for path, entries in EXERCISES.items():
            if len(entries) < 3:
                continue
            for js in (False, True):
                check(browser, urljoin(base, path), entries, js, args.screens)
        browser.close()


if __name__ == '__main__':
    main()
