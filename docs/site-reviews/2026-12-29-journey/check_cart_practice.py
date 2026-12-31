"""Check the six exercises on localhost, including real links, answer layout and native PDFs."""
import argparse
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from check_carry import PRIMER, sample, visit
from check_mobile_chapters import size
from playwright.sync_api import sync_playwright

ROUTE = PRIMER + 'practice/'
TASKS = json.loads((Path(__file__).resolve().parents[3] / 'data/cart_practice.json').read_text(encoding='utf-8'))


def compact(text):
    return re.sub(r'\s+', '', text)


def print_exercises(page, paper, path):
    state = """()=>[[...document.querySelectorAll('.cart-sheet details')].map(d=>d.open),
                document.activeElement?.textContent.slice(0,25),location.href]"""
    before = page.evaluate(state)
    pdf = page.pdf(format=paper, print_background=True, tagged=True, outline=True)
    if path:
        path.write_bytes(pdf)
    output = subprocess.check_output(['pdftotext', '-layout', '-', '-'], input=pdf).decode()
    pages = [compact(p) for p in output.strip().split('\f')]
    assert len(pages) == 2, (paper, list(map(len, pages)))
    questions, answers = pages
    assert '核对第' not in questions + answers
    for task in TASKS:
        question, answer = map(compact, (task['question'], task['answer']))
        assert question in questions and question not in answers, (task['id'], questions)
        assert answer in answers and answer not in questions, (task['id'], answers)
    page.wait_for_timeout(130)
    assert page.evaluate(state) == before


def layout(page, enabled, args):
    sheet = page.locator('.cart-sheet')
    assert len(TASKS) == 6 and sheet.locator('section').count() == 6
    assert not sheet.locator('.cart-sheet__answers').is_visible()
    for n, row in enumerate(TASKS):
        block = sheet.locator('section').nth(n)
        assert block.locator('h2').get_attribute('id') == row['id']
        assert block.locator(':scope > p').inner_text() == row['question']
        key = block.locator('summary')
        key.press('Enter' if n % 2 == 0 else 'Space')
        assert block.locator('details[open] p').inner_text() == row['answer']
        assert key.evaluate("e=>e.matches(':focus-visible')")
        page.keyboard.press('Tab')
        assert block.locator('details a').evaluate('e=>e===document.activeElement')
    if enabled and args.axe:
        page.add_script_tag(path=str(args.axe))
        results = page.evaluate("""async()=>{
          const report = await axe.run(document.querySelector('.cart-sheet'));
          return ['violations','incomplete'].map(k=>report[k].map(r=>[r.id,r.nodes.map(n=>n.target)]));
        }""")
        assert not results[0], results[0]
        print('Axe manual checks', results[1], flush=True)
    for width, zoom, style in ((390, 100, 'light'), (320, 100, 'warm'), (320, 200, 'dark'),
                               (390, 200, 'forced'), (768, 200, 'warm'), (1440, 100, 'light')):
        size(page, width, 844, zoom, style)
        bad = sheet.evaluate("""sheet=>[document.documentElement,sheet,...sheet.querySelectorAll('*')]
            .filter(el=>el.clientWidth && el.scrollWidth>el.clientWidth+1)
            .map(el=>[el.localName,el.className,el.scrollWidth-el.clientWidth])""")
        assert not bad, (width, zoom, style, bad)
        if args.out:
            page.evaluate('scrollTo(0,0)')
            page.wait_for_timeout(110)
            page.screenshot(path=args.out/f'sheet-{enabled}-{width}-{zoom}-{style}.png')
    for n in range(0, 6, 2):
        sheet.locator('summary').nth(n).press('Space')
    assert sheet.locator('details[open]').count() == 3
    for paper, width, zoom in [('A4', 1440, 100), ('Letter', 320, 200)]:
        size(page, width, 844, zoom)
        sheet.locator('summary').nth(1).focus()
        print_exercises(page, paper, args.out/f'sheet-{enabled}-{paper}.pdf' if args.out else None)


def replay(page, base, enabled):
    for row in TASKS:
        dest = urljoin(base, ROUTE + '#' + row['id'])
        visit(page, dest)
        title = page.locator('#' + row['id'])
        assert title.evaluate('e=>e.matches(":target")')
        rect = title.bounding_box()
        assert 48 < rect['y'] < page.viewport_size['height'] - 30, (row['id'], rect)
        section = title.locator('..')
        if not section.locator('details[open]').count():
            section.locator('summary').press('Enter')
        link = section.locator('details a')
        lab = row['lab']
        expected = urljoin(base, row['post'].lstrip('/') + '/?lab=' + lab + '&' + row['setting'] + '#try-' + lab)
        assert link.evaluate('a=>a.href') == expected, (expected, link.get_attribute('href'))
        link.press('Enter')
        page.wait_for_url(expected, wait_until='load')
        page.evaluate('document.fonts.ready')
        area = page.locator('#try-' + lab)
        data = sample(area)
        assert data['controls'] == enabled and data['fallback'] != enabled, (row, data)
        if enabled:
            assert data['values'] == dict([row['setting'].split('=')]), (row, data)
        page.go_back(wait_until='load')
        assert page.url == dest
        print(row['id'], 'replay' if enabled else 'native', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base')
    parser.add_argument('--chrome', default='/usr/bin/google-chrome')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--axe', type=Path)
    args = parser.parse_args()
    base = args.base.rstrip('/') + '/'
    assert urlsplit(base).hostname in ('127.0.0.1', 'localhost', '::1')
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=args.chrome,
            args=['--disable-gpu', '--renderer-process-limit=2'])
        for enabled in (True, False):
            page = browser.new_page(java_script_enabled=enabled, reduced_motion='reduce')
            page.set_default_timeout(7000)
            errors = []
            page.on('pageerror', lambda exc, log=errors: log.append(str(exc)))
            visit(page, urljoin(base, ROUTE))
            layout(page, enabled, args)
            size(page, 390, 844, 100)
            replay(page, base, enabled)
            assert not errors, errors
            page.close()
        browser.close()
    print('Checked 12 layouts, 12 study links and four two-page PDFs.')


if __name__ == '__main__':
    main()
