"""Check the APG article and its downloaded comparison in native Chrome PDFs."""
import argparse
import subprocess
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urljoin, urlsplit
from urllib.request import urlopen
from zipfile import ZipFile

from check_carry import APG, visit
from playwright.sync_api import sync_playwright
from reader.shot_scale import check_scale

STATE = """() => [
    [...document.querySelectorAll('details')].map(d => d.open),
    document.querySelector('.shot-stats').innerText,
    document.activeElement.id,
    location.href
]"""


def check(page, path, paper, value, article):
    control = page.locator('#compare-input' if article else '#move')
    if value is not None:
        control.fill(str(value))
        control.focus()
        page.wait_for_timeout(100)
        assert float(control.input_value()) == value
    before = page.evaluate(STATE)
    page.pdf(path=path, format=paper, print_background=True, tagged=True)
    page.wait_for_timeout(150)
    assert before == page.evaluate(STATE), (path, "state changed after printing")
    number = check_scale(path, value if value is not None else 2)
    output = subprocess.check_output(['pdftotext', '-layout', path, '-'], timeout=45)
    pages = [''.join(p.split()) for p in output.decode().strip().split('\f')]
    stats = ''.join(before[1].split())
    assert stats in pages[number-1], (path, number, stats)
    formulas = page.locator('.shot-work [role=status] span').all_text_contents()
    assert len(formulas) == 4
    for formula in formulas:
        assert ''.join(formula.split()) in pages[number-1], (path, number, formula)
    for field in ('next','gain','weight','change'):
        value_text = page.locator(f'[data-shot-{field}]').text_content()
        assert value_text in pages[number-1], (path, number, field, value_text)
    for key in ('path', 'ratio'):
        label = page.locator(f'[data-{key}-average]').text_content()
        assert ''.join(label.split()) in pages[number-1], (path, number, label)
    if not article:
        assert len(pages) == 1, (path, len(pages))
        for phrase in ('方框从约', '概率密度比为1', '双方的平均贡献恰好都是'):
            assert phrase in pages[0], (path, phrase)
    print(f'{path.name}: scale and printed result together on page {number}/{len(pages)}', flush=True)


def run(args, directory):
    url = urljoin(args.base.rstrip('/') + '/', APG)
    html = directory / 'comparison.html'
    with (urlopen(urljoin(url, 'gradient-lab.zip'), timeout=12) as response,
          ZipFile(BytesIO(response.read())) as archive):
        html.write_bytes(archive.read('gradient-lab/comparison.html'))
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=args.chrome,
            args=['--disable-gpu', '--renderer-process-limit=2', '--disable-background-networking'])
        try:
            for article in (False, True):
                for enabled in (True, False):
                    mode = 'interactive' if enabled else 'static'
                    name = 'article' if article else 'download'
                    page = browser.new_page(java_script_enabled=enabled, locale='zh-CN', offline=not article,
                                            reduced_motion='reduce', viewport={'width': 390, 'height': 844})
                    page.set_default_timeout(10000)
                    errors = []
                    page.on('pageerror', lambda exc, target=errors: target.append(str(exc)))
                    visit(page, url + '#try-cart-vote' if article else html.as_uri())
                    for paper in ('A4', 'Letter'):
                        if not enabled:
                            values = [None]
                        elif article:
                            values = [2.4] if paper == 'A4' else [-0.2]
                        else:
                            values = [-2, -0.2, 0, 1, 2, 2.4, 2.5, 3]
                        for value in values:
                            path = directory / f'{name}-{mode}-{paper}-{value}.pdf'
                            check(page, path, paper, value, article)
                    assert not errors, errors
                    page.context.close()
        finally:
            browser.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base')
    parser.add_argument('--chrome', default='/usr/bin/google-chrome')
    parser.add_argument('--out', type=Path, help='new directory for printed files')
    args = parser.parse_args()
    if urlsplit(args.base).hostname not in ('localhost', '127.0.0.1', '::1'):
        parser.error('Choose a local preview')
    if args.out:
        args.out.mkdir(parents=True)
        run(args, args.out.resolve())
    else:
        with TemporaryDirectory() as folder:
            run(args, Path(folder))


if __name__ == '__main__':
    main()
